"""Compare frozen CatBoost and hybrid models on the verified Phase C cohort."""
import csv
import io
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .boosted import url_shape
from .data import domain_group
from .hybrid_serving import load_hybrid
from .phase_a_dataset_audit import metadata, read_json
from .urls import normalize_url

BASE = Path("url_explain")
REPORTS = BASE / "reports"
ARTIFACTS = Path("artifacts")


def verified_rows(review):
    manifest = Path(review["row_manifest"]["path"])
    if metadata(manifest) != review["row_manifest"]:
        raise ValueError("Manifest hash mismatch")
    files = {
        "phiusiil_validation": (BASE / "partitions/validation.csv", "label", {"0": 0, "1": 1}),
        "urlphish_v2": (Path("../URL-Phish A Feature-Engineered Dataset for Phishin.zip"), "label", {"0": 0, "1": 1}),
        "hannousse_v3": (Path("../dataset_B_05_2020.csv"), "status", {"legitimate": 0, "phishing": 1}),
    }
    pointers = defaultdict(dict)
    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["source"] in files:
                pointers[row["source"]][int(row["source_data_row_1based"])] = row
    result = defaultdict(list)
    def collect(stream):
        for i, raw in enumerate(csv.DictReader(stream), 1):
            row = pointers[source].pop(i, None)
            if row is None:
                continue
            url = normalize_url(raw["url"])
            domain, label = domain_group(url), mapping[raw[column]]
            if (sha256(url.encode()).hexdigest() != row["normalized_url_sha256"]
                    or sha256(domain.encode()).hexdigest() != row["domain_group_sha256"]
                    or label != int(row["label"])):
                raise ValueError("Source row differs from manifest")
            result[row["role"]].append((url, label, domain))
    for source, (path, column, mapping) in files.items():
        if metadata(path) != review["verified_inputs"][path.as_posix()]:
            raise ValueError(f"Input changed: {source}")
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                member, = [name for name in archive.namelist() if name.endswith("/Dataset.csv")]
                with archive.open(member) as stream:
                    collect(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
        else:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                collect(stream)
        if pointers[source]:
            raise ValueError(f"Missing rows: {source}")
    if any(len(rows) != review["retained"][role]["rows"] for role, rows in result.items()):
        raise ValueError("Unexpected cohort size")
    return result


def score(hybrid, catboost, urls):
    embedding = hybrid.scaler.transform(hybrid.encoder.embed(urls))
    inputs = hstack((embedding, hybrid.lexical.transform(urls)), format="csr")
    result = {
        "hybrid": hybrid.head.predict_proba(inputs)[:, 1],
        "catboost": catboost.predict_proba(url_shape(urls))[:, 1],
    }
    if any(not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()
           for scores in result.values()):
        raise ValueError("Invalid model score")
    return result


def bootstrap(labels, domains, predictions, rng):
    _, groups = np.unique(domains, return_inverse=True)
    size = len(np.unique(groups))
    columns = []
    for label in (1, 0):
        mask = labels == label
        columns.append(np.bincount(groups, weights=mask, minlength=size))
        columns.extend(np.bincount(groups, weights=mask & flags, minlength=size)
                       for flags in predictions.values())
    totals = np.vstack(columns).T
    samples = np.empty((1000, len(columns)))
    for i in range(len(samples)):
        counts = np.bincount(rng.integers(size, size=size), minlength=size)
        samples[i] = np.einsum("i,ij->j", counts, totals)
    result = {}
    for metric, start in (("recall", 0), ("warning_rate", 3)):
        valid = samples[:, start] > 0
        rates = samples[valid, start+1:start+3] / samples[valid, start, None]
        def interval(values):
            return np.quantile(values, (.025, .975)).tolist() if len(values) else None
        result[metric] = {key: interval(rates[:, i]) for i, key in enumerate(predictions)}
        result[metric]["catboost_minus_hybrid"] = interval(rates[:, 1] - rates[:, 0])
    return result


def evaluate(rows, scores, cutoffs, rng):
    urls, raw_labels, domains = zip(*rows)
    labels = np.asarray(raw_labels)
    domains = np.asarray(domains)
    deep = np.array([urlsplit(url).path not in ("", "/") for url in urls])
    output = {}
    for segment, mask in (("all", np.ones(len(rows), bool)), ("root", ~deep), ("deep", deep)):
        y, groups = labels[mask], domains[mask]
        positive, benign = y == 1, y == 0
        values = {name: s[mask] for name, s in scores.items()}
        result = {"positives": int(positive.sum()), "benign": int(benign.sum()),
                  "domains": len(set(groups)), "budgets": {}}
        result["auc"] = {key: float(roc_auc_score(y, s)) if positive.any() and benign.any() else None
                         for key, s in values.items()}
        for budget, thresholds in cutoffs.items():
            predicted = {key: s >= thresholds[key]["cutoff"] for key, s in values.items()}
            metrics = {}
            for name, flags in predicted.items():
                metrics[name] = {"catches": int((flags & positive).sum()), "warnings": int((flags & benign).sum()),
                                 "recall": float(flags[positive].mean()) if positive.any() else None,
                                 "warning_rate": float(flags[benign].mean()) if benign.any() else None}
            result["budgets"][budget] = {
                "metrics": metrics,
                "domain_clustered_intervals_95": bootstrap(y, groups, predicted, rng),
            }
        output[segment] = result
    return output


def main():
    review = read_json(REPORTS / "phase-c1-verification-v1.json")
    prior = read_json(REPORTS / "phase-c2-catboost-v1.json")
    target = REPORTS / "phase-c3-comparison-v1.json"
    if target.exists():
        raise FileExistsError("First Phase C.3 result already recorded")
    if review["readiness"] != "PASS" or prior["row_manifest"] != review["row_manifest"]:
        raise ValueError("Phase C inputs not verified")
    candidate = Path(prior["artifact"]["path"])
    if metadata(candidate) != prior["artifact"] or metadata(BASE / "boosted.py") != prior["feature_code"]:
        raise ValueError("Candidate or feature code changed")
    rows = verified_rows(review)
    hybrid = load_hybrid(ARTIFACTS, read_json(ARTIFACTS / "manifest.json"))
    hybrid.encoder.batch_size = 64
    catboost = CatBoostClassifier(thread_count=4).load_model(str(candidate))
    negatives = [url for url, label, _ in rows["calibration"] if label == 0]
    if len(negatives) != review["calibration_benign"]:
        raise ValueError("Calibration size changed")
    calibration = score(hybrid, catboost, negatives)
    cutoffs = {}
    for budget, budget_info in review["budgets"].items():
        n = budget_info["allowance"]
        ordered = np.sort(calibration["hybrid"])[::-1]
        hybrid_cut = float(np.nextafter(ordered[n], np.inf))
        candidate_cut = prior["candidate_calibration_cutoffs"][budget]["cutoff"]
        cutoffs[budget] = {
            "hybrid": {"cutoff": hybrid_cut, "warnings": int((ordered >= hybrid_cut).sum()),
                       "boundary_ties": int((ordered == ordered[n]).sum())},
            "catboost": {"cutoff": candidate_cut, "warnings": int((calibration["catboost"] >= candidate_cut).sum())},
        }
        if cutoffs[budget]["hybrid"]["warnings"] > n or cutoffs[budget]["catboost"]["warnings"] != prior["candidate_calibration_cutoffs"][budget]["warnings"]:
            raise ValueError("Calibration counts differ from verified allowances")
    rng = np.random.default_rng(42)
    results = {}
    for role in ("urlphish_v2", "hannousse_v3"):
        cohort = rows[role]
        print(f"Scoring {role} ({len(cohort):,} rows)", flush=True)
        results[role] = evaluate(cohort, score(hybrid, catboost, [row[0] for row in cohort]), cutoffs, rng)
    primary = {role: value["all"]["budgets"]["0.1%"]["metrics"] for role, value in results.items()}
    worst = {name: min(value[name]["recall"] for value in primary.values()) for name in ("hybrid", "catboost")}
    feasible = {role: value["catboost"]["warning_rate"] <= .001 for role, value in primary.items()}
    result = {
        "row_manifest": review["row_manifest"], "candidate_artifact": prior["artifact"],
        "trainer_record": metadata(REPORTS / "phase-c2-catboost-v1.json"),
        "comparison_code": metadata(Path(__file__)),
        "hybrid_manifest": metadata(ARTIFACTS / "manifest.json"),
        "deployed_hybrid_cutoff": hybrid.threshold,
        "calibration_rows": len(negatives), "cutoffs": cutoffs,
        "bootstrap": {"replicates": 1000, "seed": 42, "unit": "domain", "cutoffs_held_fixed": True},
        "results": results, "worst_source_recall": worst, "catboost_primary_warning_feasibility": feasible,
        "catboost_advances": all(feasible.values()) and worst["catboost"] > worst["hybrid"],
        "hannousse_strict_budget_feasibility": "INCONCLUSIVE",
    }
    with target.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
