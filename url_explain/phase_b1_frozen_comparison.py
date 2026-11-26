"""Read-only Phase B.1 comparison using saved model artifacts and development cohorts."""
import csv
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.sparse import hstack
from threadpoolctl import threadpool_limits

from .benchmark_urlphish import load_cohort
from .compare_urlbert_channels import routed_features
from .hybrid_serving import checked_path, load_hybrid
from .phase_a3_split_integrity import build_cohort, fingerprint
from .phase_a_dataset_audit import metadata, read_json


LEXICAL_WORKER = """
import csv, hashlib, io, json, sys
from pathlib import Path
import joblib
import sklearn
from time import perf_counter
from url_explain.model import load_model

directory, urls = json.load(sys.stdin)
start = perf_counter()
directory = Path(directory)
manifest = json.loads((directory / "manifest.json").read_text())
parity = None
if manifest["scikit_learn_version"] == sklearn.__version__:
    model = load_model(directory)
else:
    from url_explain.model import URLModel
    payload = (directory / "model.joblib").read_bytes()
    published = json.loads(Path("url_explain/reports/model-manifest.json").read_text())
    if manifest != published or hashlib.sha256(payload).hexdigest() != manifest["model_sha256"]:
        raise ValueError("Published lexical artifact did not verify")
    pipeline = joblib.load(io.BytesIO(payload))
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Lexical positive class mismatch")
    model = URLModel(pipeline, manifest["model_version"], manifest["threshold"])
    expected = json.loads((directory / "metrics.json").read_text())
    test = Path("url_explain/partitions/test.csv")
    if hashlib.sha256(test.read_bytes()).hexdigest() != expected["splits"]["test"]["sha256"]:
        raise ValueError("PhiUSIIL parity input failed checksum")
    with test.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    decisions = model.pipeline.predict_proba([row["url"] for row in rows])[:, 1] >= model.threshold
    from collections import Counter
    parity = Counter(("tp" if flag else "fn") if row["label"] == "1" else ("fp" if flag else "tn")
                     for row, flag in zip(rows, decisions, strict=True))
    if parity != expected["test"]["confusion_matrix"]:
        raise ValueError("Lexical compatibility check failed on the published holdout")
load_seconds = perf_counter() - start
start = perf_counter()
scores = model.pipeline.predict_proba(urls)[:, 1].tolist()
json.dump({"cutoff": model.threshold, "version": model.version, "scores": scores,
           "score_seconds": perf_counter() - start, "load_and_compatibility_seconds": load_seconds,
           "scikit_learn_runtime": sklearn.__version__, "scikit_learn_artifact": manifest["scikit_learn_version"],
           "holdout_confusion_matrix_check": parity}, sys.stdout)
"""


def lexical_scores(directory, urls):
    env = os.environ.copy()
    if target := env.get("THREATLENS_LEXICAL_DEPENDENCIES"):
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (target, env.get("PYTHONPATH"))))
    process = subprocess.run(
        [env.get("THREATLENS_LEXICAL_PYTHON", sys.executable), "-c", LEXICAL_WORKER],
        input=json.dumps([str(directory), urls]), text=True, capture_output=True, env=env,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip().splitlines()[-1])
    result = json.loads(process.stdout)
    return np.array(result.pop("scores")), result


def assemble(base, artifacts, include_urlphish_positives=False):
    reports = base / "reports"
    legit, split_audit = build_cohort(base, artifacts, Path("../LegitPhish Dataset.zip"))
    expected = read_json(reports / "legitphish-domain-excluded-dev-v1.json")
    if fingerprint(sorted(legit)) != expected["cohort_sha256"]:
        raise ValueError("Corrected LegitPhish manifest mismatch")
    pool = artifacts / "threatlens-url-corpus.parquet"
    pool_metadata = metadata(pool)
    if pool_metadata["sha256"] != read_json(reports / "dataset-audit.json")["observation_corpus"]["sha256"]:
        raise ValueError("Historical source corpus changed")
    domains = set(pq.read_table(pool, columns=["domain_group"])["domain_group"].unique().to_pylist())
    register = artifacts / "url-rebuild-dev-2/development-domains.txt"
    domains.update(register.read_text().splitlines())
    domains.update(row[2] for row in legit)
    for name in split_audit["phiusiil_integrity"]["splits"]:
        with (base / f"partitions/{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            domains.update(row["domain_group"] for row in csv.DictReader(stream))
    archive = Path("../URL-Phish A Feature-Engineered Dataset for Phishin.zip")
    archive_metadata = metadata(archive)
    if archive_metadata["sha256"] != read_json(artifacts / "architecture-validation/urlphish.json")["archive_sha256"]:
        raise ValueError("URL-Phish archive changed")
    rows, audit = load_cohort(archive, domains)
    benign = [row for row in rows if row[1] == 0]
    if not benign or any(row[2] in domains for row in benign):
        raise ValueError("Benign cohort violates source or disjointness conditions")
    comparison_name, comparison = ("urlphish_v2", rows) if include_urlphish_positives else ("urlphish_benign", benign)
    return {"corrected_legitphish": legit, comparison_name: comparison}, {
        "corrected_legitphish": {"sha256": expected["cohort_sha256"], "inputs": split_audit["inputs"]},
        comparison_name: {"sha256": fingerprint(sorted(comparison)), "archive": archive_metadata,
                          "excluded_domain_corpus": pool_metadata, "intake": audit if include_urlphish_positives else audit["0"]},
    }


def summarize(rows, predictions, models):
    labels = np.array([row[1] for row in rows])
    deep = np.array([urlsplit(row[0]).path not in ("", "/") for row in rows])
    domains = np.array([row[2] for row in rows])
    result = {}
    for kind, mask in {"all": np.ones(len(rows), dtype=bool), "root": ~deep, "deep": deep}.items():
        result[kind] = {}
        for label, name in ((0, "reported_benign"), (1, "reported_positive")):
            selector = mask & (labels == label)
            if not selector.any():
                continue
            scores = {key: value[selector] for key, value in predictions.items()}
            warnings = {key: value >= models[key]["cutoff"] for key, value in scores.items()}
            result[kind][name] = {
                "rows": int(selector.sum()), "domains": len(set(domains[selector])),
                "models": {
                    key: {"warnings": int(warnings[key].sum()), "rate": float(warnings[key].mean()),
                          "quantiles": dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                                               np.quantile(value, (0, .1, .25, .5, .75, .9, .95, .99, 1)).tolist()))}
                    for key, value in scores.items()
                },
                "pairwise": {
                    f"{a} / {b}": {"only_first": int((warnings[a] & ~warnings[b]).sum()),
                                    "only_second": int((~warnings[a] & warnings[b]).sum()),
                                    "both": int((warnings[a] & warnings[b]).sum()),
                                    "neither": int((~warnings[a] & ~warnings[b]).sum())}
                    for a, b in combinations(scores, 2)
                },
                "joint_model_order": list(warnings),
                "joint_decision_counts": Counter(
                    "".join("1" if flag else "0" for flag in group)
                    for group in zip(*warnings.values())
                ),
            }
    return result


def run(diagnostics=None, include_urlphish_positives=False):
    base, artifacts = Path("url_explain"), Path("artifacts")
    reports = base / "reports"
    cohorts, evidence = assemble(base, artifacts, include_urlphish_positives)
    urls = [row[0] for rows in cohorts.values() for row in rows]
    models, predictions = {}, {}
    lexical_dir = base / "artifacts"
    lexical_file = metadata(lexical_dir / "model.joblib")
    try:
        predictions["tfidf"], models["tfidf"] = lexical_scores(lexical_dir, urls)
    except RuntimeError as error:
        models["tfidf"] = {"status": "blocked", "reason": str(error), "artifact": lexical_file}
    else:
        models["tfidf"]["artifact"] = lexical_file
    original = read_json(reports / "urlbert-comparison.json")["urlbert"]
    models["original"] = {"status": "blocked", "cutoff": original["threshold"],
                          "reason": "No saved fitted original head found. Historical benchmark rebuilds the head with fit_head."}

    manifest = read_json(artifacts / "manifest.json")
    routed_path = artifacts / "host-path-comparison/urlbert_routed.joblib"
    routed_report = read_json(reports / "urlbert-routed-comparison.json")
    routed_metadata = metadata(routed_path)
    if routed_metadata["sha256"] != routed_report["model_sha256"]:
        raise ValueError("Routed artifact checksum mismatch")
    started = perf_counter()
    hybrid = load_hybrid(artifacts, manifest)
    load_seconds = perf_counter() - started
    started = perf_counter()
    routed = joblib.load(routed_path)
    routed_load_seconds = perf_counter() - started
    if (not routed["routed"] or routed["checkpoint_sha256"] != manifest["checkpoint_sha256"]
            or routed["threshold"] != routed_report["threshold"] or list(routed["head"].classes_) != [0, 1]):
        raise ValueError("Routed artifact differs from the frozen benchmark")
    hybrid.encoder.batch_size = 64
    runtime = {}
    offset = 0
    predictions.update({"hybrid": [], "routed": []})
    for name, rows in cohorts.items():
        print(f"Scoring {name}: {len(rows):,} URLs", file=sys.stderr, flush=True)
        links = urls[offset:offset + len(rows)]
        offset += len(rows)
        started = perf_counter()
        embedding = hybrid.encoder.embed(links)
        encoder_seconds = perf_counter() - started
        started = perf_counter()
        features = hstack((hybrid.scaler.transform(embedding), hybrid.lexical.transform(links)), format="csr")
        predictions["hybrid"].append(hybrid.head.predict_proba(features)[:, 1])
        hybrid_seconds = perf_counter() - started
        started = perf_counter()
        features = routed_features(routed["scaler"].transform(embedding), links)
        predictions["routed"].append(routed["head"].predict_proba(features)[:, 1])
        runtime[name] = {"shared_encoder_seconds": encoder_seconds, "hybrid_head_seconds": hybrid_seconds,
                         "routed_head_seconds": perf_counter() - started}
    sample = np.linspace(0, len(cohorts["corrected_legitphish"]) - 1, 16, dtype=int)
    batch = predictions["hybrid"][0][sample]
    hybrid.encoder.batch_size = 1
    single = np.array([hybrid.score(urls[index]) for index in sample])
    if not np.allclose(batch, single, atol=2e-6, rtol=0) or not np.array_equal(
        batch >= hybrid.threshold, single >= hybrid.threshold
    ):
        raise ValueError("Single-URL and batch hybrid scoring failed parity")
    for key in ("hybrid", "routed"):
        predictions[key] = np.concatenate(predictions[key])
    models["hybrid"] = {"version": hybrid.version, "cutoff": hybrid.threshold, "load_seconds": load_seconds,
                        "artifact": metadata(checked_path(artifacts.resolve(), manifest["bundle"]))["sha256"]}
    models["routed"] = {"cutoff": routed["threshold"], "artifact": routed_metadata,
                         "head_load_seconds": routed_load_seconds}
    if any(len(score) != len(urls) or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any()
           for score in predictions.values()):
        raise ValueError("Unexpected score shape or range")
    offset, summaries = 0, {}
    for name, rows in cohorts.items():
        end = offset + len(rows)
        summaries[name] = summarize(rows, {key: value[offset:end] for key, value in predictions.items()}, models)
        offset = end
    if diagnostics is not None:
        return diagnostics(cohorts, evidence, predictions, models, summaries)
    print(json.dumps({"version": "phase-b1-v1", "environment": platform.platform(), "batch_size": 64,
                      "cpu_threads": 4, "models": models, "cohort_inputs": evidence,
                      "runtime_by_cohort": runtime, "results": summaries,
                      "hybrid_single_vs_batch_check": {"rows": len(sample),
                                                       "max_abs_difference": float(np.max(np.abs(batch - single)))},
                      "scope": "Development only. Positive labels are unresolved source labels; curated negatives are a proxy."},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run()
