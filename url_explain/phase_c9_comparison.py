"""Execute the preregistered Phase C.9 matched-publisher comparison."""
import json
import platform
import warnings
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from .compare_host_path import text_channel
from .compare_url_components import hosts, paths
from .hybrid_serving import load_hybrid
from .phase_a_dataset_audit import metadata, read_json
from .phase_c4_urlbert import SETTINGS, URLClassifier, run_batches, tokenize
from .phase_c8_experiment import SPLIT_HASH, cut, gate, hybrid_scores, inputs, verified_plans

REPORTS = Path("url_explain/reports")
OUT = Path("artifacts/phase-c9")
SPEC_HASH = "52ff397a374f5eedb3757e9c543df726c38a014e0a662caee6cb94992c641694"
BUDGETS = {"0.1%": (.001, 36), "0.01%": (.0001, 3)}
PAIRS = {"hybrid_diversity": ("hybrid_mixture", "hybrid_control"),
         "urlbert_diversity": ("urlbert_mixture", "urlbert_control"),
         "matched_mixture": ("hybrid_mixture", "urlbert_mixture"),
         "matched_control": ("hybrid_control", "urlbert_control")}


@torch.inference_mode()
def embed(encoder, tokenizer, data):
    tokens, _, _ = data
    order = sorted(range(len(tokens)), key=lambda index: len(tokens[index]))
    values = np.empty((len(tokens), 2 * encoder.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), SETTINGS["batch_size"]):
        indices = order[start:start+SETTINGS["batch_size"]]
        batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
        hidden = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        values[indices] = torch.cat((hidden[:, 0], (hidden * mask).sum(1) / mask.sum(1)), dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite frozen embeddings")
    return values


def hybrid_predict(bundle, urls, vectors):
    scaler, lexical, head = bundle
    features = hstack((scaler.transform(vectors), lexical.transform(urls)), format="csr")
    return head.predict_proba(features)[:, 1]


def fit(rows, vectors):
    links, labels = zip(*inputs(rows))
    scaler = StandardScaler()
    channels = FeatureUnion([("hostname", text_channel(hosts)), ("path", text_channel(paths))])
    features = hstack((scaler.fit_transform(vectors), channels.fit_transform(links)), format="csr")
    head = LogisticRegression(solver="liblinear", penalty="l2", C=1, max_iter=1000, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        head.fit(features, labels)
    if list(head.classes_) != [0, 1]:
        raise ValueError("Unexpected class orientation")
    return scaler, channels, head


def ranking(values, labels, groups):
    order = np.argsort(-values, kind="stable")
    ordered = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    return groups[order], labels[order], starts


def areas(ranked, weights, caps):
    groups, labels, starts = ranked
    mass = weights[groups]
    tp = np.add.reduceat(mass * labels, starts)
    fp = np.add.reduceat(mass * (1-labels), starts)
    keep = (tp + fp) > 0
    x = np.r_[0., np.cumsum(fp[keep]) / fp.sum()]
    y = np.r_[0., np.cumsum(tp[keep]) / tp.sum()]
    cumulative = np.r_[0., np.cumsum(np.diff(x) * (y[:-1] + y[1:]) / 2)]
    result = []
    for cap in caps:
        i = np.searchsorted(x, cap, side="right") - 1
        if i == len(x) - 1:
            result.append(float(cumulative[i]))
        else:
            e = cap - x[i]
            height = y[i] + (y[i+1]-y[i]) * e / (x[i+1]-x[i])
            result.append(float(cumulative[i] + e * (y[i] + height) / 2))
    return result


def evaluate_cohort(rows, scores, cutoffs):
    y = np.array([row[1] for row in rows])
    _, groups = np.unique([row[2] for row in rows], return_inverse=True)
    deep = np.array([urlsplit(row[0]).path not in ("", "/") for row in rows])
    total_groups = int(groups.max()) + 1
    caps = [setting[0] for setting in BUDGETS.values()]
    unit = np.ones(total_groups, dtype=np.int64)
    rng = np.random.default_rng(42)
    results, state = {}, {}
    for segment, mask in {"all": np.ones(len(y), dtype=bool), "root": ~deep, "deep": deep}.items():
        labels, domains = y[mask], groups[mask]
        counts = np.array([np.bincount(domains, weights=labels == k, minlength=total_groups) for k in (1, 0)])
        ranks = {name: ranking(values[mask], labels, domains) for name, values in scores.items()}
        flags = {}
        result = {"positives": int(labels.sum()), "benign": int((labels == 0).sum()),
                  "domains": len(set(domains)), "models": {}}
        for name, values in scores.items():
            auc, *partials = areas(ranks[name], unit, [1, *caps])
            entry = {"roc_auc": auc, "budgets": {}}
            for (budget, cap), partial in zip(BUDGETS.items(), partials, strict=True):
                predicted = values[mask] >= cutoffs[budget][name]["cutoff"]
                pair = np.array([np.bincount(domains, weights=predicted & (labels == k), minlength=total_groups)
                                 for k in (1, 0)])
                flags[name, budget] = pair
                catches, warns = map(int, pair.sum(axis=1))
                entry["budgets"][budget] = {"catches": catches, "warnings": warns,
                    "recall": catches / result["positives"], "warning_rate": warns / result["benign"],
                    "partial_auc": partial, "normalized_partial_auc": partial / cap[0]}
            result["models"][name] = entry
        if "deployed" in cutoffs:
            predicted = scores["frozen_hybrid"][mask] >= cutoffs["deployed"]
            result["frozen_deployed"] = {"cutoff": cutoffs["deployed"],
                                          "catches": int((predicted & (labels == 1)).sum()),
                                          "warnings": int((predicted & (labels == 0)).sum())}
            result["frozen_deployed"]["recall"] = result["frozen_deployed"]["catches"] / result["positives"]
            result["frozen_deployed"]["warning_rate"] = result["frozen_deployed"]["warnings"] / result["benign"]
        results[segment] = result
        state[segment] = counts, ranks, flags, defaultdict(list)
    for i in range(1000):
        weights = np.bincount(rng.integers(total_groups, size=total_groups), minlength=total_groups)
        for counts, ranks, flags, samples in state.values():
            denominator = counts @ weights
            if not denominator.all():
                continue
            for name, ranked in ranks.items():
                partials = areas(ranked, weights, caps)
                for (budget, cap), partial in zip(BUDGETS.items(), partials, strict=True):
                    recall, fpr = (flags[name, budget] @ weights) / denominator
                    samples[name, budget].append((recall, fpr, partial, partial / cap[0]))
        if (i+1) % 250 == 0:
            print(f"Bootstrap {i+1}/1000", flush=True)
    metrics = ("recall", "warning_rate", "partial_auc", "normalized_partial_auc")
    for segment, (_, _, _, samples) in state.items():
        result = results[segment]
        def intervals(values):
            if len(values) == 0:
                return dict.fromkeys(metrics)
            return dict(zip(metrics, np.quantile(values, [.025, .975], axis=0).T.tolist()))
        result["valid_bootstrap_draws"] = len(samples[next(iter(scores)), "0.1%"])
        result["missing_class_draws"] = 1000 - result["valid_bootstrap_draws"]
        for name in scores:
            for budget in BUDGETS:
                result["models"][name]["budgets"][budget]["intervals_95"] = intervals(samples[name, budget])
        result["paired_differences_95"] = {
            pair: {budget: intervals(np.asarray(samples[a, budget]) - np.asarray(samples[b, budget]))
                   for budget in BUDGETS}
            for pair, (a, b) in PAIRS.items()
        }
    return results


def main():
    report = REPORTS / "phase-c9-comparison-v1.json"
    spec = metadata(REPORTS / "phase-c9-preregistration-v1.md")
    if report.exists() or spec["sha256"] != SPEC_HASH:
        raise ValueError("Output already exists or preregistration changed")
    gate()
    c8_path = REPORTS / "phase-c8-comparison-v1.json"
    prior = read_json(c8_path)
    if prior["split_sha256"] != SPLIT_HASH:
        raise ValueError("C.8 first-run split differs")
    manifest_path = Path("artifacts/manifest.json")
    manifest = read_json(manifest_path)
    if metadata(manifest_path) != read_json(REPORTS / "phase-c3-comparison-v1.json")["hybrid_manifest"]:
        raise ValueError("Frozen hybrid manifest differs")
    versions = {name: version(name) for name in manifest["runtime"]}
    if versions != manifest["runtime"]:
        raise ValueError(f"Runtime differs from pin: {versions}")
    if {key: SETTINGS[key] for key in ("seed", "batch_size", "learning_rate", "weight_decay", "max_tokens", "epochs")} != {
        "seed": 42, "batch_size": 64, "learning_rate": 2e-5, "weight_decay": .01, "max_tokens": 512, "epochs": 3
    }:
        raise ValueError("URLBERT fit settings differ from preregistration")
    checkpoint = Path("artifacts") / manifest["encoder_directory"]
    for name, digest in manifest["checkpoint_sha256"].items():
        if metadata(checkpoint / name)["sha256"] != digest:
            raise ValueError("Checkpoint mismatch")
    for name, record in prior["training"].items():
        if metadata(Path(record["artifact"]["path"])) != record["artifact"] or len(record["history"]) != 3:
            raise ValueError("C.8 artifact or history mismatch")
        if record["best_epoch"] != min(record["history"], key=lambda e: e["development_log_loss"])["epoch"]:
            raise ValueError("C.8 selected epoch differs")
    plans = verified_plans()
    print("Verified receipts, frozen splits, runtime and C.8 artifacts", flush=True)
    torch.set_num_threads(SETTINGS["threads"])
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    frozen = load_hybrid(Path("artifacts"), manifest)
    frozen.encoder.batch_size = 64
    base = URLClassifier(checkpoint).encoder.eval()
    models = {}
    for arm in ("control", "mixture"):
        model = URLClassifier(checkpoint)
        model.load_state_dict(load_file(prior["training"][arm]["artifact"]["path"]), strict=True)
        models["urlbert_" + arm] = model
    OUT.mkdir(exist_ok=True)
    dev = plans["development"]
    dev_data = tokenize(tokenizer, inputs(dev))
    dev_vectors = embed(base, tokenizer, dev_data)
    shared = plans["fit_shared_anchor"]
    shared_data = tokenize(tokenizer, inputs(shared))
    anchor = embed(base, tokenizer, shared_data)
    bundles, training = {}, {}
    for arm in ("control", "mixture"):
        other = plans[f"fit_{arm}_only"]
        rows = shared + other
        if len(rows) != 100000 or sum(row[1] for row in rows) != 50000:
            raise ValueError("Fit population mismatch")
        print(f"Fitting hybrid {arm}", flush=True)
        other_data = tokenize(tokenizer, inputs(other))
        vectors = np.concatenate((anchor, embed(base, tokenizer, other_data)))
        bundle = fit(rows, vectors)
        bundles[f"hybrid_{arm}"] = bundle
        scaler, lex, head = bundle
        path = OUT / f"hybrid-{arm}-v1.joblib"
        with path.open("xb") as stream:
            joblib.dump({"scaler": scaler, "lexical": lex, "head": head}, stream, compress=3)
        training[arm] = {"artifact": metadata(path), "fit_rows": len(rows), "shared_truncation": shared_data[2],
                         "additional_truncation": other_data[2], "iterations": head.n_iter_.tolist(),
                         "development_log_loss": float(log_loss([r[1] for r in dev],
                             hybrid_predict(bundle, [r[0] for r in dev], dev_vectors)))}
    def score(rows):
        data = tokenize(tokenizer, inputs(rows))
        vectors = embed(base, tokenizer, data)
        links = [row[0] for row in rows]
        values = {name: hybrid_predict(bundle, links, vectors) for name, bundle in bundles.items()}
        values.update({name: run_batches(model, tokenizer, data)[1] for name, model in models.items()})
        values["frozen_hybrid"] = hybrid_scores(frozen, rows)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Nonfinite scores")
        return values, data[2]

    calibration = plans["calibration"]
    if len(calibration) != 36152 or any(row[1] for row in calibration):
        raise ValueError("Unexpected calibration population")
    torch.set_num_threads(SETTINGS["threads"])
    scores, coverage = score(calibration)
    torch.set_num_threads(4)
    thresholds = {budget: {name: cut(values, cap[1]) for name, values in scores.items()}
                  for budget, cap in BUDGETS.items()}
    for budget in BUDGETS:
        for arm in ("control", "mixture"):
            if thresholds[budget]["urlbert_"+arm] != prior["cutoffs"][budget][arm]:
                raise ValueError("Frozen URLBERT calibration differs from C.8 replay")
    results, selection_coverage = {}, {}
    for cohort in ("urlphish_v2", "hannousse_v3"):
        print(f"Evaluating {cohort}", flush=True)
        rows = plans[f"selection_{cohort}"]
        scores, selection_coverage[cohort] = score(rows)
        results[cohort] = evaluate_cohort(rows, scores, {**thresholds, "deployed": frozen.threshold})
    primary = [result["all"]["models"] for result in results.values()]
    worst = {name: min(cohort[name]["budgets"]["0.1%"]["recall"] for cohort in primary) for name in scores}
    advance = (all(cohort["hybrid_mixture"]["budgets"]["0.1%"]["warning_rate"] <= .001 for cohort in primary)
               and worst["hybrid_mixture"] > max(worst["hybrid_control"], worst["urlbert_mixture"]))
    with report.open("x", encoding="utf-8") as file:
        json.dump({"preregistration": spec, "split_sha256": SPLIT_HASH, "runtime": versions,
                   "platform": platform.platform(), "c8_first_run": metadata(c8_path),
                   "training": training, "cutoffs": thresholds, "calibration_rows": len(calibration),
                   "truncation": {"development": dev_data[2], "calibration": coverage, **selection_coverage},
                   "results": results, "worst_source_recall": worst, "hybrid_mixture_advances": advance,
                   "bootstrap": {"draws": 1000, "seed": 42, "unit": "registrable domain", "calibration_fixed": True},
                   "hannousse_0.01%": "INCONCLUSIVE", "deployed_hybrid_cutoff": frozen.threshold},
                  file, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
