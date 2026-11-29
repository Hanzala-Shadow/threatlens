"""Compare saved models at retrospective benign-proxy warning budgets."""
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .phase_b1_frozen_comparison import run
from .phase_a_dataset_audit import read_json


def profile(rows):
    urls = [row[0] for row in rows]
    parsed = [urlsplit(url) for url in urls]
    return {
        "root": np.array([item.path in ("", "/") for item in parsed]),
        "query": np.array([bool(item.query) for item in parsed]),
        "https": np.array([item.scheme == "https" for item in parsed]),
        "length": np.array([len(url) for url in urls]),
    }


def composition(features):
    return {key: float(value.mean()) for key, value in features.items()}


def auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    return float(roc_auc_score(np.r_[np.ones(len(positive)), np.zeros(len(negative))],
                               np.r_[positive, negative]))


def at_budget(positive, negative, maximum):
    # Exclude the entire score tie at the first disallowed benign observation.
    boundary = np.sort(negative)[::-1][maximum]
    threshold = float(np.nextafter(boundary, np.inf))
    caught = int((positive >= threshold).sum())
    warned = int((negative >= threshold).sum())
    if warned > maximum:
        raise ValueError("Diagnostic budget exceeded")
    return {"diagnostic_threshold": threshold, "proxy_warnings": warned, "positive_catches": caught,
            "positive_recall": caught / len(positive), "boundary_ties": int((negative == boundary).sum())}


def diagnose(cohorts, evidence, predictions, models, summaries):
    historical = read_json(Path("url_explain/reports/phase-b1-frozen-comparison.json"))
    if set(predictions) != {"tfidf", "hybrid", "routed"}:
        raise ValueError("Expected all three Phase B.1 models")
    for cohort, segments in summaries.items():
        for route, labels in segments.items():
            for label, counts in labels.items():
                old = historical["results"][cohort][route][label]
                if counts["joint_decision_counts"] != old["joint_decision_counts"]:
                    raise ValueError("Phase B.1 frozen decisions changed")
    legit, proxy = cohorts.values()
    labels = np.array([row[1] for row in legit])
    features = profile([row for row in legit if row[1] == 1]), profile(proxy)
    buckets = {}
    for root in (False, True):
        for low, high in ((0, 40), (40, 80), (80, np.inf)):
            name = f"{'root' if root else 'deep'}_{low}_{high}"
            buckets[name] = tuple((f["root"] == root) & (f["length"] >= low) & (f["length"] < high)
                                  for f in features)
    result = {}
    for name, scores in predictions.items():
        positive, benign = scores[:len(legit)][labels == 1], scores[len(legit):]
        same_source_benign = scores[:len(legit)][labels == 0]
        warnings = {}
        for budget in ("0.1%", "0.01%"):
            maximum = len(benign) // (1000 if budget == "0.1%" else 10000)
            warnings[budget] = at_budget(positive, benign, maximum)
            threshold = warnings[budget]["diagnostic_threshold"]
            warnings[budget]["legitphish_benign_warnings"] = int((same_source_benign >= threshold).sum())
        result[name] = {
            "frozen_cutoff": models[name]["cutoff"],
            "cross_source_auc": auc(positive, benign),
            "within_legitphish_auc_62_benign": auc(positive, same_source_benign),
            "budgets": warnings,
            "score_quantiles": {key: dict(zip(("p01", "p10", "p50", "p90", "p99", "p999"),
                                              np.quantile(values, (.01, .1, .5, .9, .99, .999)).tolist()))
                                for key, values in (("positive", positive), ("benign_proxy", benign),
                                                    ("legitphish_benign", same_source_benign))},
            "route_length_strata": {key: {"positives": int(p.sum()), "benign": int(b.sum()),
                                         "auc": auc(positive[p], benign[b])}
                                    for key, (p, b) in buckets.items()},
        }
    return {"version": "phase-b2-v1", "inputs": evidence,
            "source_composition": dict(zip(("reported_positives", "benign_proxy"), map(composition, features))),
            "models": result, "phase_b1_frozen_decision_counts_reproduced": True,
            "scope": "Retrospective source-confounded development diagnostics. No deployable cutoff selected."}


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        print(json.dumps(run(diagnose), indent=2, sort_keys=True))
