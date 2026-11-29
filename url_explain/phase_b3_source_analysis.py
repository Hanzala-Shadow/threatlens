"""Phase B.3 source-aware, sanitized analysis of frozen URL detector scores."""
import ipaddress
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .phase_a_dataset_audit import read_json
from .phase_b1_frozen_comparison import run
from .phase_b2_score_diagnostics import at_budget, auc


def host_type(host, domain):
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if host == domain:
            return "registrable_host"
        if host == f"www.{domain}":
            return "www_host"
        if host.endswith(f".{domain}"):
            return "other_subdomain"
        return "other_host"
    return "literal_ip"


def structure(row):
    url, _, domain, _ = row
    p = urlsplit(url)
    length = len(url)
    return {
        "route": "root" if p.path in ("", "/") else "deep",
        "url_length": "under_40" if length < 40 else "40_to_79" if length < 80 else "80_plus",
        "query": "nonempty" if p.query else "none",
        "hostname": host_type(p.hostname, domain),
        "scheme": "https" if p.scheme == "https" else "http",
        "path_depth": str(min(3, sum(bool(part) for part in p.path.split("/")))),
        "digit_in_hostname": "yes" if re.search(r"[0-9]", p.hostname) else "no",
    }


def summarize(rows, scores, cutoff):
    labels = np.array([row[1] for row in rows])
    features = [structure(row) for row in rows]
    warned = scores >= cutoff
    positives, benign = labels == 1, labels == 0
    budgets = {
        label: at_budget(scores[positives], scores[benign], int(benign.sum()) // divisor)
        for label, divisor in (("0.1%", 1000), ("0.01%", 10000))
    }
    false_tail = benign & (scores >= budgets["0.1%"]["diagnostic_threshold"])
    missed = positives & ~warned
    strata = {}
    for feature in features[0]:
        values = np.array([item[feature] for item in features])
        strata[feature] = {}
        for value in sorted(set(values)):
            subset = values == value
            p, b = positives & subset, benign & subset
            strata[feature][value] = {
                "positives": int(p.sum()), "benign": int(b.sum()),
                "caught": int((p & warned).sum()), "warnings": int((b & warned).sum()),
                "recall": float(warned[p].mean()) if p.any() else None,
                "warning_rate": float(warned[b].mean()) if b.any() else None,
                "auc": auc(scores[p], scores[b]),
                "benign_in_top_tail": int((subset & false_tail).sum()),
                "missed": int((subset & missed).sum()),
            }
    def examples(mask, highest):
        indices = np.flatnonzero(mask)
        order = indices[np.argsort(-scores[indices] if highest else scores[indices], kind="stable")]
        return [{**features[i], "score": round(float(scores[i]), 6)} for i in order[:3]]
    return {"auc": auc(scores[positives], scores[benign]),
            "positive_rows": int(positives.sum()), "benign_rows": int(benign.sum()),
            "saved_cutoff_recall": float(warned[positives].mean()),
            "saved_cutoff_warning_rate": float(warned[benign].mean()),
            "budgets": budgets, "strata": strata,
            "sanitized_examples": {"highest_scoring_benign": examples(benign, True),
                                   "lowest_scoring_misses": examples(missed, False)}}


def diagnose(cohorts, evidence, predictions, models, summaries):
    old = read_json(Path("url_explain/reports/phase-b1-frozen-comparison.json"))
    if set(predictions) != {"tfidf", "hybrid", "routed"}:
        raise ValueError("Expected all three saved models")
    for name, route in summaries.items():
        for segment, groups in route.items():
            for label, group in groups.items():
                if name == "urlphish_v2" and label == "reported_positive":
                    continue
                old_name = "urlphish_benign" if name == "urlphish_v2" else name
                if group["joint_decision_counts"] != old["results"][old_name][segment][label]["joint_decision_counts"]:
                    raise ValueError("Frozen warning counts changed")
    offset, results = 0, {}
    for name, rows in cohorts.items():
        end = offset + len(rows)
        results[name] = {key: summarize(rows, scores[offset:end], models[key]["cutoff"])
                         for key, scores in predictions.items()}
        offset = end
    return {"version": "phase-b3-v1", "inputs": evidence, "cutoffs": {key: models[key]["cutoff"] for key in predictions},
            "historical_warning_counts_reproduced": True, "results": results}


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        print(json.dumps(run(diagnose, include_urlphish_positives=True), indent=2, sort_keys=True))
