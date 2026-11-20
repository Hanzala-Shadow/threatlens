"""Compare a new gradient-boosted classifier against the saved logistic baseline."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .boosted import boosted_pipeline
from .data import domain_group, sha256, write_json
from .experiment_warn_only import threshold_for
from .model import load_model
from .rebuild_dataset import describe, save_candidate, split_by_domain
from .validate_training_data import BUDGET, by_source_scores, development_data, evaluate_legitphish, source_weights, summarize
from .urls import normalize_url


def benign_deep_links(path, audit_path, reserved):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if sha256(path) != audit["filtered_csv_sha256"]:
        raise ValueError("Benign CSV does not match the Akamai sample audit")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    urls = [normalize_url(row["url"]) for row in rows]
    if any(row["label"] != "0" for row in rows):
        raise ValueError("Expected the benign-only deep-link cohort")
    if any(urlsplit(url).path in ("", "/") or domain_group(url) in reserved for url in urls):
        raise ValueError("A sample URL is a root URL or overlaps a development domain")
    if len(set(urls)) != len(urls) or len(urls) != audit["eligible_deep_links"]:
        raise ValueError("Deep-link sample size or uniqueness does not match the audit")
    return urls, audit


def evaluate_benign(pipeline, threshold, urls):
    scores = np.concatenate([
        pipeline.predict_proba(urls[i:i + 5000])[:, 1]
        for i in range(0, len(urls), 5000)
    ])
    warnings = int(np.sum(scores >= threshold))
    return {
        "urls": len(urls),
        "false_warnings": warnings,
        "false_warning_rate": warnings / len(urls),
        "passed_budget": warnings / len(urls) <= BUDGET,
    }


def run(args):
    baseline = load_model(args.baseline)
    baseline_manifest = json.loads((args.baseline / "manifest.json").read_text(encoding="utf-8"))
    rows, sources, _ = development_data(args)
    reserved = {row[2] for row in rows}
    domain_file = args.baseline / "development-domains.txt"
    if sha256(domain_file) != baseline_manifest["development_domains_sha256"]:
        raise ValueError("Baseline domain register failed checksum validation")
    if reserved != set(domain_file.read_text(encoding="utf-8").splitlines()):
        raise ValueError("The experiment does not reproduce the baseline development domains")
    partitions = split_by_domain(rows)
    train = partitions["train"]
    baseline_report = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    prior_variant = baseline_report["variants"][baseline_report["selected_variant"]]
    if (baseline_manifest["model_sha256"] != baseline_report["candidate"]["model_sha256"]
            or prior_variant["train"] != describe(train)
            or baseline_report["partitions"] != {name: describe(part) for name, part in partitions.items()}):
        raise ValueError("The experiment does not match the baseline model or partitions")

    print(f"Training gradient boosting from scratch on {len(train):,} URLs", flush=True)
    model = boosted_pipeline()
    model.fit(
        [row[0] for row in train], [row[1] for row in train],
        classifier__sample_weight=source_weights(train, supplemented=True),
    )
    validation = by_source_scores(model, partitions["validation"])
    threshold = threshold_for({name: pair for name, pair in validation.items() if 0 in pair[1]}, BUDGET)
    metrics = summarize(validation, threshold)
    if any(result.get("false_positive_rate", 0) > BUDGET for result in metrics.values()):
        raise ValueError("Gradient boosting exceeded the validation false-warning cap")
    print(f"Frozen threshold {threshold:.6f}; scoring both comparison cohorts", flush=True)
    deep_links, audit = benign_deep_links(args.benign_deep_links, args.deep_link_audit, reserved)
    report = {
        "sources": sources,
        "threshold": threshold,
        "scikit_learn_version": sklearn.__version__,
        "models": {
            baseline.version: {
                "model_sha256": baseline_manifest["model_sha256"],
                "threshold": baseline.threshold,
                "validation": prior_variant["validation"],
                "legitphish": baseline_report["independent_test"],
                "akamai_benign_deep_links": evaluate_benign(baseline.pipeline, baseline.threshold, deep_links),
            },
            "url-boosted-dev-1": {
                "threshold": threshold,
                "training_rows": len(train),
                "boosting_iterations": model.named_steps["classifier"].n_iter_,
                "validation": metrics,
                "legitphish": evaluate_legitphish(args.legitphish, model, threshold, reserved),
                "akamai_benign_deep_links": evaluate_benign(model, threshold, deep_links),
            },
        },
        "akamai_sample_sha256": audit["filtered_csv_sha256"],
        "validation_false_positive_budget_per_source": BUDGET,
        "comparison_note": "The external cohorts are previously reported benchmarks. The boosted model and threshold were fixed on development data before scoring.",
    }
    boosted = report["models"]["url-boosted-dev-1"]["legitphish"]
    original = report["models"][baseline.version]["legitphish"]
    if boosted["population"] != original["population"] or boosted["archive_sha256"] != original["archive_sha256"]:
        raise ValueError("The LegitPhish evaluation populations differ")
    save_candidate(args.candidate, report, model, reserved, version="url-boosted-dev-1")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "legitphish",
        "benign_deep_links", "deep_link_audit", "baseline", "baseline_report", "candidate", "report",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.candidate.exists():
        parser.error("Candidate directory already exists")
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
