"""Compare training mixes on development data, then score one independent corpus."""

import argparse
import csv
import io
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import SEED, domain_group, sha256, write_json
from .evaluate_rebuild import BENIGN_SHA, BENIGN_SOURCE, PHISH_SHA, PHISH_SOURCE, prepare, read_benign, read_phishing
from .experiment_warn_only import measure, scores_for, threshold_for
from .model import load_model
from .rebuild_dataset import describe, load_sources, save_candidate, split_by_domain
from .urls import normalize_url

BASE = {"ebbu2017", "phishtank_common_crawl"}
BUDGET = 0.01
LEGITPHISH_SHA = "ff4d9bc3d64027eb9037dfa4916eef5314b185f6354bac87c15285f59ad0473e"
LEGITPHISH_MEMBER = "LegitPhish Dataset/url_features_extracted1.csv"


def development_data(args):
    rows, sources = load_sources({name: getattr(args, name) for name in sorted(BASE)})
    if (sha256(args.phishing), sha256(args.benign)) != (PHISH_SHA, BENIGN_SHA):
        raise ValueError("Supplemental inputs do not match the pinned source checksums")
    prior_domains = {row[2] for row in rows}
    dated_urls, dates = read_phishing(args.phishing)
    positives, positive_audit = prepare(dated_urls, prior_domains)
    negatives, negative_audit = prepare(read_benign(args.benign), prior_domains)
    conflicts = positives.keys() & negatives.keys()
    rows.extend((url, 1, domain, "dated_phishtank") for url, domain in positives.items() if url not in conflicts)
    rows.extend((url, 0, domain, "public_apis") for url, domain in negatives.items() if url not in conflicts)
    sources.update(
        dated_phishtank={"sha256": PHISH_SHA, "source_url": PHISH_SOURCE, "submission_dates": dates, "input_counts": positive_audit},
        public_apis={"sha256": BENIGN_SHA, "source_url": BENIGN_SOURCE, "input_counts": negative_audit},
    )
    return rows, sources, len(conflicts)


def by_source_scores(model, rows):
    scores, labels = scores_for(model, [(url, label, domain) for url, label, domain, _ in rows])
    sources = np.array([row[3] for row in rows])
    return {source: (scores[sources == source], labels[sources == source]) for source in sorted(set(sources))}


def summarize(scored, threshold):
    results = {}
    for name, (scores, labels) in scored.items():
        flagged = scores >= threshold
        labels_present = set(labels)
        if labels_present == {0, 1}:
            results[name] = measure(scores, labels, threshold)
        else:
            label = int(labels[0])
            rate = float(np.mean(flagged))
            results[name] = {"urls": len(labels), "warnings": int(flagged.sum()), ("recall" if label else "false_positive_rate"): rate}
    return results


def source_weights(rows, supplemented):
    counts = Counter((row[3], row[1]) for row in rows)
    # Keep each supplemental class to 10% of total training weight.
    base_share = 0.8 if supplemented else 1
    return [
        len(rows) * (base_share / 4 if source in BASE else 0.1) / counts[source, label]
        for _, label, _, source in rows
    ]


def fit(rows, supplemented):
    eligible = [row for row in rows if supplemented or row[3] in BASE]
    weights = source_weights(eligible, supplemented)
    model = Pipeline([
        ("vectorizer", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit([row[0] for row in eligible], [row[1] for row in eligible], classifier__sample_weight=weights)
    classifier = model.named_steps["classifier"]
    if np.max(classifier.n_iter_) >= classifier.max_iter:
        raise ValueError("Logistic regression reached its iteration cap")
    return model, describe(eligible), int(classifier.n_iter_[0])


def prepare_legitphish(path, reserved):
    if sha256(path) != LEGITPHISH_SHA:
        raise ValueError("LegitPhish archive does not match the pinned download")
    normalized = {}
    audit = {0: Counter(), 1: Counter()}
    unlabeled = 0
    with ZipFile(path) as archive, archive.open(LEGITPHISH_MEMBER) as member:
        for row in csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig", newline="")):
            source_label = row["ClassLabel"].strip()
            if not source_label:
                unlabeled += 1
                continue
            label = {"0": 1, "1": 0}[source_label]
            audit[label]["source_rows"] += 1
            try:
                url = normalize_url(row["URL"] or "")
            except ValueError:
                audit[label]["invalid_http_url"] += 1
                continue
            labels = normalized.setdefault(url, Counter())
            labels[label] += 1
    rows = []
    for url, counts in normalized.items():
        if len(counts) > 1:
            for label, count in counts.items():
                audit[label]["conflicting_label"] += count
            continue
        label, count = next(iter(counts.items()))
        audit[label]["duplicate"] += count - 1
        group = domain_group(url)
        if group in reserved:
            audit[label]["development_domain"] += 1
            continue
        rows.append((url, label, group, "legitphish_v2"))
    return rows, {
        "source": "https://data.mendeley.com/datasets/hx4m73v2sf/2",
        "archive_sha256": LEGITPHISH_SHA,
        "unlabeled_rows": unlabeled,
        "row_audit_by_label": audit,
        "population": describe(rows),
    }


def summarize_legitphish(rows, audit, scores, labels, threshold):
    deep_paths = np.array([urlsplit(row[0]).path not in ("", "/") for row in rows])
    benign_path_groups = {"root_or_empty": ~deep_paths, "deep": deep_paths}
    benign_path_metrics = {}
    for group, mask in benign_path_groups.items():
        group_scores = scores[mask & (labels == 0)]
        false_warnings = int((group_scores >= threshold).sum())
        benign_path_metrics[group] = {
            "benign_urls": len(group_scores),
            "false_warnings": false_warnings,
            "false_warning_rate": false_warnings / len(group_scores) if len(group_scores) else None,
        }
    return {
        **audit,
        "metrics": measure(scores, labels, threshold),
        "benign_path_metrics": benign_path_metrics,
        "passed_false_warning_budget": bool(np.mean(scores[labels == 0] >= threshold) <= BUDGET),
    }


def evaluate_legitphish(path, model, threshold, reserved):
    rows, audit = prepare_legitphish(path, reserved)
    scores, labels = scores_for(model, [(url, label, group) for url, label, group, _ in rows])
    return summarize_legitphish(rows, audit, scores, labels, threshold)


def run(args):
    previous = load_model(args.previous_candidate).pipeline.named_steps["classifier"]
    rows, sources, conflicts = development_data(args)
    print(f"Audited {len(rows):,} eligible development URLs", flush=True)
    parts = split_by_domain(rows)
    variants = {}
    models = {}
    for name, supplemented in (("two_source_control", False), ("supplemented", True)):
        print(f"Training {name}", flush=True)
        model, training, iterations = fit(parts["train"], supplemented)
        validation = by_source_scores(model, parts["validation"])
        threshold = threshold_for({source: pair for source, pair in validation.items() if 0 in pair[1]}, BUDGET)
        metrics = summarize(validation, threshold)
        if any(metric.get("false_positive_rate", 0) > BUDGET for metric in metrics.values()):
            raise ValueError("A development validation source exceeds the false-warning budget")
        recalls = [metric["recall"] for metric in metrics.values() if "recall" in metric]
        models[name] = model
        variants[name] = {
            "train": training, "solver_iterations": iterations, "threshold": threshold,
            "validation": metrics, "mean_validation_recall": float(np.mean(recalls)),
        }
    selected = max(variants, key=lambda name: variants[name]["mean_validation_recall"])
    threshold = variants[selected]["threshold"]
    print(f"Selected {selected} using validation; threshold frozen at {threshold:.6f}", flush=True)
    report = {
        "scikit_learn_version": sklearn.__version__,
        "sources": sources,
        "supplemental_cross_label_conflicts": conflicts,
        "prior_rebuild_solver_iterations": int(previous.n_iter_[0]),
        "solver_iteration_cap": previous.max_iter,
        "false_warning_budget_per_source": BUDGET,
        "partitions": {part: describe(data) for part, data in parts.items()},
        "selection": "Highest mean validation recall across phishing sources, using a threshold capped at 1% false warnings on each benign source.",
        "variants": variants,
        "selected_variant": selected,
        "threshold": threshold,
    }
    reserved = {row[2] for row in rows}
    model = models[selected]
    save_candidate(args.candidate, report, model, reserved, version="url-rebuild-dev-2")
    for name, pipeline in models.items():
        scored = by_source_scores(pipeline, parts["development_test"])
        variants[name]["development_test"] = summarize(scored, variants[name]["threshold"])
    report["independent_test"] = evaluate_legitphish(args.legitphish, model, threshold, reserved)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "legitphish", "previous_candidate", "candidate", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.candidate.exists():
        parser.error("Candidate directory already exists")
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
