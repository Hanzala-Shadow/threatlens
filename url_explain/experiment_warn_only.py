"""Compare the original training mix with a benign deep-link enrichment."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import SEED, sha256, write_json
from .evaluate_external import prepare_external, reference_population


def split_source(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return [(r["url"], int(r["label"]), r["domain_group"]) for r in csv.DictReader(stream)]


def class_counts(rows):
    return dict(Counter(str(row[1]) for row in rows))


def scores_for(pipeline, rows):
    if set(class_counts(rows)) != {"0", "1"}:
        raise ValueError("Each evaluation source must contain both classes")
    urls, labels, _ = zip(*rows)
    # Bound peak memory on corpora with long page URLs.
    scores = np.concatenate([
        pipeline.predict_proba(urls[start:start + 5000])[:, 1]
        for start in range(0, len(urls), 5000)
    ])
    return scores, np.array(labels)


def threshold_for(validation, budget):
    # Lowest threshold satisfying the false-positive cap for every source.
    # Step above the first disallowed score so ties cannot overshoot the cap.
    limits = []
    for scores, labels in validation.values():
        benign = np.sort(scores[labels == 0])[::-1]
        allowed = int(len(benign) * budget)
        limits.append(np.nextafter(benign[allowed], np.inf))
    return float(max(limits))


def measure(scores, labels, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel())
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "false_positive_rate": fp / (tn + fp),
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def run(args):
    print("Verifying PhiUSIIL reference partitions", flush=True)
    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    _, phiusiil_domains = reference_population(args.partitions, manifest)
    print("Preparing PhishTank, PhishStorm and Ebbu2017 URLs", flush=True)
    regression, _ = prepare_external(args.regression)
    fresh, fresh_preparation = prepare_external(args.fresh, assume_https=True)
    enrichment, _ = prepare_external(args.enrichment)
    regression_domains = {row[2] for row in regression}
    previous_domains = phiusiil_domains | regression_domains
    reserved_domains = previous_domains | {row[2] for row in fresh}
    tests = {
        "phishtank_regression": [row for row in regression if row[2] not in phiusiil_domains],
        "phishstorm_stress_test": [row for row in fresh if row[2] not in previous_domains],
    }
    available = [row for row in enrichment if row[2] not in reserved_domains]
    if not available:
        raise ValueError("No eligible enrichment-source URLs remain after domain exclusions")
    _, labels, domains = zip(*available)
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    added_indices, validation_indices = next(splitter.split(labels, labels, domains))
    enrich_train = [
        available[i] for i in added_indices
        if available[i][1] == 0 and urlsplit(available[i][0]).path not in ("", "/")
    ]
    if not enrich_train:
        raise ValueError("No eligible benign deep links remain after domain exclusions")
    validation = {
        "phiusiil": split_source(args.partitions, "validation"),
        "ebbu2017": [available[i] for i in validation_indices],
    }
    original = split_source(args.partitions, "train")
    variants = {
        "phiusiil_only": original,
        "phiusiil_plus_benign_deep_links": original + enrich_train,
    }
    results = {}
    for name, train in variants.items():
        print(f"Fitting {name} on {len(train):,} URLs", flush=True)
        pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ])
        urls, targets, _ = zip(*train)
        pipeline.fit(urls, targets)
        scored_validation = {source: scores_for(pipeline, rows) for source, rows in validation.items()}
        threshold = threshold_for(scored_validation, args.false_positive_budget)
        scored_tests = {source: scores_for(pipeline, rows) for source, rows in tests.items()}
        results[name] = {
            "training_counts": class_counts(train),
            "threshold": threshold,
            "validation": {source: measure(*pair, threshold) for source, pair in scored_validation.items()},
            "test": {source: measure(*pair, threshold) for source, pair in scored_tests.items()},
            "test_at_published_threshold": {
                source: measure(*pair, manifest["threshold"]) for source, pair in scored_tests.items()
            },
        }
        print(f"Finished {name} at threshold {threshold:.6f}", flush=True)
    return {
        "scikit_learn_version": sklearn.__version__,
        "seed": SEED,
        "published_threshold": manifest["threshold"],
        "phiusiil_split_manifest_sha256": manifest["split_manifest_sha256"],
        "source_sha256": {
            "PhishTank": sha256(args.regression),
            "PhishStorm": sha256(args.fresh),
            "Ebbu2017": sha256(args.enrichment),
        },
        "phishstorm_preparation_by_label": fresh_preparation,
        "benign_deep_links_added": len(enrich_train),
        "validation_false_positive_budget_per_source": args.false_positive_budget,
        "validation_counts": {name: class_counts(rows) for name, rows in validation.items()},
        "test_counts": {name: class_counts(rows) for name, rows in tests.items()},
        "test_domain_counts": {name: len({row[2] for row in rows}) for name, rows in tests.items()},
        "variants": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("regression", type=Path, help="PhishTank/Common Crawl CSV")
    parser.add_argument("fresh", type=Path, help="PhishStorm CSV with scheme-free URLs")
    parser.add_argument("enrichment", type=Path, help="Ebbu2017 CSV")
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--false-positive-budget", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 <= args.false_positive_budget < 1:
        parser.error("False-positive budget must be in [0, 1)")
    with threadpool_limits(limits=4):
        write_json(args.metrics, run(args))
