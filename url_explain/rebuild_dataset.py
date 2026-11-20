"""Build a new URL classifier and measure it on domain-disjoint development data."""

import argparse
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import PSL_VERSION, SEED, sha256, write_json
from .evaluate_external import prepare_external
from .experiment_warn_only import measure, scores_for, threshold_for
from .urls import NORMALIZER_VERSION

SOURCES = {
    "ebbu2017": ("ebbu2017.csv", "6103c4aa16bf79f1f9fac071646b00110c6ecc81010c9c1afed75b9a1b7eafee"),
    "phishtank_common_crawl": ("PhishTank.csv", "b2adb3b26dc28de3a9a29f89298c736d3eaa81ddce71a1f35b014b093deb5e8d"),
}
SOURCE_ROOT = "https://github.com/aI-area/PhishDetecting/blob/aedc3dd65fd92a187f5c174cd8a93a89588a98f6/dataset"


def load_sources(files):
    observations = defaultdict(list)
    audit = {}
    for source, path in files.items():
        filename, expected_sha = SOURCES[source]
        if sha256(path) != expected_sha:
            raise ValueError(f"{source} CSV does not match the pinned source checksum")
        rows, exclusions = prepare_external(path)
        audit[source] = {
            "sha256": expected_sha,
            "source_url": f"{SOURCE_ROOT}/{filename}",
            "input_counts_by_label": exclusions,
        }
        for row in rows:
            observations[row[0]].append((*row, source))
    usable = []
    for rows in observations.values():
        if len(rows) == 1:
            usable.append(rows[0])
            continue
        key = "cross_source_conflicts" if len({row[1] for row in rows}) > 1 else "cross_source_duplicates"
        for _, label, _, source in rows:
            audit[source]["input_counts_by_label"][str(label)][key] += 1
    return usable, audit


def split_by_domain(rows):
    strata = [f"{row[3]}:{row[1]}" for row in rows]
    groups = [row[2] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [test for _, test in splitter.split(strata, strata, groups)]
    indices = {
        "train": np.concatenate(folds[2:]),
        "validation": folds[1],
        "development_test": folds[0],
    }
    partitions = {name: [rows[i] for i in fold] for name, fold in indices.items()}
    domains = [{row[2] for row in part} for part in partitions.values()]
    if any(left & right for left, right in combinations(domains, 2)):
        raise ValueError("A domain was assigned to multiple partitions")
    return partitions


def by_source(rows, sources):
    grouped = {source: [] for source in sources}
    for url, label, domain, source in rows:
        grouped[source].append((url, label, domain))
    return grouped


def describe(rows):
    shapes = Counter()
    for url, label, _, source in rows:
        path = urlsplit(url).path
        shapes[(source, str(label), "deep" if path not in ("", "/") else "root")] += 1
    per_source = {}
    for (source, label, shape), count in shapes.items():
        per_source.setdefault(source, {}).setdefault(label, {})[shape] = count
    return {"url_count": len(rows), "domain_count": len({r[2] for r in rows}), "url_shape_by_source_and_label": per_source}


def run(files, budget):
    rows, source_audit = load_sources(files)
    print(f"Splitting {len(rows):,} unique URLs by domain", flush=True)
    partitions = split_by_domain(rows)
    train = partitions["train"]
    strata_sizes = Counter((row[3], row[1]) for row in train)
    # Give each source and class pair equal total influence during fitting.
    weights = [len(train) / (len(strata_sizes) * strata_sizes[(row[3], row[1])]) for row in train]
    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    print(f"Training from scratch on {len(train):,} URLs", flush=True)
    pipeline.fit([row[0] for row in train], [row[1] for row in train], classifier__sample_weight=weights)
    validation = by_source(partitions["validation"], files)
    scored_validation = {name: scores_for(pipeline, part) for name, part in validation.items()}
    threshold = threshold_for(scored_validation, budget)
    validation_metrics = {name: measure(*pair, threshold) for name, pair in scored_validation.items()}
    if any(metrics["false_positive_rate"] > budget for metrics in validation_metrics.values()):
        raise ValueError("Selected threshold exceeds the validation budget")
    development = by_source(partitions["development_test"], files)
    scored_development = {name: scores_for(pipeline, part) for name, part in development.items()}
    report = {
        "sources": source_audit,
        "seed": SEED,
        "scikit_learn_version": sklearn.__version__,
        "normalizer_version": NORMALIZER_VERSION,
        "suffix_list_version": PSL_VERSION,
        "model": "character 3–5 gram TF-IDF with logistic regression and equal source-class weights",
        "split_policy": "Five stratified domain folds over source and label. Fold 0 is development test, fold 1 is validation, and folds 2–4 are training.",
        "validation_false_positive_budget_per_source": budget,
        "threshold": threshold,
        "partitions": {name: describe(part) for name, part in partitions.items()},
        "validation": validation_metrics,
        "development_test": {name: measure(*pair, threshold) for name, pair in scored_development.items()},
        "fresh_temporal_holdout": "pending",
    }
    return report, pipeline, {row[2] for row in rows}


def save_candidate(output, report, pipeline, development_domains, *, version="url-rebuild-dev-1"):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "candidate"
        staging.mkdir()
        model_path = staging / "model.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        domain_path = staging / "development-domains.txt"
        with domain_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(f"{domain}\n" for domain in sorted(development_domains))
        manifest = {
            "model_version": version,
            "positive_class": 1,
            "normalizer_version": NORMALIZER_VERSION,
            "suffix_list_version": PSL_VERSION,
            "threshold": report["threshold"],
            "scikit_learn_version": sklearn.__version__,
            "model_sha256": sha256(model_path),
            "development_domains_sha256": sha256(domain_path),
            "sources": report["sources"],
        }
        write_json(staging / "manifest.json", manifest)
        os.rename(staging, output)
    report["candidate"] = manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ebbu2017", type=Path)
    parser.add_argument("phishtank_common_crawl", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--candidate", type=Path, help="New directory for the frozen experimental model")
    parser.add_argument("--false-positive-budget", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 <= args.false_positive_budget < 1:
        parser.error("False-positive budget must be in [0, 1)")
    if args.candidate and args.candidate.exists():
        parser.error("Candidate directory already exists")
    files = {source: getattr(args, source) for source in SOURCES}
    with threadpool_limits(limits=4):
        report, pipeline, domains = run(files, args.false_positive_budget)
        if args.candidate:
            save_candidate(args.candidate, report, pipeline, domains)
        write_json(args.metrics, report)
