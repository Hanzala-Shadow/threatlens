"""Compare separate hostname and path channels with validation-frozen thresholds."""

import argparse
import json
import warnings
from collections import Counter
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links, deep_link_weights
from .compare_url_components import hosts, paths
from .data import SEED, domain_group, sha256, write_json
from .experiment_warn_only import threshold_for
from .rebuild_dataset import describe
from .validate_training_data import BUDGET, prepare_legitphish


def text_channel(component):
    return make_pipeline(
        FunctionTransformer(component),
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, lowercase=False),
    )


def fit_model(components, rows):
    features = FeatureUnion([(component.__name__, text_channel(component)) for component in components])
    classifier = LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED)
    pipeline = make_pipeline(features, classifier)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(
            [row[0] for row in rows], [row[1] for row in rows],
            logisticregression__sample_weight=deep_link_weights(rows),
        )
    return pipeline


def lexical_scores(model, rows):
    urls = [row[0] for row in rows]
    return np.concatenate([
        model.predict_proba(urls[start:start + 5000])[:, 1]
        for start in range(0, len(urls), 5000)
    ])


def by_source(rows, scores):
    sources = np.array([row[3] for row in rows])
    labels = np.array([row[1] for row in rows])
    result = {}
    for source in sorted(set(sources)):
        mask = sources == source
        result[source] = scores[mask], labels[mask]
    return result


def metrics(labels, flags):
    totals = Counter(labels)
    warnings = Counter(label for label, flag in zip(labels, flags) if flag)
    recall = warnings[1] / totals[1] if totals[1] else None
    fpr = warnings[0] / totals[0] if totals[0] else None
    return {
        "benign": totals[0], "phishing": totals[1],
        "false_warnings": warnings[0], "detected_phishing": warnings[1],
        "recall": recall, "false_warning_rate": fpr,
        "balanced_accuracy": (recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None,
    }


def literal_ip(host):
    try:
        ip_address(host)
    except ValueError:
        return False
    return True


def slices(rows):
    source_names = np.array([row[3] for row in rows])
    parsed = [urlsplit(row[0]) for row in rows]
    deep = np.array([url.path not in ("", "/") for url in parsed])
    ip = np.array([literal_ip(url.hostname) for url in parsed])
    return {
        "all": np.ones(len(rows), dtype=bool),
        "root": ~deep, "deep": deep, "hostname": ~ip, "literal_ip": ip,
        **{name: source_names == name for name in sorted(set(source_names))},
    }


def evaluate(rows, scores, threshold, cohort_slices):
    labels = np.array([row[1] for row in rows])
    flags = scores >= threshold
    return {name: metrics(labels[mask], flags[mask]) for name, mask in cohort_slices.items()}


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    train, validation = parts["train"], parts["validation"]
    cohort_rows = {"development_test": parts["development_test"]}
    fitted = {}
    args.artifacts.mkdir(parents=True, exist_ok=True)
    for name, components in (("hostname_only", [hosts]), ("hostname_and_path", [hosts, paths])):
        print(f"Fitting {name} on {len(train):,} URLs", flush=True)
        pipeline = fit_model(components, train)
        validation_scores = lexical_scores(pipeline, validation)
        calibration = {k: pair for k, pair in by_source(validation, validation_scores).items() if 0 in pair[1]}
        threshold = threshold_for(calibration, BUDGET)
        validation_metrics = evaluate(validation, validation_scores, threshold, slices(validation))
        if any(validation_metrics[name]["false_warning_rate"] > BUDGET for name in calibration):
            raise ValueError("Frozen threshold exceeded the validation cap")
        artifact = args.artifacts / f"{name}.joblib"
        joblib.dump({"pipeline": pipeline, "threshold": threshold}, artifact, compress=3)
        fitted[name] = (pipeline, threshold, validation_metrics, sha256(artifact))
    print("Both lexical candidates frozen; preparing comparison cohorts", flush=True)

    cohort_rows["reused_legitphish"], audit = prepare_legitphish(args.legitphish, reserved)
    previous = json.loads(args.urlbert_report.read_text(encoding="utf-8"))
    if (audit["population"] != previous["urlbert"]["legitphish"]["population"]
            or len(train) != previous["train_urls"] or sources != previous["sources"]):
        raise ValueError("Comparison data differs from the saved URLBERT run")
    for name in CATALOGS:
        urls, _ = catalog_deep_links(getattr(args, name), name, reserved)
        cohort_rows[name] = [(url, 0, domain_group(url), name) for url in urls]
    masks = {name: slices(rows) for name, rows in cohort_rows.items()}
    results = {}
    for name, (pipeline, threshold, validation_metrics, digest) in fitted.items():
        print(f"Scoring {name}", flush=True)
        results[name] = {
            "threshold": threshold, "artifact_sha256": digest, "validation": validation_metrics,
            "cohorts": {
                cohort: evaluate(rows, lexical_scores(pipeline, rows), threshold, masks[cohort])
                for cohort, rows in cohort_rows.items()
            },
        }
    return {
        "scope": "Domain-disjoint development test and previously used external cohorts. No fresh holdout was scored.",
        "sources": sources,
        "partitions": {name: describe(rows) for name, rows in parts.items()},
        "scikit_learn_version": sklearn.__version__,
        "validation_false_warning_budget_per_source": BUDGET,
        "models": results,
        "historical_urlbert": previous["urlbert"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "legitphish", *CATALOGS, "urlbert_report", "artifacts", "report"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
