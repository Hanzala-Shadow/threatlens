"""Test calibration-only and deep-link refits of the original URL pipelines."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .compare_architectures import benign_deep_links
from .compare_fresh_models import CATALOGS, TRAINING_WEIGHT, catalog_deep_links, deep_link_weights
from .data import domain_group, sha256, write_json
from .experiment_warn_only import scores_for, threshold_for
from .model import load_model
from .rebuild_dataset import describe, save_candidate, split_by_domain
from .validate_training_data import BUDGET, by_source_scores, development_data, prepare_legitphish, summarize, summarize_legitphish

BASELINE_NAMES = ("url-rebuild-dev-2", "url-boosted-dev-1")
REFIT_NAMES = ("url-logistic-deep-link-refit-1", "url-boosted-deep-link-refit-1")


def bucket(domain):
    digest = hashlib.sha256(domain.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5


def predict_benign(pipeline, links):
    return np.concatenate([
        pipeline.predict_proba(links[start:start + 5000])[:, 1]
        for start in range(0, len(links), 5000)
    ])


def operating_point(threshold, validation, development, catalogs, phishing):
    val = summarize(validation, threshold)
    return {
        "threshold": threshold,
        "validation": val,
        "validation_passes_each_source": all(result.get("false_positive_rate", 0) <= BUDGET for result in val.values()),
        "mean_validation_recall": float(np.mean([result["recall"] for result in val.values() if "recall" in result])),
        "development_test": summarize(development, threshold),
        "benign_catalogs": {
            name: {
                "urls": len(scores),
                "false_warnings": int((scores >= threshold).sum()),
                "false_warning_rate": float(np.mean(scores >= threshold)),
            }
            for name, scores in catalogs.items()
        },
        "legitphish": summarize_legitphish(*phishing, threshold),
    }


def prepare_deep_link_splits(args):
    rows, sources, _ = development_data(args)
    original_domains = {row[2] for row in rows}
    parts = split_by_domain(rows)
    urls, audit = benign_deep_links(args.benign_deep_links, args.deep_link_audit, original_domains)
    for url in urls:
        domain = domain_group(url)
        fold = bucket(domain)
        part = "validation" if fold == 0 else "development_test" if fold == 1 else "train"
        parts[part].append((url, 0, domain, "akamai_luda"))
    sources["akamai_luda"] = {"source": audit["source_file"], "filtered_sample_sha256": audit["filtered_csv_sha256"]}
    domain_sets = {name: {row[2] for row in data} for name, data in parts.items()}
    reserved = set.union(*domain_sets.values())
    if len(reserved) != sum(map(len, domain_sets.values())):
        raise ValueError("Development partitions share a domain")
    return parts, sources, original_domains, reserved


def run(args):
    parts, sources, original_domains, reserved = prepare_deep_link_splits(args)
    comparators = {}
    for name in BASELINE_NAMES:
        path = args.artifacts / name
        baseline = load_model(path)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        register = path / "development-domains.txt"
        if sha256(register) != manifest["development_domains_sha256"] or set(register.read_text().splitlines()) != original_domains:
            raise ValueError(f"{name} has a different development domain register")
        comparators[name] = baseline

    candidates = {name: (model.pipeline, model.threshold) for name, model in comparators.items()}
    train = parts["train"]
    weights = deep_link_weights(train)
    for old_name, new_name in zip(BASELINE_NAMES, REFIT_NAMES):
        print(f"Refitting {old_name} with its original features on {len(train):,} URLs", flush=True)
        pipeline = clone(comparators[old_name].pipeline)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit([row[0] for row in train], [row[1] for row in train], classifier__sample_weight=weights)
        candidates[new_name] = (pipeline, None)

    thresholds = {}
    for name, (model, _) in candidates.items():
        validation = by_source_scores(model, parts["validation"])
        calibrated = threshold_for({key: pair for key, pair in validation.items() if 0 in pair[1]}, BUDGET)
        thresholds[name] = (validation, calibrated)
    print("Calibration frozen; evaluating shared comparison cohorts", flush=True)
    catalog_urls = {name: catalog_deep_links(getattr(args, name), name, reserved)[0] for name in CATALOGS}
    phish_rows, phish_audit = prepare_legitphish(args.legitphish, reserved)
    phish_input = [(url, label, group) for url, label, group, _ in phish_rows]
    results = {}
    for name, (model, original_threshold) in candidates.items():
        validation, calibrated = thresholds[name]
        development = by_source_scores(model, parts["development_test"])
        catalogs = {key: predict_benign(model, links) for key, links in catalog_urls.items()}
        phish = (phish_rows, phish_audit, *scores_for(model, phish_input))
        results[name] = {"calibrated": operating_point(calibrated, validation, development, catalogs, phish)}
        if not results[name]["calibrated"]["validation_passes_each_source"]:
            raise ValueError(f"{name} exceeds the calibration budget")
        if original_threshold is not None:
            results[name]["original_threshold"] = operating_point(original_threshold, validation, development, catalogs, phish)
        else:
            model_report = {"threshold": calibrated, "sources": sources}
            save_candidate(args.artifacts / name, model_report, model, reserved, version=name)
            results[name]["candidate"] = model_report["candidate"]
        print(f"Evaluated {name}", flush=True)

    return {
        "scikit_learn_version": sklearn.__version__,
        "sources": sources,
        "partitions": {name: describe(data) for name, data in parts.items()},
        "validation_false_warning_budget_per_source": BUDGET,
        "training_weights": {f"{source}:{label}": weight for (source, label), weight in TRAINING_WEIGHT.items()},
        "comparison_sources": {name: source[0] for name, source in CATALOGS.items()},
        "scope": "The original feature pipelines are cloned without fitted state. Base development splits are reused. Akamai is split by domain; external comparison cohorts have been used in earlier reports.",
        "models": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
        "deep_link_audit", "awesome_selfhosted", "dmoz_directory", "legitphish", "artifacts", "report",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if any((args.artifacts / name).exists() for name in REFIT_NAMES):
        parser.error("A refit output directory already exists")
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
