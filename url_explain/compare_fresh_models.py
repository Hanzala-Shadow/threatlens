"""Fit two new URL models with shared features and domain-disjoint evaluation."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .boosted import boosted_pipeline, url_features
from .compare_architectures import benign_deep_links, evaluate_benign
from .data import SEED, domain_group, sha256, write_json
from .evaluate_rebuild import prepare
from .experiment_warn_only import threshold_for
from .model import load_model
from .rebuild_dataset import describe, save_candidate, split_by_domain
from .validate_training_data import BUDGET, by_source_scores, development_data, evaluate_legitphish, summarize

CATALOGS = {
    "awesome_selfhosted": (
        "https://github.com/awesome-selfhosted/awesome-selfhosted/blob/2a8926e0ac5014de75c00472319cdd6cb6a1f95d/README.md",
        "109460c347e749ed555eddd8b3feae08c82f33bb",
    ),
    "dmoz_directory": (
        "https://github.com/Anmol-Sharma/URL_CLASSIFICATION_SYSTEM/blob/bf6cd3b15fec925793fae1d6768837312effedb2/benign_url.csv",
        "b2f5fdb30d120222a4f332b2c1b181854c26b1f5",
    ),
}
MARKDOWN_LINK = re.compile(r"\[[^\]\n]+\]\((https?://[^\s)]+)\)")
TRAINING_WEIGHT = {
    ("ebbu2017", 0): 0.15, ("ebbu2017", 1): 0.20,
    ("phishtank_common_crawl", 0): 0.15, ("phishtank_common_crawl", 1): 0.20,
    ("dated_phishtank", 1): 0.10, ("public_apis", 0): 0.05, ("akamai_luda", 0): 0.15,
}


def catalog_deep_links(path, name, reserved):
    source, expected_blob = CATALOGS[name]
    raw = path.read_bytes()
    git_header = f"blob {len(raw)}\0".encode("ascii")
    if hashlib.sha1(git_header + raw).hexdigest() != expected_blob:
        raise ValueError(f"{name} input differs from the pinned source")
    text = raw.decode("utf-8-sig")
    if name == "dmoz_directory":
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
        if any(row["Lable"].strip() != "0" for row in rows):
            raise ValueError("The DMOZ export must contain only benign labels")
        links = [row["URL"].strip() for row in rows]
    else:
        links = MARKDOWN_LINK.findall("\n".join(line for line in text.splitlines() if line.startswith("- [")))
    eligible, audit = prepare(links, reserved)
    deep = {url: domain for url, domain in eligible.items() if urlsplit(url).path not in ("", "/")}
    if not deep:
        raise ValueError(f"No eligible deep links in {name}")
    audit["root_or_empty_path"] = len(eligible) - len(deep)
    return sorted(deep), {
        "source": source,
        "source_blob": expected_blob,
        "input_audit": audit,
        "domains": len(set(deep.values())),
    }


def deep_link_weights(train):
    strata = Counter((row[3], row[1]) for row in train)
    if set(strata) != TRAINING_WEIGHT.keys():
        raise ValueError("A required training class or source is missing")
    return [len(train) * TRAINING_WEIGHT[source, label] / strata[source, label] for _, label, _, source in train]


def fit_fresh(classifier, train):
    pipeline = Pipeline([
        ("features", url_features()),
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])
    pipeline.fit(
        [row[0] for row in train], [row[1] for row in train],
        classifier__sample_weight=deep_link_weights(train),
    )
    return pipeline


def calibrate(pipeline, validation_rows):
    scores = by_source_scores(pipeline, validation_rows)
    threshold = threshold_for({name: pair for name, pair in scores.items() if 0 in pair[1]}, BUDGET)
    metrics = summarize(scores, threshold)
    if any(result.get("false_positive_rate", 0) > BUDGET for result in metrics.values()):
        raise ValueError("False-warning cap was exceeded during calibration")
    return threshold, metrics


def run(args):
    rows, sources, _ = development_data(args)
    domains = {row[2] for row in rows}
    urls, audit = benign_deep_links(args.benign_deep_links, args.deep_link_audit, domains)
    rows.extend((url, 0, domain_group(url), "akamai_luda") for url in urls)
    sources["akamai_luda"] = {"source": audit["source_file"], "filtered_sample_sha256": audit["filtered_csv_sha256"]}
    reserved = {row[2] for row in rows}
    parts = split_by_domain(rows)
    classifiers = {
        "logistic_fresh": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        "boosted_fresh": boosted_pipeline().named_steps["classifier"],
    }
    models = {}
    reports = {}
    for name, classifier in classifiers.items():
        print(f"Training {name} from scratch on {len(parts['train']):,} URLs", flush=True)
        model = fit_fresh(classifier, parts["train"])
        threshold, metrics = calibrate(model, parts["validation"])
        models[name] = (model, threshold)
        reports[name] = {
            "threshold": threshold,
            "validation": metrics,
            "development_test": summarize(by_source_scores(model, parts["development_test"]), threshold),
            "model_iterations": int(np.max(model.named_steps["classifier"].n_iter_)),
        }
        if name == "logistic_fresh" and reports[name]["model_iterations"] >= classifier.max_iter:
            raise ValueError("Logistic regression hit its iteration cap")

    baseline = load_model(args.baseline)
    register = args.baseline / "development-domains.txt"
    manifest = json.loads((args.baseline / "manifest.json").read_text(encoding="utf-8"))
    if sha256(register) != manifest["development_domains_sha256"]:
        raise ValueError("Baseline development register checksum mismatch")
    if not set(register.read_text(encoding="utf-8").splitlines()) <= reserved:
        raise ValueError("Some baseline domains are missing from the shared exclusion set")
    models[baseline.version] = (baseline.pipeline, baseline.threshold)
    reports[baseline.version] = {"threshold": baseline.threshold, "model_sha256": manifest["model_sha256"]}
    print("Scoring held-out catalogs and LegitPhish with frozen thresholds", flush=True)

    catalog_urls = {}
    catalog_audits = {}
    for name in CATALOGS:
        catalog_urls[name], catalog_audits[name] = catalog_deep_links(getattr(args, name), name, reserved)
    for name, (model, threshold) in models.items():
        reports[name]["held_out_benign_catalogs"] = {
            source: evaluate_benign(model, threshold, links) for source, links in catalog_urls.items()
        }
        reports[name]["legitphish_comparison"] = evaluate_legitphish(args.legitphish, model, threshold, reserved)
        if name in classifiers:
            version = "url-" + name.replace("_", "-") + "-1"
            candidate = {"threshold": threshold, "sources": sources}
            save_candidate(args.artifacts / version, candidate, model, reserved, version=version)
            reports[name]["candidate"] = candidate["candidate"]
    return {
        "scikit_learn_version": sklearn.__version__,
        "sources": sources,
        "partitions": {name: describe(part) for name, part in parts.items()},
        "validation_false_warning_budget_per_source": BUDGET,
        "training_weight_by_source_and_label": {f"{source}:{label}": weight for (source, label), weight in TRAINING_WEIGHT.items()},
        "benign_catalog_audit": catalog_audits,
        "shared_features": "128 character 3–5 gram TF-IDF features and 14 URL structure features, standardized on training.",
        "models": reports,
        "scope": "Akamai is development data. The curated benign catalogs were held out; LegitPhish is a repeat comparison.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
        "deep_link_audit", "awesome_selfhosted", "dmoz_directory", "legitphish", "baseline", "artifacts", "report",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if any((args.artifacts / name).exists() for name in ("url-logistic-fresh-1", "url-boosted-fresh-1")):
        parser.error("A candidate output directory already exists")
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
