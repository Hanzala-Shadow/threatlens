"""Test URLBERT with separate hostname and path TF-IDF channels."""

import argparse
import json
import warnings
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links, deep_link_weights
from .compare_host_path import by_source, evaluate, slices, text_channel
from .compare_url_components import hosts, paths
from .compare_urlbert import MODEL_FILES, FrozenEncoder
from .data import SEED, domain_group, sha256, write_json
from .evaluate_hannousse_holdout import load_holdout
from .experiment_warn_only import threshold_for
from .rebuild_dataset import describe
from .validate_training_data import BUDGET, prepare_legitphish


def urls(rows):
    return [row[0] for row in rows]


def routed_features(embeddings, links):
    deep = np.asarray(
        [urlsplit(link).path not in ("", "/") for link in links], dtype=embeddings.dtype,
    )[:, None]
    return np.hstack((embeddings, (1 - deep) * embeddings, deep * embeddings, deep))


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    previous = json.loads(args.urlbert_report.read_text(encoding="utf-8"))
    held = json.loads(args.holdout_report.read_text(encoding="utf-8"))
    if (sources != previous["sources"] or sha256(args.holdout) != held["dataset_sha256"]
            or {name: sha256(args.checkpoint / name) for name in MODEL_FILES} != previous["checkpoint_sha256"]):
        raise ValueError("The original inputs do not match the frozen incumbent")
    train = parts["train"]
    validation = parts["validation"]
    encoder = FrozenEncoder(args.checkpoint, batch_size=64)
    scaler = StandardScaler()
    lexical = None if args.routed else FeatureUnion([
        ("hostname", text_channel(hosts)), ("path", text_channel(paths)),
    ])
    model = LogisticRegression(solver="lbfgs" if args.routed else "liblinear", max_iter=1000, random_state=SEED)
    if args.recalibrate:
        historical = json.loads(args.recalibrate.read_text(encoding="utf-8"))
        if sha256(args.model) != historical["model_sha256"]:
            raise ValueError("The saved routed artifact differs from the previous run")
        saved = joblib.load(args.model)
        if not saved["routed"] or saved["checkpoint_sha256"] != previous["checkpoint_sha256"]:
            raise ValueError("Expected the original routed head and encoder")
        scaler, model = saved["scaler"], saved["head"]
    else:
        print(f"Encoding {len(train):,} training URLs", flush=True)
        semantic = scaler.fit_transform(encoder.embed(urls(train)))
        training_features = (
            routed_features(semantic, urls(train)) if args.routed
            else hstack((semantic, lexical.fit_transform(urls(train))), format="csr")
        )
        del semantic
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(training_features, [row[1] for row in train], sample_weight=deep_link_weights(train))
        del training_features

    def predict(rows):
        links = urls(rows)
        semantic = scaler.transform(encoder.embed(links))
        features = (
            routed_features(semantic, links) if args.routed
            else hstack((semantic, lexical.transform(links)), format="csr")
        )
        return model.predict_proba(features)[:, 1]

    print("Scoring validation to freeze the candidate threshold", flush=True)
    validation_scores = predict(validation)
    calibration = {name: values for name, values in by_source(validation, validation_scores).items()
                   if (values[1] == 0).any()}
    threshold = threshold_for(calibration, BUDGET)
    validation_metrics = evaluate(validation, validation_scores, threshold, slices(validation))
    if any(validation_metrics[name]["false_warning_rate"] > BUDGET for name in calibration):
        raise ValueError("Candidate exceeded the validation cap")
    if args.recalibrate:
        # Reserve half the observed warning budget as margin for source shift.
        target = BUDGET / 2
        validation_slices = slices(validation)
        route_thresholds = {}
        for route in ("root", "deep"):
            mask = validation_slices[route]
            groups = by_source([row for row, include in zip(validation, mask) if include], validation_scores[mask])
            benign_groups = {name: pair for name, pair in groups.items() if (pair[1] == 0).any()}
            route_thresholds[route] = threshold_for(benign_groups, target)
        policies = {
            "global_half_budget": {"root": threshold_for(calibration, target), "deep": threshold_for(calibration, target)},
            "route_half_budget": route_thresholds,
        }
    else:
        joblib.dump({"scaler": scaler, "lexical": lexical, "head": model, "threshold": threshold,
                     "routed": args.routed, "checkpoint_sha256": previous["checkpoint_sha256"]}, args.model, compress=3)
    print("Candidate threshold frozen; preparing the unchanged holdout", flush=True)
    legit, _ = prepare_legitphish(args.legitphish, reserved)
    comparison_domains = {row[2] for row in legit}
    for name in CATALOGS:
        links, _ = catalog_deep_links(getattr(args, name), name, reserved)
        comparison_domains.update(map(domain_group, links))
    rows, counts = load_holdout(args.holdout, reserved, comparison_domains)
    if (describe(rows) != held["population"]
            or {str(label): dict(values) for label, values in counts.items()} != held["audit_by_label"]):
        raise ValueError("Hannousse cohort does not match the previous run")
    holdout_scores = predict(rows)
    report = {
        "scope": "Reused Hannousse holdout chosen before training. Results are comparative, not an untouched final evaluation.",
        "architecture": "Shared URLBERT weights with root and deep-link residual heads" if args.routed
        else "URLBERT with separate hostname and path n-grams",
        "holdout_sha256": held["dataset_sha256"], "model_sha256": sha256(args.model),
        "threshold": threshold, "validation": validation_metrics,
        "routed" if args.routed else "hybrid": evaluate(rows, holdout_scores, threshold, slices(rows)),
        "incumbent": held["models"]["urlbert"]["metrics"],
    }
    if args.recalibrate:
        holdout_slices = slices(rows)
        report["calibration_target"] = target
        report["policies"] = {
            name: {
                "thresholds": thresholds,
                "validation": evaluate(validation, validation_scores, np.where(
                    validation_slices["deep"], thresholds["deep"], thresholds["root"],
                ), validation_slices),
                "holdout": evaluate(rows, holdout_scores, np.where(
                    holdout_slices["deep"], thresholds["deep"], thresholds["root"],
                ), holdout_slices),
            }
            for name, thresholds in policies.items()
        }
    write_json(args.report, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "legitphish", *CATALOGS, "holdout", "holdout_report",
                 "urlbert_report", "checkpoint", "model", "report"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--routed", action="store_true")
    parser.add_argument("--recalibrate", type=Path, help="Prior routed report for a saved artifact")
    args = parser.parse_args()
    if args.recalibrate and not args.routed:
        parser.error("--recalibrate requires --routed")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run(args)
