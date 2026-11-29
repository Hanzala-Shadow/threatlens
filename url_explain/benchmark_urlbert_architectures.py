"""Compare saved URLBERT architectures at frozen validation operating points."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links
from .compare_host_path import evaluate, slices
from .compare_urlbert import MODEL_FILES, FrozenEncoder, fit_head
from .compare_urlbert_channels import routed_features, urls
from .data import domain_group, sha256, write_json
from .evaluate_hannousse_holdout import load_holdout
from .validate_training_data import BUDGET, prepare_legitphish


def load_report(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def score_cohort(rows, encoder, original, hybrid, routed, thresholds):
    links = urls(rows)
    encoded = encoder.embed(links)
    scores = {
        "original": original.predict_proba(encoded)[:, 1],
        "hybrid": hybrid["head"].predict_proba(hstack((
            hybrid["scaler"].transform(encoded), hybrid["lexical"].transform(links),
        ), format="csr"))[:, 1],
        "routed": routed["head"].predict_proba(
            routed_features(routed["scaler"].transform(encoded), links)
        )[:, 1],
    }
    masks = slices(rows)
    models = {}
    diagnostics = {}
    labels = np.asarray([row[1] for row in rows])
    for name, cut in thresholds.items():
        head = name if name in scores else "routed"
        models[name] = evaluate(rows, scores[head], np.where(masks["deep"], cut["deep"], cut["root"]), masks)
    for name, values in scores.items():
        diagnostics[name] = {}
        for segment, mask in masks.items():
            target = labels[mask]
            if not target.any() or target.all():
                continue
            predictions = values[mask]
            fpr, recall, _ = roc_curve(target, predictions, drop_intermediate=False)
            diagnostics[name][segment] = {
                "roc_auc": roc_auc_score(target, predictions),
                "average_precision": average_precision_score(target, predictions),
                "retrospective_recall_at_1pct": float(recall[fpr <= BUDGET].max()),
            }
    return {"rows": len(rows), "models": models, "ranking_diagnostics": diagnostics}


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    previous = load_report(args.reports, "urlbert-comparison")
    held = load_report(args.reports, "hannousse-holdout")
    checkpoint = {name: sha256(args.checkpoint / name) for name in MODEL_FILES}
    if (sources != previous["sources"] or sha256(args.holdout) != held["dataset_sha256"]
            or checkpoint != previous["checkpoint_sha256"]):
        raise ValueError("Benchmark inputs differ from the original run")
    hybrid_report = load_report(args.reports, "urlbert-channel-comparison")
    routed_report = load_report(args.reports, "urlbert-routed-comparison")
    calibrated = load_report(args.reports, "urlbert-route-calibration")
    hybrid_file = args.models / "urlbert_channels.joblib"
    routed_file = args.models / "urlbert_routed.joblib"
    if (sha256(hybrid_file) != hybrid_report["model_sha256"]
            or sha256(routed_file) != routed_report["model_sha256"]):
        raise ValueError("The saved candidate heads differ from their recorded hashes")
    hybrid, routed = joblib.load(hybrid_file), joblib.load(routed_file)
    thresholds = {
        name: dict.fromkeys(("root", "deep"), cfg["threshold"])
        for name, cfg in (("original", previous["urlbert"]), ("hybrid", hybrid), ("routed", routed))
    }
    thresholds.update({name: q["thresholds"] for name, q in calibrated["policies"].items()})
    legit, _ = prepare_legitphish(args.legitphish, reserved)
    comparison_domains = {row[2] for row in legit}
    catalogs = {}
    for name in CATALOGS:
        links, _ = catalog_deep_links(getattr(args, name), name, reserved)
        catalogs[name] = [(url, 0, domain_group(url), name) for url in links]
        comparison_domains.update(row[2] for row in catalogs[name])
    hannousse, _ = load_holdout(args.holdout, reserved, comparison_domains)
    cohorts = {
        "hannousse": hannousse, "development_test": parts["development_test"],
        **catalogs, "legitphish": legit,
    }
    encoder = FrozenEncoder(args.checkpoint, batch_size=64)
    original = fit_head(encoder, parts["train"])
    report = {
        "scope": "Previously evaluated cohorts. Thresholds are frozen; retrospective recall is a ranking diagnostic using evaluation labels.",
        "thresholds": thresholds, "cohorts": {},
    }
    for name, rows in cohorts.items():
        print(f"Scoring {name} ({len(rows):,} URLs)", flush=True)
        result = score_cohort(rows, encoder, original, hybrid, routed, thresholds)
        if name == "hannousse":
            references = {"original": held["models"]["urlbert"]["metrics"], "hybrid": hybrid_report["hybrid"],
                          "routed": routed_report["routed"]}
            for model, expected in references.items():
                for segment in ("all", "root", "deep"):
                    if result["models"][model][segment] != expected[segment]:
                        raise ValueError(f"Previous Hannousse scores did not reproduce for {model} / {segment}")
        report["cohorts"][name] = result
        write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "legitphish", *CATALOGS, "holdout", "reports", "models", "checkpoint", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run(parser.parse_args())
