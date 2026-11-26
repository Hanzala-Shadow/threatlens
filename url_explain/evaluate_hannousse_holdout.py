"""Score the unchanged URL candidates on the Hannousse–Yahiouche CSV."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links
from .compare_host_path import by_source, evaluate, lexical_scores, slices
from .data import domain_group, sha256, write_json
from .experiment_warn_only import threshold_for
from .rebuild_dataset import describe
from .urls import normalize_url
from .validate_training_data import BUDGET, prepare_legitphish

LABELS = {"legitimate": 0, "phishing": 1}
SOURCE = "https://data.mendeley.com/datasets/c2gw7fy2j4/3"


def load_holdout(path, development_domains, comparison_domains):
    counts = {label: Counter() for label in LABELS.values()}
    observations = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"url", "status"} <= set(reader.fieldnames or ()):
            raise ValueError("Expected the original URL and status columns")
        for entry in reader:
            label = LABELS[entry["status"]]
            counts[label]["input"] += 1
            try:
                url = normalize_url(entry["url"])
            except ValueError:
                counts[label]["invalid_http_url"] += 1
                continue
            observations[url][label] += 1

    rows = []
    for url, labels in observations.items():
        if len(labels) > 1:
            for label, count in labels.items():
                counts[label]["conflicting_url_rows"] += count
            continue
        label, count = next(iter(labels.items()))
        counts[label]["duplicate_rows"] += count - 1
        domain = domain_group(url)
        if domain in development_domains:
            counts[label]["development_domain_overlap"] += 1
        elif domain in comparison_domains:
            counts[label]["prior_comparison_domain_overlap"] += 1
        else:
            counts[label]["eligible"] += 1
            rows.append((url, label, domain, "hannousse_yahiouche"))
    if {row[1] for row in rows} != set(LABELS.values()):
        raise ValueError("The filtered holdout must contain both classes")
    return rows, counts


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    lexical = json.loads(args.lexical_report.read_text(encoding="utf-8"))
    if (lexical["sources"] != sources
            or lexical["partitions"] != {name: describe(rows) for name, rows in parts.items()}):
        raise ValueError("The original development data could not be reproduced")
    history, _ = prepare_legitphish(args.legitphish, reserved)
    comparison_domains = {row[2] for row in history}
    for name in CATALOGS:
        urls, _ = catalog_deep_links(getattr(args, name), name, reserved)
        comparison_domains.update(map(domain_group, urls))
    rows, counts = load_holdout(args.holdout, reserved, comparison_domains)
    masks = slices(rows)
    results = {
        "source": SOURCE,
        "dataset_sha256": sha256(args.holdout),
        "source_collection_period": "May 2020",
        "scope": "Different-source holdout with development, LegitPhish and benign-catalog domains excluded. Later-period generalization and URLBERT pretraining overlap are unverified.",
        "audit_by_label": counts,
        "population": describe(rows),
        "validation_false_warning_budget_per_source": BUDGET,
        "models": {},
    }
    print(
        f"Holdout after exclusions: {counts[0]['eligible']:,} benign and {counts[1]['eligible']:,} phishing",
        flush=True,
    )
    for name, control in lexical["models"].items():
        artifact = args.artifacts / f"{name}.joblib"
        if sha256(artifact) != control["artifact_sha256"]:
            raise ValueError(f"Saved model differs from the previous run: {name}")
        model = joblib.load(artifact)
        threshold = control["threshold"]
        if model["threshold"] != threshold:
            raise ValueError(f"Saved threshold differs from the previous run: {name}")
        results["models"][name] = {
            "threshold": threshold, "artifact_sha256": control["artifact_sha256"],
            "metrics": evaluate(rows, lexical_scores(model["pipeline"], rows), threshold, masks),
        }
    write_json(args.report, results)
    print("Lexical scores saved; reproducing the historical URLBERT head", flush=True)

    import torch

    from .compare_urlbert import MODEL_FILES, FrozenEncoder, fit_head

    torch.set_num_threads(4)
    previous = json.loads(args.urlbert_report.read_text(encoding="utf-8"))
    checkpoint_hashes = {name: sha256(args.checkpoint / name) for name in MODEL_FILES}
    if checkpoint_hashes != previous["checkpoint_sha256"] or previous["sources"] != sources:
        raise ValueError("URLBERT checkpoint or development sources differ from the historical run")
    encoder = FrozenEncoder(args.checkpoint, batch_size=64)
    head = fit_head(encoder, parts["train"])
    validation = parts["validation"]
    validation_scores = head.predict_proba(encoder.embed([row[0] for row in validation]))[:, 1]
    calibration = {name: pair for name, pair in by_source(validation, validation_scores).items() if 0 in pair[1]}
    threshold = previous["urlbert"]["threshold"]
    reproduced = threshold_for(calibration, BUDGET)
    if not np.isclose(reproduced, threshold, rtol=0, atol=1e-7):
        raise ValueError(f"Historical URLBERT cutoff did not reproduce ({reproduced} vs {threshold})")
    original_validation = previous["urlbert"]["validation"]
    for name, (scores, labels) in by_source(validation, validation_scores).items():
        flags = scores >= threshold
        historical = original_validation[name]
        if "fp" in historical:
            expected = (historical["fp"], historical["tp"])
            actual = (int((flags & (labels == 0)).sum()), int((flags & (labels == 1)).sum()))
        else:
            expected, actual = (historical["warnings"],), (int(flags.sum()),)
        if expected != actual:
            raise ValueError(f"Historical URLBERT warning counts did not reproduce for {name}")
    print("Historical cutoff and validation warning counts reproduced; scoring URLBERT", flush=True)
    scores = head.predict_proba(encoder.embed([row[0] for row in rows]))[:, 1]
    results["models"]["urlbert"] = {
        "threshold": threshold, "reproduced_validation_threshold": reproduced,
        "checkpoint_sha256": checkpoint_hashes,
        "metrics": evaluate(rows, scores, threshold, masks),
    }
    write_json(args.report, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "legitphish", *CATALOGS, "holdout", "lexical_report",
                 "urlbert_report", "checkpoint", "artifacts", "report"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    with threadpool_limits(limits=4):
        run(parser.parse_args())
