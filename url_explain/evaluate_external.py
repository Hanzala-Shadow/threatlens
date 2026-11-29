"""Measure a frozen ThreatLens model on independently labeled URL text."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import PSL_VERSION, domain_group, sha256, write_json
from .evaluate import evaluate
from .model import load_model
from .urls import normalize_url


def reference_population(partitions, model_manifest):
    manifest_path = partitions / "manifest.json"
    if sha256(manifest_path) != model_manifest["split_manifest_sha256"]:
        raise ValueError("Model manifest does not match the reference partitions")
    if model_manifest["suffix_list_version"] != PSL_VERSION:
        raise ValueError("Public Suffix List version does not match the model manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    urls, domains = set(), set()
    for name in ("train", "validation", "test"):
        path = partitions / f"{name}.csv"
        if sha256(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Checksum mismatch for reference split {name}")
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                urls.add(row["url"])
                domains.add(row["domain_group"])
    return urls, domains


def prepare_external(path, *, assume_https=False):
    labels_by_url = {}
    counts = {str(label): Counter() for label in (0, 1)}
    csv.field_size_limit(2_000_000)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        label_column = "phishing" if "phishing" in fields else "label"
        if not {"url", label_column} <= fields:
            raise ValueError("Expected url and a binary phishing or label column")
        for row in reader:
            label = row.get(label_column)
            if label not in counts:
                raise ValueError(f"Invalid binary label on CSV line {reader.line_num}")
            counts[label]["source_rows"] += 1
            raw_url = row["url"] or ""
            if assume_https and raw_url and "://" not in raw_url and not raw_url.startswith("/"):
                raw_url = "https://" + raw_url
                counts[label]["assumed_https_rows"] += 1
            try:
                url = normalize_url(raw_url)
            except ValueError:
                counts[label]["invalid_rows"] += 1
                continue
            url_counts = labels_by_url.setdefault(url, Counter())
            url_counts[label] += 1
    rows = []
    for url, url_counts in labels_by_url.items():
        if len(url_counts) == 2:
            for label, count in url_counts.items():
                counts[label]["conflicting_rows"] += count
            continue
        label, count = next(iter(url_counts.items()))
        counts[label]["duplicate_rows"] += count - 1
        rows.append((url, int(label), domain_group(url)))
    return rows, counts


def measure(model, rows):
    urls, labels, domains = zip(*rows)
    labels = np.array(labels)
    if set(labels) != {0, 1}:
        raise ValueError("An external evaluation cohort must contain both classes")
    result = evaluate(model, urls, labels)
    scores = model.pipeline.predict_proba(urls)[:, 1]
    flagged = scores >= model.threshold
    group_count = {0: Counter(), 1: Counter()}
    group_flags = {0: Counter(), 1: Counter()}
    for label, domain, flag in zip(labels, domains, flagged):
        group_count[label][domain] += 1
        group_flags[label][domain] += int(flag)
    domain_flag_rates = [
        float(np.mean([group_flags[label][domain] / size for domain, size in group_count[label].items()]))
        for label in (0, 1)
    ]
    result.update(
        url_count=len(rows),
        class_counts={str(label): int((labels == label).sum()) for label in (0, 1)},
        domain_count=len(set(domains)),
        roc_auc=float(roc_auc_score(labels, scores)),
        average_precision=float(average_precision_score(labels, scores)),
        domain_macro_false_positive_rate=domain_flag_rates[0],
        domain_macro_recall=domain_flag_rates[1],
    )
    return result


def run(dataset, partitions, model_manifest, model, source):
    reference_urls, reference_domains = reference_population(partitions, model_manifest)
    clean, counts = prepare_external(dataset)
    new_urls = [row for row in clean if row[0] not in reference_urls]
    new_domains = [row for row in new_urls if row[2] not in reference_domains]
    return {
        "source": source,
        "dataset_sha256": sha256(dataset),
        "model_version": model.version,
        "model_sha256": model_manifest["model_sha256"],
        "threshold": model.threshold,
        "artifact_scikit_learn_version": model_manifest["scikit_learn_version"],
        "runtime_scikit_learn_version": sklearn_version,
        "reference_split_manifest_sha256": model_manifest["split_manifest_sha256"],
        "suffix_list_version": PSL_VERSION,
        "row_exclusions_by_label": counts,
        "cohorts": {
            "all_valid_unique": measure(model, clean),
            "url_disjoint": measure(model, new_urls),
            "domain_disjoint": measure(model, new_domains),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--source", required=True, help="Dataset name and immutable source URL")
    args = parser.parse_args()
    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    model = load_model(args.artifact)
    write_json(args.metrics, run(args.dataset, args.partitions, manifest, model, args.source))
