"""Evaluate the frozen URL model on the held-out split."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .data import sha256, write_json
from .model import load_model
from .urls import normalize_url


def read_split(directory, name, manifest):
    path = directory / f"{name}.csv"
    if sha256(path) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"Checksum mismatch for {name} split")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [row["url"] for row in rows], np.array([int(row["label"]) for row in rows])


def evaluate(model, urls, labels):
    scores = model.pipeline.predict_proba(urls)[:, 1]
    predicted = (scores >= model.threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=np.nan,
    )
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    rng = np.random.default_rng(42)
    sample = rng.choice(len(urls), size=min(500, len(urls)), replace=False)
    latency = []
    for index in sample:
        start = perf_counter_ns()
        model.score(normalize_url(urls[index]))
        latency.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "precision": None if np.isnan(precision) else float(precision),
        "recall": None if np.isnan(recall) else float(recall),
        "f1": None if np.isnan(f1) else float(f1),
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "latency_ms_p50": float(np.percentile(latency, 50)),
        "latency_ms_p95": float(np.percentile(latency, 95)),
        "latency_sample_count": len(latency),
        "hardware": {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    manifest_path = args.splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    if sha256(manifest_path) != model_manifest["split_manifest_sha256"]:
        raise ValueError("Model was trained against a different split manifest")
    write_json(args.metrics, evaluate(load_model(args.artifact), *read_split(args.splits, "test", manifest)))
