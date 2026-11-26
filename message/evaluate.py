"""Held-out metrics and latency. No text is written to public reports or tracking."""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from message.data import read_csv, write_json
from message.model import MessageModel, sha256


def metrics(labels, scores, threshold):
    predictions = np.asarray(scores) >= threshold
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "denominators": {
            "precision": tp + fp,
            "recall": tp + fn,
            "false_positive_rate": fp + tn,
            "sample_count": tn + fp + fn + tp,
        },
    }


def choose_threshold(labels, scores):
    candidates = sorted({float(s) for s in scores if 0 < s < 1} | {0.5})
    return max(
        candidates,
        key=lambda t: (
            metrics(labels, scores, t)["f1"] or 0,
            metrics(labels, scores, t)["precision"] or 0,
            t,
        ),
    )


def benchmark(pipeline, texts):
    samples = texts[: min(500, len(texts))]
    pipeline.predict_proba(samples[:1])
    latencies = []
    for text in samples:
        start = time.perf_counter()
        pipeline.predict_proba([text])
        latencies.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "sample_count": len(samples),
        "processor": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "batch_size": 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen model on an external review set"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new report path to preserve evaluation history")
    rows = read_csv(args.data)
    model = MessageModel(args.model)
    report = metrics(
        [int(r["label"]) for r in rows],
        [model.score(r["text"]).score for r in rows],
        model.manifest["threshold"],
    )
    report.update(
        {
            "model_version": model.manifest["model_version"],
            "model_sha256": model.manifest["model_sha256"],
            "threshold": model.manifest["threshold"],
            "dataset_sha256": sha256(args.data),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        }
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
