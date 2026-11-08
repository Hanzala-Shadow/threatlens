"""Train on training groups, choose on validation, and evaluate test once."""

import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from message.data import read_csv, write_json
from message.evaluate import benchmark, choose_threshold, metrics
from message.model import sha256


def train(data, output, version, track=False):
    data, output = Path(data), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve earlier run evidence")
    manifest = json.loads((data / "splits/manifest.json").read_text())
    parts = {
        name: read_csv(data / f"splits/{name}.csv") for name in ["train", "validation", "test"]
    }
    for name, rows in parts.items():
        if sha256(data / f"splits/{name}.csv") != manifest["splits"][name]["sha256"]:
            raise ValueError("Split checksum mismatch")
        if {int(r["label"]) for r in rows} != {0, 1}:
            raise ValueError("Both classes required in every split")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for key in ["message_id", "group_id"]:
            if {r[key] for r in parts[a]} & {r[key] for r in parts[b]}:
                raise ValueError("Split leakage")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit code changes before training")
    training, validation, test = (parts[n] for n in ["train", "validation", "test"])
    selected, candidates = None, []
    for weight in [None, "balanced"]:
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="word", ngram_range=(1, 2), max_features=100_000, sublinear_tf=True
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(C=1.0, max_iter=1000, class_weight=weight, random_state=42),
                ),
            ]
        )
        pipeline.fit([r["text"] for r in training], [int(r["label"]) for r in training])
        scores = pipeline.predict_proba([r["text"] for r in validation])[:, 1]
        labels = [int(r["label"]) for r in validation]
        threshold = choose_threshold(labels, scores)
        result = metrics(labels, scores, threshold)
        candidates.append({"class_weight": weight, "threshold": threshold, "validation": result})
        rank = (result["f1"] or 0, result["precision"] or 0)
        if selected is None or rank > selected[0]:
            selected = (rank, pipeline, threshold, weight)
    _, pipeline, threshold, weight = selected
    test_scores = pipeline.predict_proba([r["text"] for r in test])[:, 1]
    test_labels = [int(r["label"]) for r in test]
    test_metrics = metrics(test_labels, test_scores, threshold)
    majority = max(
        set(int(r["label"]) for r in training),
        key=lambda label: sum(int(r["label"]) == label for r in training),
    )
    report = {
        "model_version": version,
        "source_commit": source_commit,
        "threshold_rule": "Maximize validation F1; ties: precision, then higher threshold.",
        "candidates": candidates,
        "selected_class_weight": weight,
        "test": test_metrics,
        "majority_baseline": metrics(test_labels, [majority] * len(test), 0.5),
        "latency": benchmark(pipeline, [r["text"] for r in test]),
        "data": manifest,
        "release_status": "pending_independent_review",
        "review_requirements": [
            "Two human-reviewed failure examples.",
            "Modern held-out messages and OCR-text validation.",
            "Team agreement on acceptable false positives and missed phishing.",
        ],
        "score_note": "Uncalibrated phishing class score; does not establish safety.",
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output / "pipeline.joblib", compress=3)
    lock = Path("message/requirements-training.lock")
    artifact = {
        "model_version": version,
        "model_sha256": sha256(output / "pipeline.joblib"),
        "threshold": threshold,
        "positive_class": 1,
        "sklearn_version": sklearn.__version__,
        "source_commit": source_commit,
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "lock_sha256": sha256(lock),
        "mlflow_run_id": None,
    }
    write_json(
        output / "signature.json",
        {
            "input": {"type": "list[string]", "example": ["Team meeting at noon."]},
            "output": {"type": "float", "range": [0, 1], "positive_class": 1},
        },
    )
    write_json(
        output / "environment.json",
        dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
    )
    failures = [
        {
            "message_id": row["message_id"],
            "label": int(row["label"]),
            "score": float(score),
            "reviewed": False,
        }
        for row, score in zip(test, test_scores, strict=True)
        if (score >= threshold) != bool(int(row["label"]))
    ]
    write_json(output / "failure_review.json", failures)
    write_json(output / "metrics.json", report)
    write_json(output / "manifest.json", artifact)
    if track:
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        if uri != "https://dagshub.com/Hanzala-Shadow/threatlens.mlflow":
            raise ValueError("Configure the private ThreatLens MLflow endpoint")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("message-baseline")
        with mlflow.start_run(run_name=version) as run:
            artifact["mlflow_run_id"] = run.info.run_id
            write_json(output / "manifest.json", artifact)
            mlflow.log_params(
                {
                    "model_version": version,
                    "source_commit": source_commit,
                    "seed": 42,
                    "threshold": threshold,
                    "C": 1.0,
                    "class_weight": str(weight),
                    "dataset_hash": manifest["dataset_sha256"],
                }
            )
            mlflow.log_metrics(
                {k: v for k, v in test_metrics.items() if isinstance(v, (int, float))}
            )
            mlflow.log_artifacts(str(output), artifact_path="model")
    return {"manifest": artifact, "test": test_metrics, "release_status": report["release_status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="message-0.1.0")
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output, args.version, args.track), indent=2))
