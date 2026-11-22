"""Record a completed credential-free Colab run in the private MLflow project."""

import argparse
import json
import os
from pathlib import Path

from message.data import write_json
from message.model import sha256


def track(directory):
    import mlflow

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    report = json.loads((directory / "metrics.json").read_text())
    if sha256(directory / "pipeline.joblib") != manifest["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    if manifest.get("mlflow_run_id"):
        raise ValueError("This artifact already has an MLflow run")
    uri = "https://dagshub.com/Hanzala-Shadow/threatlens.mlflow"
    if os.environ.get("MLFLOW_TRACKING_URI", uri) != uri:
        raise ValueError("Use the private ThreatLens MLflow endpoint")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(
        "message-broader-training"
        if manifest.get("training_scope") == "broader"
        else "message-baseline"
    )
    with mlflow.start_run(run_name=manifest["model_version"]) as run:
        manifest["mlflow_run_id"] = run.info.run_id
        write_json(directory / "manifest.json", manifest)
        mlflow.log_params(
            {
                "model_version": manifest["model_version"],
                "model_sha256": manifest["model_sha256"],
                "source_commit": manifest["source_commit"],
                "dataset_hash": manifest["dataset_sha256"],
                "threshold": manifest["threshold"],
                "seed": report.get("seed", 42),
                "class_weight": str(report["selected_class_weight"]),
                "feature_set": report.get("selected_feature_set", "baseline_word"),
                **(
                    {"C": report.get("selected_C", 1.0)}
                    if not report.get("selected_histogram_parameters")
                    else {}
                ),
                "weak_negative_training": report.get("weak_negative_training", False),
                "training_weight_policy": json.dumps(report.get("training_weight_policy", {})),
                "compute": report.get("compute", "Google Colab CPU"),
            }
        )
        if report.get("selected_histogram_parameters"):
            mlflow.log_params(
                {
                    "classifier_family": "histogram_gradient_boosting",
                    "histogram_parameters": json.dumps(report["selected_histogram_parameters"]),
                    "experiment_protocol_sha256": report["experiment_protocol_sha256"],
                }
            )
        if report.get("selected_blend_parameters"):
            mlflow.log_params(
                {
                    "classifier_family": "lexical_nli_convex_blend",
                    "blend_parameters": json.dumps(report["selected_blend_parameters"]),
                    "experiment_protocol_sha256": report["experiment_protocol_sha256"],
                }
            )
        mlflow.log_metrics({k: v for k, v in report["test"].items() if isinstance(v, (int, float))})
        mlflow.log_metrics(
            {
                "latency_median_ms": report["latency"]["median_ms"],
                "latency_p95_ms": report["latency"]["p95_ms"],
            }
        )
        adaptation = (report.get("candidate_encoder") or {}).get("supervised_training")
        if adaptation:
            mlflow.log_params(
                {
                    "candidate_encoder_epochs": adaptation["epochs"],
                    "candidate_encoder_selected_epoch": adaptation["selected_epoch"],
                    "candidate_encoder_source": adaptation["source_commit"],
                    "candidate_encoder_learning_rate": adaptation["encoder_learning_rate"],
                }
            )
            for epoch in adaptation["history"]:
                for name in ["training_loss", "development_loss"]:
                    mlflow.log_metric("candidate_encoder_" + name, epoch[name], step=epoch["epoch"])
        if manifest.get("encoder"):
            mlflow.log_params(
                {
                    "encoder": manifest["encoder"]["repository"],
                    "encoder_revision": manifest["encoder"]["revision"],
                    "encoder_weights_sha256": manifest["encoder"]["files"]["model.safetensors"],
                    "semantic_scale": 3.0,
                    "encoder_storage": "Private DVC model directory",
                }
            )
            for path in directory.iterdir():
                if path.is_file():
                    mlflow.log_artifact(str(path), artifact_path="model")
            mlflow.log_artifact(
                str(directory / "encoder/manifest.json"), artifact_path="model/encoder"
            )
        else:
            mlflow.log_artifacts(str(directory), artifact_path="model")
    return manifest["mlflow_run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(track(args.model))
