"""Back up model stages and keep recovery receipts in private storage."""

import argparse
import json
import os
from pathlib import Path

from message.data import write_json
from message.finetune import validated_data, verify_encoder_training
from message.model import MessageModel, sha256
from message.semantic import ENCODER, FILES, REVISION


def validate(data, encoder=None, model=None):
    data = Path(data)
    manifest, training, development = validated_data(data)
    result = {
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "training_rows": len(training),
        "development_rows": len(development),
        "model_verified_for_release": False,
    }
    encoder_manifest = None
    if encoder:
        encoder = Path(encoder)
        encoder_manifest = json.loads((encoder / "manifest.json").read_text())
        if (
            set(encoder_manifest["files"]) != set(FILES)
            or encoder_manifest["repository"] != ENCODER
            or encoder_manifest["revision"] != REVISION
        ):
            raise ValueError("Unexpected encoder checkpoint assets or base revision")
        info = encoder_manifest.get("supervised_training")
        if not info or json.loads((encoder / "training.json").read_text()) != info:
            raise ValueError("Encoder checkpoint training history changed")
        verify_encoder_training(info, data, manifest)
        for name, expected in encoder_manifest["files"].items():
            path = encoder / name
            if Path(name).name != name or path.is_symlink() or sha256(path) != expected:
                raise ValueError("Encoder checkpoint asset changed")
        result.update(
            {
                "encoder_manifest_sha256": sha256(encoder / "manifest.json"),
                "encoder_weights_sha256": encoder_manifest["files"]["model.safetensors"],
                "encoder_fitted_source_commit": info["source_commit"],
            }
        )
        smoke_path = encoder / "semantic-smoke.json"
        if smoke_path.exists():
            smoke = json.loads(smoke_path.read_text())
            if (
                smoke.get("status") != "passed"
                or smoke.get("encoder_manifest_sha256") != result["encoder_manifest_sha256"]
            ):
                raise ValueError("Encoder checkpoint parity evidence changed")
            result["semantic_smoke_sha256"] = sha256(smoke_path)
    if model:
        fitted = MessageModel(model, allow_pending_internal=True)
        for name in ["dataset_sha256", "split_manifest_sha256"]:
            if fitted.manifest[name] != result[name]:
                raise ValueError("Model checkpoint does not match the input snapshot")
        if encoder_manifest is not None and fitted.manifest.get("encoder"):
            if fitted.manifest["encoder"] != encoder_manifest:
                raise ValueError("Model checkpoint uses another encoder")
        result.update(
            {
                "model_version": fitted.manifest["model_version"],
                "model_sha256": fitted.manifest["model_sha256"],
                "model_fitted_source_commit": fitted.manifest["source_commit"],
                "evaluation_stage": fitted.manifest.get("evaluation_stage", "legacy_completed_fit"),
            }
        )
    return result


def save(
    data,
    output,
    encoder=None,
    model=None,
    reserved_data=None,
    additional_data=None,
    log_receipt=False,
):
    root, output = Path.cwd(), Path(output)
    if output.exists():
        raise ValueError("Preserve the previous checkpoint receipt")
    if (root / ".dvc/config.local").exists():
        raise ValueError("Start without an existing local credential configuration")
    username, password = (
        os.environ.get("MLFLOW_TRACKING_" + key) for key in ["USERNAME", "PASSWORD"]
    )
    if username != "Hanzala-Shadow" or not password:
        raise ValueError("Configure private project credentials at runtime")
    targets = list(
        dict.fromkeys(
            str(Path(path))
            for path in [data, encoder, model, *(reserved_data or []), *(additional_data or [])]
            if path is not None
        )
    )
    if any(output.resolve().is_relative_to(Path(path).resolve()) for path in targets):
        raise ValueError("Store the checkpoint receipt outside its tracked target directories")
    result = validate(data, encoder, model)
    client, run_id = None, None
    if log_receipt:
        if not model:
            raise ValueError("Receipt logging requires a completed tracked model")
        fitted = json.loads((Path(model) / "manifest.json").read_text())
        run_id = fitted.get("mlflow_run_id")
        if not run_id or fitted.get("evaluation_stage") == "pending_internal_evaluation":
            raise ValueError("Receipt logging requires a completed tracked model")
        import mlflow
        from mlflow.tracking import MlflowClient

        from message.publish import ENDPOINT

        uri = ENDPOINT.removesuffix(".s3") + ".mlflow"
        mlflow.set_tracking_uri(uri)
        client = MlflowClient(tracking_uri=uri)
        recorded = client.get_run(run_id).data.params
        if (
            any(
                recorded.get(key) != str(fitted[field])
                for key, field in [
                    ("model_version", "model_version"),
                    ("source_commit", "source_commit"),
                    ("dataset_hash", "dataset_sha256"),
                    ("threshold", "threshold"),
                ]
            )
            or recorded.get("model_sha256", fitted["model_sha256"]) != fitted["model_sha256"]
        ):
            raise ValueError("Checkpoint receipt belongs to another MLflow run")
    protected = json.loads((Path(data) / "splits/manifest.json").read_text())[
        "evaluation_references"
    ]
    for path in map(Path, reserved_data or []):
        cohort = json.loads((path / "manifest.json").read_text())
        if (
            protected.get(str(path / "messages.csv")) != cohort["messages_sha256"]
            or sha256(path / "messages.csv") != cohort["messages_sha256"]
            or sha256(path / "source.csv") != cohort["sha256"]
        ):
            raise ValueError("Reserved checkpoint cohort is not protected or has changed")
        if cohort.get("preprocessing_sha256") and cohort["preprocessing_sha256"] != sha256(
            Path(__file__).with_name("intent_features.py")
        ):
            raise ValueError("Reserved checkpoint cohort uses different preprocessing")
    from dvc.repo import Repo

    from message.publish import authenticated_storage

    with authenticated_storage(root, username, password):
        with Repo(root) as repo:
            repo.add(targets)
            uploaded = repo.push(targets=targets, remote="dagshub", jobs=2)
            if repo.status(targets=targets, cloud=True, remote="dagshub"):
                raise RuntimeError("Checkpoint storage is not synchronized")
    if (root / ".dvc/config.local").exists():
        raise RuntimeError("Temporary checkpoint credential configuration remains")
    result.update(
        {
            "status": "stored_pending_verification",
            "uploaded_objects": uploaded,
            "credentials_removed_from_runtime_config": True,
            "dvc_pointers": {path + ".dvc": Path(path + ".dvc").read_text() for path in targets},
            "use": (
                "Recover fitting stages after a runtime reset. This receipt does not approve "
                "model accuracy, internal evaluation, or release. Commit its pointers before "
                "switching runtimes; restore the same source and dependency locks."
            ),
        }
    )
    if additional_data:
        result["additional_data"] = [str(Path(path)) for path in additional_data]
    if log_receipt:
        result["mlflow_run_id"] = run_id
        result["mlflow_receipt_artifact"] = "checkpoints/" + output.name
    write_json(output, result)
    if log_receipt:
        # Store the recoverable pointer before making slower experiment-tracking calls.
        print(json.dumps(result), flush=True)
        client.log_artifact(run_id, str(output), artifact_path="checkpoints")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reserved-data", type=Path, nargs="*", default=[])
    parser.add_argument("--additional-data", type=Path, nargs="*", default=[])
    parser.add_argument("--log-receipt", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            save(
                args.data,
                args.output,
                args.encoder,
                args.model,
                args.reserved_data,
                args.additional_data,
                args.log_receipt,
            ),
            indent=2,
        )
    )
