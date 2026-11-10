"""Publish a Colab run to private storage and verify a fresh model retrieval."""

import argparse
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from message.data import write_json
from message.model import MessageModel, sha256
from message.track import track

REMOTE = "s3://dvc"
ENDPOINT = "https://dagshub.com/Hanzala-Shadow/threatlens.s3"


@contextmanager
def authenticated_storage(root, username, password):
    from dvc.config import Config

    if username != "Hanzala-Shadow" or not password:
        raise ValueError("Use temporary private project credentials")
    if (root / ".dvc/config.local").exists():
        raise ValueError("Start without a local credential configuration")
    remote = Config(dvc_dir=str(root / ".dvc")).get("remote", {}).get("dagshub", {})
    if remote.get("url") != REMOTE or remote.get("endpointurl") != ENDPOINT:
        raise ValueError("Use the committed private project storage endpoint")
    credentials = {
        "AWS_ACCESS_KEY_ID": password,
        "AWS_SECRET_ACCESS_KEY": password,
        "AWS_SESSION_TOKEN": None,
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    previous = {key: os.environ.get(key) for key in credentials}
    try:
        for key, value in credentials.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def evidence_versions(report):
    cases = report.get("cases", {})
    if type(cases) is int and cases >= 0:
        return set()
    if not isinstance(cases, dict):
        raise ValueError("Evidence cases must be a service-case mapping or diagnostic count")
    return {
        ((case["response"].get("result") or {}).get("message_score") or {}).get("model_version")
        for case in cases.values()
    } - {None}


def publish(
    model,
    data=Path("data"),
    validation_report=None,
    publication_output=None,
    evidence=None,
    validation_data=Path("data/independent"),
    additional_data=None,
):
    import mlflow
    from dvc.repo import Repo

    mlflow.set_tracking_uri("https://dagshub.com/Hanzala-Shadow/threatlens.mlflow")
    root = Path.cwd()
    model = Path(model)
    data = Path(data)
    username = os.environ.get("MLFLOW_TRACKING_USERNAME")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if username != "Hanzala-Shadow" or not password:
        raise ValueError("Configure the private project credentials at runtime")
    manifest = json.loads((model / "manifest.json").read_text())
    if manifest.get("evaluation_stage") == "pending_internal_evaluation":
        raise ValueError("Complete internal evaluation before publishing the model run")
    run_id = manifest.get("mlflow_run_id") or track(model)
    data_targets = [str(data / name) for name in ["raw", "processed", "splits"]]
    if data != Path("data"):
        data_targets = [str(data)]
    targets = [*data_targets, str(model), "artifacts/ocr"]
    targets.extend(str(path) for path in (additional_data or []))
    validation_run_id = None
    validation_report = Path(validation_report or "artifacts/independent-validation.json")
    if validation_report.is_file():
        from mlflow.tracking import MlflowClient

        from message.validation import track_evaluation

        evaluation = json.loads(validation_report.read_text())
        if evaluation["model_sha256"] != manifest["model_sha256"]:
            raise ValueError("Validation report belongs to a different model")
        validation_run_id = track_evaluation(validation_report, run_id)
        client = MlflowClient(tracking_uri="https://dagshub.com/Hanzala-Shadow/threatlens.mlflow")
        for key, value in {
            "acceptance_status": evaluation["acceptance_status"],
            "benchmark_role": evaluation.get("benchmark_role", "external evaluation"),
            "validation_run_id": validation_run_id,
        }.items():
            client.set_tag(run_id, key, value)
        targets.append(str(validation_data))
        if Path(validation_data) != Path("data/independent"):
            targets.append("data/independent")
    if evidence:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri="https://dagshub.com/Hanzala-Shadow/threatlens.mlflow")
        for path in map(Path, evidence):
            if path.suffix != ".json":
                raise ValueError("Verification evidence must be sanitized JSON")
            report = json.loads(path.read_text())
            if report.get("model_sha256", manifest["model_sha256"]) != manifest["model_sha256"]:
                raise ValueError("Verification evidence belongs to a different model")
            provider_hash = report.get("provider_manifest_sha256")
            if provider_hash and provider_hash != sha256(model / "encoder/manifest.json"):
                raise ValueError("Provider evidence belongs to a different model encoder")
            versions = evidence_versions(report)
            if versions and versions != {manifest["model_version"]}:
                raise ValueError("Service proof belongs to a different model version")
            if "checks" in report and "numerical_targets_met" in report:
                report["report_sha256"] = {
                    name: sha256(path.parent / f"{name}.json") for name in report["report_sha256"]
                }
                write_json(path, report)
                client.set_tag(run_id, "acceptance_status", report["release_status"])
                client.set_tag(
                    run_id, "verification_targets_met", str(report["numerical_targets_met"])
                )
            client.log_artifact(run_id, str(path), artifact_path="verification")
            for channel in ["text", "screenshots"]:
                if isinstance(report.get(channel), dict):
                    for key in ["precision", "recall", "f1", "false_positive_rate"]:
                        value = report[channel].get(key)
                        if value is not None:
                            client.log_metric(
                                run_id, f"verification_{path.stem}_{channel}_{key}", value
                            )
            if "confusion_matrix" in report:
                for key in ["precision", "recall", "f1", "false_positive_rate"]:
                    if report.get(key) is not None:
                        client.log_metric(run_id, f"verification_{path.stem}_{key}", report[key])
            if "email" in path.stem:
                for key in ["precision", "recall", "f1", "false_positive_rate"]:
                    if report.get(key) is not None:
                        client.log_metric(run_id, "email_regression_" + key, report[key])
    targets = list(dict.fromkeys(targets))
    with authenticated_storage(root, username, password):
        with Repo(root) as repo:
            repo.add(targets)
            uploaded = repo.push(targets=targets, remote="dagshub", jobs=2)
            if repo.status(targets=targets, cloud=True, remote="dagshub"):
                raise RuntimeError("Remote storage is not synchronized")
        with tempfile.TemporaryDirectory(prefix="threatlens-retrieval-") as directory:
            destination = Path(directory)
            with Repo.init(destination, no_scm=True):
                pass
            pointer = Path(str(model) + ".dvc")
            shutil.copy2(pointer, destination / pointer.name)
            with authenticated_storage(destination, username, password):
                with Repo(destination) as fresh:
                    fresh.pull(targets=[str(destination / pointer.name)], remote="dagshub", jobs=2)
                retrieved = MessageModel(destination / model.name)
                check = retrieved.score("Team meeting at noon.")
    result = {
        "mlflow_run_id": run_id,
        "validation_mlflow_run_id": validation_run_id,
        "dvc_remote": REMOTE,
        "dvc_endpoint": ENDPOINT,
        "uploaded_objects": uploaded,
        "fresh_model_retrieval": "passed",
        "retrieved_model_version": check.model_version,
        "model_sha256": manifest["model_sha256"],
        "credentials_removed_from_runtime_config": True,
        "verification_evidence": [str(path) for path in (evidence or [])],
        "additional_data": [str(path) for path in (additional_data or [])],
        "hardware": {
            "cpu_model": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                "unavailable",
            )
            if Path("/proc/cpuinfo").is_file()
            else "unavailable",
            "logical_cpus": os.cpu_count(),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
    }
    write_json(publication_output or "artifacts/publication.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/message-0.1.0"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--validation-data", type=Path, default=Path("data/independent"))
    parser.add_argument("--publication-output", type=Path)
    parser.add_argument("--evidence", type=Path, nargs="*", default=[])
    parser.add_argument("--additional-data", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    print(
        json.dumps(
            publish(
                args.model,
                args.data,
                args.validation_report,
                args.publication_output,
                args.evidence,
                args.validation_data,
                args.additional_data,
            ),
            indent=2,
        )
    )
