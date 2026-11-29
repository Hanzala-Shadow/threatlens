"""Register the published 0.12 research artifact from authorized private compute.

The registry model includes only the fitted pipeline, its manifest, and the
code required to score text. This script never exports messages or row scores.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

TRACKING_URI = "https://dagshub.com/Hanzala-Shadow/threatlens.mlflow"
MODEL_NAME = "ThreatLensMessage012Research"
ORIGINAL_RUN = "15f1fc5bf75b41b6aa87d88d41e163f7"
ORIGINAL_SHA = "a8a55c16a73fc01d8c7daed7e9cb95d7adb2016db300366e4604a60b24ea2941"
DATASET_SHA = "545d4ec4a272b022268fb95474a5d78d92f7b8cc60de746e5f961942d331549d"
SPLIT_SHA = "8a00d8bba049ac92d3fb770da5973d5d5dd12ecf970e1ff7f2f2dfadce0d0b0b"
SOURCE_COMMIT = "b0b4e7a6c3d2e9760cf17668f7630bd3bf76b595"
LOCK_SHA = "a1373dda0bfc1258df9a28ee2cc11f72e2a98c83473d7ad2816a3273a6721aef"
THRESHOLD = 0.48621398132487315


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_reproduction(root, run_root):
    if not root.is_dir() or not run_root.is_dir():
        raise ValueError("The completed private rerun is unavailable")
    preflight = json.loads((run_root / "preflight.json").read_text())
    comparison = json.loads((run_root / "aggregate-comparison.json").read_text())
    expected = json.loads((root / "message/reports/repair-0.12.0-model.json").read_text())
    if (
        preflight.get("status") != "passed"
        or preflight.get("dataset_sha256") != DATASET_SHA
        or preflight.get("split_manifest_sha256") != SPLIT_SHA
        or comparison.get("status") != "metrics_reproduced"
        or comparison.get("dataset_sha256") != DATASET_SHA
        or comparison.get("split_manifest_sha256") != SPLIT_SHA
        or comparison.get("original_environment_reproduced") is not True
        or comparison.get("original_lock_sha256") != LOCK_SHA
        or expected.get("model_sha256") != ORIGINAL_SHA
        or expected.get("source_commit") != SOURCE_COMMIT
        or expected.get("threshold") != THRESHOLD
    ):
        raise ValueError("Frozen reproduction evidence changed or is incomplete")
    return comparison


class ThreatLensPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from message.model import MessageModel

        self.model = MessageModel(context.artifacts["model_dir"], device="cpu")

    def predict(self, context, model_input):
        if not isinstance(model_input, pd.DataFrame) or list(model_input.columns) != ["text"]:
            raise ValueError("Expected one text column")
        texts = model_input["text"].tolist()
        if any(type(value) is not str or not value.strip() for value in texts):
            raise ValueError("Expected nonempty text values")
        scores = self.model.scores(texts)
        threshold = float(self.model.manifest["threshold"])
        return pd.DataFrame(
            {
                "score": scores,
                "threshold": [threshold] * len(scores),
                "label": ["suspicious" if score >= threshold else "low_risk" for score in scores],
            }
        )


def prepare_package(root, model_dir, stage):
    from message.model import MessageModel

    manifest = json.loads((model_dir / "manifest.json").read_text())
    required = {model_dir / "pipeline.joblib", model_dir / "manifest.json"}
    if not required.issubset(set(model_dir.iterdir())):
        raise ValueError("Published model artifact is incomplete")
    if any(path.is_symlink() for path in (model_dir / "pipeline.joblib", model_dir / "manifest.json")):
        raise ValueError("Symlinked model artifact is not allowed")
    if sha256(model_dir / "pipeline.joblib") != ORIGINAL_SHA or any(
        manifest.get(key) != value
        for key, value in {
            "model_sha256": ORIGINAL_SHA,
            "model_version": "message-0.12.0",
            "source_commit": SOURCE_COMMIT,
            "dataset_sha256": DATASET_SHA,
            "split_manifest_sha256": SPLIT_SHA,
            "lock_sha256": LOCK_SHA,
            "threshold": THRESHOLD,
            "mlflow_run_id": ORIGINAL_RUN,
            "feature_set": "financial_word_char",
        }.items()
    ):
        raise ValueError("Published model or provenance differs from the frozen record")
    model = MessageModel(model_dir, device="cpu")
    sample = "Synthetic team meeting at noon."
    expected = model.score(sample)
    target = stage / "model"
    target.mkdir(parents=True)
    for name in ("pipeline.joblib", "manifest.json"):
        shutil.copy2(model_dir / name, target / name)
    code_root = stage / "code"
    code_files = {
        "message": ("__init__.py", "model.py", "features.py", "financial_features.py", "deliverable1_register.py"),
        "contracts": ("__init__.py", "models.py"),
    }
    for package, names in code_files.items():
        destination = code_root / package
        destination.mkdir(parents=True)
        for name in names:
            shutil.copy2(root / package / name, destination / name)
    return target, code_root, sample, expected


def register(root, run_root):
    root, run_root = Path(root).resolve(), Path(run_root).resolve()
    comparison = check_reproduction(root, run_root)
    training = json.loads((run_root / "model-rerun/metrics.json").read_text())
    if os.environ.get("MLFLOW_TRACKING_USERNAME") != "Hanzala-Shadow" or not os.environ.get(
        "MLFLOW_TRACKING_PASSWORD"
    ):
        raise ValueError("Private MLflow credentials are required")
    if not os.environ.get("AWS_ACCESS_KEY_ID") or not os.environ.get("AWS_SECRET_ACCESS_KEY"):
        raise ValueError("Private DVC credentials are required")
    if sha256(root / "message/requirements-semantic.lock") != LOCK_SHA:
        raise ValueError("Dependency lock changed")
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    try:
        client.get_registered_model(MODEL_NAME)
    except mlflow.exceptions.MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        raise ValueError("Registered model name already exists; inspect it before another version")

    pointer = root / "artifacts/message-0.12.0.dvc"
    if not pointer.is_file():
        raise ValueError("Published DVC model pointer is missing")
    dvc = run_root / "source/.venv/bin/dvc"
    if not dvc.is_file():
        raise ValueError("The private rerun environment is unavailable")
    pulled = subprocess.run(
        [str(dvc), "pull", str(pointer.relative_to(root))],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if pulled.returncode:
        raise RuntimeError("Published DVC model pull failed")

    model_dir = root / "artifacts/message-0.12.0"
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory(prefix="threatlens-registry-private-", dir=run_root) as temporary:
        stage = Path(temporary)
        target, code_root, sample, expected = prepare_package(root, model_dir, stage)
        mlflow.set_experiment("message-deliverable1-reproduction")
        with mlflow.start_run(run_name="message-0.12.0-published-artifact-registry") as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_version": "message-0.12.0",
                    "model_sha256": ORIGINAL_SHA,
                    "source_commit": SOURCE_COMMIT,
                    "dataset_sha256": DATASET_SHA,
                    "split_manifest_sha256": SPLIT_SHA,
                    "lock_sha256": LOCK_SHA,
                    "threshold": THRESHOLD,
                    "feature_set": "financial_word_char",
                    "C": 4,
                    "class_weight": "None",
                    "original_run_id": ORIGINAL_RUN,
                }
            )
            for name in ("precision", "recall", "f1", "false_positive_rate"):
                mlflow.log_metric("test_" + name, comparison["test"][name])
                baseline = training.get("majority_baseline", {}).get(name)
                if isinstance(baseline, (int, float)):
                    mlflow.log_metric("majority_baseline_" + name, baseline)
            mlflow.set_tags(
                {
                    "submission_role": "deliverable_1_research",
                    "acceptance_status": "failed_numerical_targets",
                    "original_model_binary_reproduced": str(comparison["original_model_binary_reproduced"]).lower(),
                    "model_source": "published_private_dvc_artifact",
                }
            )
            mlflow.log_artifact(str(run_root / "aggregate-comparison.json"), artifact_path="reproduction")
            mlflow.log_artifact(str(run_root / "preflight.json"), artifact_path="reproduction")
            info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=ThreatLensPyfunc(),
                artifacts={"model_dir": str(target)},
                code_paths=[str(code_root / "message"), str(code_root / "contracts")],
                pip_requirements=str(root / "message/requirements-semantic.lock"),
            )
            probe_path = stage / "round-trip.json"
            probe_code = (
                "import json, sys, mlflow, pandas as pd; "
                "from pathlib import Path; "
                "mlflow.set_tracking_uri(sys.argv[1]); "
                "result = mlflow.pyfunc.load_model(sys.argv[2]).predict("
                "pd.DataFrame({'text': [sys.argv[3]]})); "
                "row = result.iloc[0]; "
                "Path(sys.argv[4]).write_text(json.dumps({"
                "'score': float(row['score']), 'threshold': float(row['threshold']), "
                "'label': str(row['label'])}))"
            )
            probe_env = os.environ.copy()
            probe_env.pop("PYTHONPATH", None)
            probe = subprocess.run(
                [sys.executable, "-c", probe_code, TRACKING_URI, info.model_uri, sample, str(probe_path)],
                cwd=stage,
                env=probe_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if probe.returncode or not probe_path.is_file():
                raise ValueError("Isolated MLflow model load failed")
            observed = json.loads(probe_path.read_text())
            if (
                abs(float(observed["score"]) - expected.score) > 1e-12
                or float(observed["threshold"]) != expected.threshold
                or observed["label"] != expected.label
            ):
                raise ValueError("MLflow model round-trip prediction changed")

        version = mlflow.register_model(info.model_uri, MODEL_NAME, await_registration_for=300)
        client.set_model_version_tag(MODEL_NAME, version.version, "model_sha256", ORIGINAL_SHA)
        client.set_model_version_tag(
            MODEL_NAME, version.version, "acceptance_status", "failed_numerical_targets"
        )
        client.set_model_version_tag(MODEL_NAME, version.version, "submission_role", "deliverable_1_research")
        receipt = {
            "status": "registered_research_model",
            "model_name": MODEL_NAME,
            "model_version": str(version.version),
            "mlflow_run_id": run_id,
            "original_run_id": ORIGINAL_RUN,
            "model_sha256": ORIGINAL_SHA,
            "dataset_sha256": DATASET_SHA,
            "split_manifest_sha256": SPLIT_SHA,
            "threshold": THRESHOLD,
            "model_uri": info.model_uri,
            "acceptance_status": "failed_numerical_targets",
            "mlflow_round_trip": "passed",
        }
        (run_root / "registry-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.root, args.run_root), sort_keys=True))


if __name__ == "__main__":
    main()
