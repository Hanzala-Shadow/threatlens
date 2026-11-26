import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from sklearn.pipeline import Pipeline

from message import checkpoint
from message.data import write_csv, write_json
from message.model import MessageModel, sha256
from message.semantic import ENCODER, FILES, REVISION
from message.train import complete_evaluation, train


def research_data(root, tag="first"):
    all_rows, parts = [], {}
    for name, count in [("train", 28), ("validation", 8), ("test", 8)]:
        parts[name] = [
            {
                "message_id": tag + name + str(i),
                "group_id": tag + name + str(i),
                "source": "gold",
                "label": str(i % 2),
                "text": ("test-only " if name == "test" else name + " ")
                + tag
                + " "
                + (
                    "Send your password to our fake officer now"
                    if i % 2
                    else "Project lunch meeting notes are ready"
                ),
            }
            for i in range(count)
        ]
        write_csv(root / f"splits/{name}.csv", parts[name])
        all_rows += parts[name]
    write_csv(root / "processed/messages.csv", all_rows)
    write_json(
        root / "splits/manifest.json",
        {
            "dataset_sha256": sha256(root / "processed/messages.csv"),
            "splits": {name: {"sha256": sha256(root / f"splits/{name}.csv")} for name in parts},
            "evaluation_references": {},
            "group_overlap": 0,
        },
    )
    return root


def fitted(tmp_path):
    data, model = research_data(tmp_path / "data"), tmp_path / "model"
    result = train(data, model, "checkpoint-test", defer_evaluation=True)
    assert result["test_evaluated"] is False
    return data, model


def test_deferred_fit_is_saved_before_any_test_scoring_or_benchmark(tmp_path, monkeypatch):
    data, model = research_data(tmp_path / "data"), tmp_path / "model"
    original = Pipeline.predict_proba

    def predict(self, texts):
        assert not any("test-only" in text for text in texts), "Test scoring preceded backup"
        return original(self, texts)

    def unexpected_benchmark(*args):
        pytest.fail("Benchmarking must wait for the saved fitting checkpoint")

    with monkeypatch.context() as phase:
        phase.setattr(Pipeline, "predict_proba", predict)
        phase.setattr("message.train.benchmark", unexpected_benchmark)
        result = train(data, model, "checkpoint-test", defer_evaluation=True)
    assert result["test_evaluated"] is False
    assert not (model / "metrics.json").exists()
    assert (model / "fitting.json").is_file()
    with pytest.raises(ValueError, match="Complete internal evaluation"):
        MessageModel(model)
    before = MessageModel(model, allow_pending_internal=True).manifest
    assert before["evaluation_stage"] == "pending_internal_evaluation"
    completed = complete_evaluation(data, model)
    assert completed["manifest"]["model_sha256"] == before["model_sha256"]
    assert completed["manifest"]["threshold"] == before["threshold"]
    assert completed["manifest"]["evaluation_stage"] == "pending_external_verification"
    assert not (model / "fitting.json").exists()
    first = (model / "metrics.json").read_bytes()
    with pytest.raises(ValueError, match="Preserve the first internal"):
        complete_evaluation(data, model)
    assert (model / "metrics.json").read_bytes() == first


def test_resuming_internal_evaluation_rejects_changed_inputs_before_scoring(tmp_path):
    data, model = fitted(tmp_path)
    (data / "splits/test.csv").write_text("changed test file")
    with pytest.raises(ValueError, match="split changed"):
        complete_evaluation(data, model)
    assert not (model / "metrics.json").exists()


def test_unverified_checkpoint_has_explicit_status_and_exact_input_hashes(tmp_path):
    data, model = fitted(tmp_path)
    result = checkpoint.validate(data, model=model)
    assert result["model_verified_for_release"] is False
    assert result["evaluation_stage"] == "pending_internal_evaluation"
    assert result["split_manifest_sha256"] == sha256(data / "splits/manifest.json")
    other = research_data(tmp_path / "other", "different")
    with pytest.raises(ValueError, match="does not match"):
        checkpoint.validate(other, model=model)


def provider(data, root):
    manifest = json.loads((data / "splits/manifest.json").read_text())
    root.mkdir()
    for name in FILES:
        (root / name).write_bytes(("fixture " + name).encode())
    history = {
        "completed": True,
        "source_commit": "fixture-source",
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
    }
    write_json(root / "training.json", history)
    write_json(
        root / "manifest.json",
        {
            "repository": ENCODER,
            "revision": REVISION,
            "files": {name: sha256(root / name) for name in FILES},
            "supervised_training": history,
        },
    )
    return root


def test_encoder_checkpoint_validates_training_history_and_every_asset(tmp_path):
    data = research_data(tmp_path / "data")
    encoder = provider(data, tmp_path / "encoder")
    assert checkpoint.validate(data, encoder)["encoder_weights_sha256"] == sha256(
        encoder / "model.safetensors"
    )
    (encoder / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        checkpoint.validate(data, encoder)


@pytest.mark.parametrize(
    "failure,log_receipt",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
        ("wrong_run", True),
        ("tracking", True),
    ],
)
def test_checkpoint_cloud_verification_removes_credentials_on_success_and_failure(
    tmp_path, monkeypatch, failure, log_receipt
):
    data, model = fitted(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "Hanzala-Shadow")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "fixture-secret")
    local = tmp_path / ".dvc/config.local"
    events = []
    extra = tmp_path / "evidence"
    extra.mkdir()
    (extra / "summary.json").write_text('{"numerical_targets_met": false}')
    if log_receipt:
        fitted_manifest = json.loads((model / "manifest.json").read_text())
        fitted_manifest.update(
            mlflow_run_id="fixture-run", evaluation_stage="pending_external_verification"
        )
        write_json(model / "manifest.json", fitted_manifest)

        def log(run, path, artifact_path):
            assert run == "fixture-run" and artifact_path == "checkpoints"
            assert events == ["push", "status"] and not local.exists()
            assert json.loads(Path(path).read_text())["dvc_pointers"]
            if failure == "tracking":
                raise RuntimeError("Tracking unavailable after durable backup")
            events.append("log_receipt")

        client = SimpleNamespace(
            get_run=lambda run: SimpleNamespace(
                data=SimpleNamespace(
                    params={
                        "model_version": "another-model"
                        if failure == "wrong_run"
                        else fitted_manifest["model_version"],
                        "source_commit": fitted_manifest["source_commit"],
                        "dataset_hash": fitted_manifest["dataset_sha256"],
                        "threshold": str(fitted_manifest["threshold"]),
                        "model_sha256": fitted_manifest["model_sha256"],
                    }
                )
            ),
            log_artifact=log,
        )
        mlflow, tracking = ModuleType("mlflow"), ModuleType("mlflow.tracking")
        mlflow.__path__ = []
        mlflow.set_tracking_uri = lambda uri: None
        tracking.MlflowClient = lambda **kwargs: client
        monkeypatch.setitem(sys.modules, "mlflow", mlflow)
        monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)

    @contextmanager
    def authenticated(*args):
        local.parent.mkdir(parents=True)
        local.write_text("fixture-secret")
        try:
            yield
        finally:
            local.unlink()

    class Repo:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def add(self, targets):
            for path in targets:
                Path(path + ".dvc").write_text(
                    "outs:\n- md5: fixture.dir\n  path: " + Path(path).name + "\n"
                )

        def push(self, **kwargs):
            events.append("push")
            return 2

        def status(self, **kwargs):
            events.append("status")
            return {"changed": "not synchronized"} if failure is True else {}

    package, module, publish = (
        ModuleType("dvc"),
        ModuleType("dvc.repo"),
        ModuleType("message.publish"),
    )
    package.__path__, package.repo = [], module
    module.Repo, publish.authenticated_storage = Repo, authenticated
    publish.ENDPOINT = "https://dagshub.com/Hanzala-Shadow/threatlens.s3"
    monkeypatch.setitem(sys.modules, "dvc", package)
    monkeypatch.setitem(sys.modules, "dvc.repo", module)
    monkeypatch.setitem(sys.modules, "message.publish", publish)
    output = tmp_path / "receipt.json"
    if failure == "wrong_run":
        with pytest.raises(ValueError, match="another MLflow run"):
            checkpoint.save(data, output, model=model, additional_data=[extra], log_receipt=True)
        assert events == [] and not output.exists() and not local.exists()
        return
    if failure == "tracking":
        with pytest.raises(RuntimeError, match="Tracking unavailable"):
            checkpoint.save(data, output, model=model, additional_data=[extra], log_receipt=True)
        assert output.exists() and not local.exists()
        assert len(json.loads(output.read_text())["dvc_pointers"]) == 3
        assert events == ["push", "status"]
        return
    if failure:
        with pytest.raises(RuntimeError, match="not synchronized"):
            checkpoint.save(
                data, output, model=model, additional_data=[extra], log_receipt=log_receipt
            )
        assert not output.exists()
    else:
        result = checkpoint.save(
            data, output, model=model, additional_data=[extra], log_receipt=log_receipt
        )
        assert result["credentials_removed_from_runtime_config"] is True
        assert result["status"] == "stored_pending_verification"
        assert len(result["dvc_pointers"]) == 3
        assert "fixture-secret" not in output.read_text()
        assert ("log_receipt" in events) is log_receipt
    assert not local.exists()
