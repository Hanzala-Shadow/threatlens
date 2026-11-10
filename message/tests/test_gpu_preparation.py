import json
from pathlib import Path

import numpy as np
import pytest

from message import gpu_preparation as prep


def test_committed_policy_and_frozen_bindings():
    policy = prep.load_policy()
    rows = prep.authored_inputs(policy)
    assert len(rows) == 16 and len(rows[12]) > 5000
    assert rows[13:] == [rows[0], rows[3], rows[12]]
    assert policy["execution_budget"]["classifier_fits"] == 0


def test_changed_policy_rejected_before_provider_access(tmp_path):
    path = tmp_path / "message/gpu_preparation_policy.json"
    path.parent.mkdir()
    path.write_text("{}")
    with pytest.raises(ValueError, match="policy changed"):
        prep.load_policy(tmp_path)


@pytest.fixture
def simulated_provider(monkeypatch):
    calls = []
    monkeypatch.setattr(prep, "runtime_environment", lambda *a: {"fixture": True})
    monkeypatch.setattr(prep, "checked_provider", lambda *a: {})

    class Provider:
        def __init__(self, device):
            self.device = device

        def _load(self):
            self._tokenizer = lambda *a, **kw: {"input_ids": [list(range(400))]}

        def embeddings(self, rows):
            calls.append(list(rows))
            return np.asarray(
                [
                    np.tile([p, 0.5, 0.5 - p, p, 0.5 - p], 8)
                    for p in [(sum(row.encode()) % 200) / 1000 for row in rows]
                ],
                dtype=np.float32,
            )

    monkeypatch.setattr(prep, "feature_provider", lambda encoder, device: Provider(device))
    return calls


def test_four_authored_calls_and_report_preservation(tmp_path, simulated_provider):
    output = tmp_path / "output"
    result = prep.run(tmp_path / "unused", output)
    assert result["status"] == "passed" and result["provider_feature_calls"] == 4
    assert len(simulated_provider) == 4
    assert simulated_provider[1] == simulated_provider[0][::-1]
    assert simulated_provider[2] == simulated_provider[0]
    assert result["accuracy_evaluations"] == result["dataset_rows_read"] == 0
    original = (output / "gpu-preparation.json").read_bytes()
    with pytest.raises(FileExistsError):
        prep.run(tmp_path / "unused", output)
    assert (output / "gpu-preparation.json").read_bytes() == original
    assert [p.name for p in output.iterdir()] == ["gpu-preparation.json"]


def test_dependency_failure_stops_before_feature_calls(tmp_path, monkeypatch):
    def fail(*args):
        raise ValueError("Pinned dependency mismatch")

    monkeypatch.setattr(prep, "runtime_environment", fail)
    monkeypatch.setattr(prep, "feature_provider", lambda *a: pytest.fail("Must not load provider"))
    result = prep.run(tmp_path / "unused", tmp_path / "failed")
    assert result["status"] == "failed" and result["provider_feature_calls"] == 0
    assert result["error"]["message"] == "Pinned dependency mismatch"


def test_unavailable_gpu_preserves_report_without_calls(tmp_path, monkeypatch):
    def unavailable(*args):
        raise prep.GpuUnavailableError("GPU unavailable")

    monkeypatch.setattr(prep, "runtime_environment", unavailable)
    result = prep.run(tmp_path / "unused", tmp_path / "unavailable")
    assert result["status"] == "unavailable" and result["provider_feature_calls"] == 0
    assert json.loads((tmp_path / "unavailable/gpu-preparation.json").read_text()) == result


def test_real_execution_refuses_local_model_environment():
    with pytest.raises(ValueError, match="separate cloud"):
        prep.runtime_environment(Path("/tmp/local"), prep.load_policy())


@pytest.mark.parametrize("problem", ["dtype", "shape", "nan", "range", "sum"])
def test_invalid_numeric_features_fail(problem):
    policy = prep.load_policy()
    values = np.tile([0.2, 0.5, 0.3, 0.2, 0.3], (16, 8)).astype(np.float32)
    if problem == "dtype":
        values = values.astype(np.float64)
    elif problem == "shape":
        values = values[:-1]
    elif problem == "nan":
        values[0, 0] = np.nan
    elif problem == "range":
        values[0, 4] = 1.1
    else:
        values[0, 0] += 0.1
    with pytest.raises(ValueError, match="Invalid authored"):
        prep.valid_features(values, policy)


def test_parity_drift_is_reported_without_retuning(tmp_path, simulated_provider, monkeypatch):
    original = prep.feature_provider

    def drifting_provider(encoder, device):
        provider = original(encoder, device)
        embeddings = provider.embeddings

        def score(rows):
            values = embeddings(rows)
            if device == "cuda":
                values[:, 3::5] += 0.02
            return values

        provider.embeddings = score
        return provider

    monkeypatch.setattr(prep, "feature_provider", drifting_provider)
    result = prep.run(tmp_path / "unused", tmp_path / "drift")
    assert result["status"] == "failed" and len(simulated_provider) == 4
    assert result["comparisons"]["cpu_order"]["passed"]
    assert not result["comparisons"]["cpu_cuda"]["passed"]
    assert prep.load_policy()["absolute_tolerance"] == 0.0001


def test_fixed_tolerance_rejects_material_feature_drift():
    policy = prep.load_policy()
    original = np.asarray([0.1, 0.9], np.float32)
    assert prep.compare(original, original + 1e-6, policy)["passed"]
    assert not prep.compare(original, original + 1e-3, policy)["passed"]
