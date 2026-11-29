import importlib.metadata
import json

import joblib
import numpy as np
import pytest
from scipy import sparse

from message import nli_cache, nli_histogram, nli_statements
from message.data import read_csv, write_csv, write_json
from message.model import MessageModel, sha256
from message.tests.test_nli_features import research_data
from message.tests.test_nli_statements import provider, reserved_cohort
from message.train import train


def test_histogram_preserves_source_weights_and_sparse_serialization(tmp_path):
    values = np.full((100, 40), 0.5, dtype=np.float32)
    labels = np.repeat([0, 1], 50)
    plain = nli_histogram.NliHistogramClassifier().fit(values, labels)
    weighted = nli_histogram.NliHistogramClassifier().fit(
        sparse.csr_matrix(values), labels, sample_weight=np.where(labels, 3.0, 1.0)
    )
    np.testing.assert_allclose(plain.predict_proba(values)[:, 1], 0.5)
    np.testing.assert_allclose(weighted.predict_proba(values)[:, 1], 0.75)
    assert weighted.estimator_.early_stopping is False
    assert weighted.estimator_.max_depth == 3
    path = tmp_path / "classifier.joblib"
    joblib.dump(weighted, path)
    np.testing.assert_array_equal(
        joblib.load(path).predict_proba(sparse.csr_matrix(values)), weighted.predict_proba(values)
    )


@pytest.mark.parametrize(
    "invalid", [np.zeros((2, 41)), np.full((2, 40), np.nan), np.full((2, 40), 4)]
)
def test_histogram_refuses_other_features_or_invalid_probabilities(invalid):
    with pytest.raises(ValueError, match="NLI"):
        nli_histogram.NliHistogramClassifier().fit(invalid, [0, 1])


@pytest.mark.parametrize(
    "change",
    [
        {"fitting_device": "cuda"},
        {"nli_cache_dir": None},
        {"defer_evaluation": False},
        {"reserved_cohorts": []},
        {"track": True},
    ],
)
def test_histogram_cannot_bypass_cache_reservation_or_pretest_backup(change):
    options = {
        "broader": True,
        "contact_independent": True,
        "defer_evaluation": True,
        "nli_encoder": "unused-provider",
        "nli_cache_dir": "unused-cache",
        "reserved_cohorts": ["unused-reservation"],
        "fitting_device": "cpu",
        "nli_histogram": True,
    }
    options.update(change)
    with pytest.raises(ValueError, match="Histogram fitting"):
        train("unused-data", "unused-output", "message-0.19.0", **options)


@pytest.mark.parametrize("change", ["version", "early_stopping"])
def test_histogram_rejects_changed_experiment_protocol(tmp_path, monkeypatch, change):
    protocol = json.loads(nli_histogram.POLICY_PATH.read_text())
    if change == "early_stopping":
        protocol["fixed_parameters"]["early_stopping"] = True
    path = tmp_path / "policy.json"
    write_json(path, protocol)
    monkeypatch.setattr(nli_histogram, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        nli_histogram.load_policy("wrong-version" if change == "version" else "message-0.19.0")


@pytest.mark.parametrize("feasible", [True, False])
def test_histogram_selection_uses_only_verified_training_development_cache(
    tmp_path, monkeypatch, feasible
):
    data = research_data(tmp_path / "data")
    original = read_csv(data / "splits/train.csv")
    training = [
        {
            **row,
            "message_id": row["message_id"] + str(repeat),
            "group_id": row["group_id"] + str(repeat),
        }
        for repeat in range(8)
        for row in original
    ]
    write_csv(data / "splits/train.csv", training)
    write_csv(
        data / "processed/messages.csv",
        training
        + read_csv(data / "splits/validation.csv")
        + read_csv(data / "splits/test.csv")
        + read_csv(data / "development-conversations.csv"),
    )
    manifest = json.loads((data / "splits/manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(data / "processed/messages.csv")
    manifest["splits"]["train"]["sha256"] = sha256(data / "splits/train.csv")
    write_json(data / "splits/manifest.json", manifest)
    encoder, cache, output = (tmp_path / name for name in ["encoder", "cache", "model"])
    nli_statements.provision(provider(tmp_path), encoder)
    reserved, _, _ = reserved_cohort(tmp_path, data)

    def features(texts):
        assert not any("test-only" in text or "reserved-only" in text for text in texts)
        result = []
        for text in texts:
            probability = 0.9 if feasible and "request secret" in text else 0.1
            other = (1 - probability) / 2
            result.append(np.tile([probability, other, other, probability, other], 8))
        return np.asarray(result, dtype=np.float32)

    monkeypatch.setattr(nli_cache, "runtime_versions", lambda: {"environment": "fixture"})
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "_load",
        lambda self: setattr(
            self, "_tokenizer", lambda texts, **kwargs: {"input_ids": [[0] * len(t) for t in texts]}
        ),
    )
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "_score_projected",
        lambda self, texts, lengths: features(texts),
    )
    nli_cache.prepare(data, encoder, cache, chunk_size=32)
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "embeddings",
        lambda *args: pytest.fail("Cached fitting recomputed NLI features"),
    )
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        "message.train.importlib.metadata.version",
        lambda name: "fixture-version"
        if name in {"torch", "transformers", "huggingface-hub", "safetensors"}
        else real_version(name),
    )
    monkeypatch.setattr(
        "message.train.subprocess.check_output",
        lambda args, **kwargs: "fixture-source\n" if args[1] == "rev-parse" else "",
    )
    result = train(
        data,
        output,
        "message-0.19.0",
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
        nli_cache_dir=cache,
        reserved_cohorts=[reserved],
        fitting_device="cpu",
        nli_histogram=True,
    )
    assert result["test_evaluated"] is False
    if not feasible:
        assert result["status"] == "failed_development_targets"
        assert not (output / "pipeline.joblib").exists()
        report = json.loads((output / "selection.json").read_text())
        assert len(report["candidates"]) == 12 and report["external_evaluated"] is False
        return
    report = json.loads((output / "fitting.json").read_text())
    assert len(report["candidates"]) == 12
    assert all("C" not in candidate for candidate in report["candidates"])
    assert report["selected_C"] is None and report["seed"] == 43
    assert report["selected_histogram_parameters"]["early_stopping"] is False
    assert report["experiment_protocol_sha256"] == sha256(nli_histogram.POLICY_PATH)
    assert result["manifest"]["histogram_classifier_sha256"] == sha256(nli_histogram.__file__)
    assert not (output / "metrics.json").exists()
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures, "embeddings", lambda self, texts: features(texts)
    )
    loaded = MessageModel(output, allow_pending_internal=True)
    negative, positive = loaded.scores(["ordinary meeting notes", "request secret password now"])
    assert negative < loaded.manifest["threshold"] <= positive
    with pytest.raises(ValueError, match="requires CPU scoring"):
        MessageModel(output, allow_pending_internal=True, device="cuda")
    fitted = result["manifest"]
    monkeypatch.setattr(
        "message.model.joblib.load",
        lambda *args: pytest.fail("Code guard ran after deserialization"),
    )
    fitted["histogram_classifier_sha256"] = "changed"
    write_json(output / "manifest.json", fitted)
    with pytest.raises(ValueError, match="Incompatible histogram classifier code"):
        MessageModel(output, allow_pending_internal=True)
    fitted.pop("histogram_classifier_sha256")
    write_json(output / "manifest.json", fitted)
    with pytest.raises(ValueError, match="Missing histogram classifier code binding"):
        MessageModel(output, allow_pending_internal=True)
