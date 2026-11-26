import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pytest

from message import nli_features, nli_statements
from message.data import write_json
from message.model import MessageModel, sha256
from message.tests.test_nli_features import research_data
from message.train import reserved_cohort_evidence, train


def provider(tmp_path):
    folder = tmp_path / "base"
    folder.mkdir()
    for name in nli_features.FILES:
        (folder / name).write_text(name)
    write_json(folder / "config.json", {"id2label": nli_features.LABELS})
    write_json(
        folder / "manifest.json",
        {
            "repository": nli_features.ENCODER,
            "revision": nli_features.REVISION,
            "licence": "fixture",
            "files": {name: sha256(folder / name) for name in nli_features.FILES},
            "hypotheses": nli_features.HYPOTHESES,
            "feature_code_sha256": sha256(nli_features.__file__),
            "provider_code_sha256": sha256(nli_features.__file__),
            "inference_dtype": "float32",
            "pair_batch_size": 16,
        },
    )
    return folder


def test_provider_reuses_verified_weights_without_modifying_the_parent(tmp_path):
    base = provider(tmp_path)
    before = (base / "manifest.json").read_bytes()
    output = tmp_path / "atomic"
    result = nli_statements.provision(base, output)
    assert result["hypotheses"] == nli_statements.HYPOTHESES
    assert len(result["hypotheses"]) == 8
    assert result["files"] == json.loads(before)["files"]
    assert (base / "manifest.json").read_bytes() == before
    assert nli_statements.validate_provider(output) == result
    with pytest.raises(ValueError, match="Preserve the previous"):
        nli_statements.provision(base, output)


@pytest.mark.parametrize(
    "key,value",
    [
        ("kind", "other"),
        ("hypotheses", nli_features.HYPOTHESES),
        ("inference_dtype", "float16"),
        ("pair_batch_size", 16),
        ("provider_code_sha256", "changed"),
        ("base_feature_code_sha256", "changed"),
    ],
)
def test_changed_statement_protocol_or_code_is_rejected(tmp_path, key, value):
    output = tmp_path / "atomic"
    manifest = nli_statements.provision(provider(tmp_path), output)
    manifest[key] = value
    write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Unexpected statement NLI provider"):
        nli_statements.validate_provider(output)


def test_changed_provider_asset_is_rejected(tmp_path):
    output = tmp_path / "atomic"
    nli_statements.provision(provider(tmp_path), output)
    (output / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        nli_statements.validate_provider(output)


def test_tail_evidence_survives_without_creating_additional_rows():
    values = np.tile([0.1, 0.8, 0.1], (2, 8, 1))
    values[1, 0] = [0.9, 0.05, 0.05]
    result = nli_statements.aggregate(values).reshape(8, 5)
    np.testing.assert_allclose(result[0], [0.5, 0.425, 0.075, 0.9, 0.05])
    assert result.shape == (8, 5)
    values[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Invalid statement NLI probabilities"):
        nli_statements.aggregate(values)
    with pytest.raises(ValueError, match="dimensions"):
        nli_statements.aggregate(np.empty((0, 8, 3)))


def test_cache_restores_every_original_row_and_is_not_serialized(monkeypatch):
    features = nli_statements.StatementNliFeatures("verified", device="cpu")
    monkeypatch.setattr(type(features), "_load", lambda self: None)

    def tokenize(texts, **kwargs):
        return {"input_ids": [list(range(len(text.split()))) for text in texts]}

    calls = []

    def score(self, texts, lengths):
        calls.append((texts, lengths))
        return np.asarray([np.full(40, len(text.split())) for text in texts], dtype=np.float32)

    features._tokenizer = tokenize
    monkeypatch.setattr(type(features), "_score_projected", score)
    texts = ["Payment complete 123", "Send your password now", "Payment complete 456", "Hello"]
    result = features.embeddings(texts)
    assert calls == [(["hello", "payment complete", "send your password now"], [1, 2, 4])]
    assert result.shape == (4, 40)
    np.testing.assert_array_equal(result[:, 0], [2, 4, 2, 1])
    state = features.__getstate__()
    assert state["encoder_dir"] is None and state["_tokenizer"] is None
    assert not any(isinstance(value, list) for value in state.values())
    assert features.embeddings([]).shape == (0, 40)


def reserved_cohort(tmp_path, data):
    folder = tmp_path / "reserved"
    folder.mkdir()
    (folder / "messages.csv").write_text("reserved-only body must never enter fitting")
    write_json(folder / "source-records.json", {"reserved": [1]})
    reference = tmp_path / "prior-reference.csv"
    reference.write_text("unchanged prior reference")
    manifest = json.loads((data / "splits/manifest.json").read_text())
    write_json(
        folder / "manifest.json",
        {
            "frozen_model": {
                "dataset_sha256": manifest["dataset_sha256"],
                "split_manifest_sha256": sha256(data / "splits/manifest.json"),
            },
            "messages_sha256": sha256(folder / "messages.csv"),
            "lineage_sha256": sha256(folder / "source-records.json"),
            "preprocessing_sha256": sha256(Path("message/intent_features.py")),
            "quarantine_code_sha256": sha256(Path("message/intent_data.py")),
            "references": {
                str(data / "processed/messages.csv"): manifest["dataset_sha256"],
                str(reference): sha256(reference),
            },
        },
    )
    return folder, reference, manifest


@pytest.mark.parametrize("change", ["predictions", "fitting_snapshot", "cohort", "reference"])
def test_reserved_sources_reject_prior_scoring_and_changed_exclusion_evidence(tmp_path, change):
    data = research_data(tmp_path / "data")
    folder, reference, manifest = reserved_cohort(tmp_path, data)
    evidence = reserved_cohort_evidence(data, manifest, [folder])
    assert evidence[str(folder)]["manifest_sha256"] == sha256(folder / "manifest.json")
    if change == "predictions":
        (folder / "predictions").mkdir()
    elif change == "fitting_snapshot":
        manifest["dataset_sha256"] = "changed"
    elif change == "cohort":
        (folder / "messages.csv").write_text("changed")
    else:
        reference.write_text("changed")
    with pytest.raises(ValueError, match="Reserved cohort"):
        reserved_cohort_evidence(data, manifest, [folder])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_statement_fit_uses_only_training_development_and_binds_code_before_loading(
    tmp_path, monkeypatch, device
):
    data = research_data(tmp_path / "data")
    encoder = tmp_path / "statements"
    nli_statements.provision(provider(tmp_path), encoder)
    reserved, _, _ = reserved_cohort(tmp_path, data)
    output = tmp_path / "model"
    calls = []

    def embeddings(self, texts):
        assert self.batch_size == 32
        assert self.device == device
        assert not any("test-only" in text or "reserved-only" in text for text in texts)
        calls.append(len(texts))
        return np.repeat([[0.9 if "request secret" in text else 0.1] for text in texts], 40, axis=1)

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "embeddings", embeddings)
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
        "message-0.18.0",
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
        reserved_cohorts=[reserved],
        fitting_device=device,
    )
    assert result["test_evaluated"] is False and calls == [32, 16, 1]
    fitted = result["manifest"]
    assert fitted["nli_statement_preprocessing_sha256"] == sha256(nli_statements.__file__)
    assert "nli_deberta_preprocessing_sha256" not in fitted
    report = json.loads((output / "fitting.json").read_text())
    assert len(report["candidates"]) == 12
    assert report["fitting_device"] == fitted["fitting_device"] == device
    if device == "cpu":
        assert report["compute"] == (
            "Colab CPU frozen-encoder features, Logistic Regression and inference"
        )
        assert report["candidate_compute"] == "Colab CPU frozen features and classifiers"
        assert all(
            row["development_scoring"] == "CPU features and threshold selection"
            and row["gpu_cpu_max_score_difference"] is None
            for row in report["candidates"]
        )
    assert fitted["reserved_cohorts"] == report["reserved_cohorts"]
    assert str(reserved) in fitted["reserved_cohorts"]
    monkeypatch.setattr(
        "message.model.joblib.load", lambda path: pytest.fail("Deserialization preceded code guard")
    )
    fitted.pop("nli_statement_preprocessing_sha256")
    write_json(output / "manifest.json", fitted)
    with pytest.raises(ValueError, match="Missing statement NLI code binding"):
        MessageModel(output, allow_pending_internal=True)
    fitted["nli_statement_preprocessing_sha256"] = "changed"
    write_json(output / "manifest.json", fitted)
    with pytest.raises(ValueError, match="Incompatible statement NLI feature code"):
        MessageModel(output, allow_pending_internal=True)
