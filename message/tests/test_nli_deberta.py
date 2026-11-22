import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pytest

from message.data import write_json
from message.model import MessageModel, sha256
from message.nli_deberta import (
    ENCODER,
    FILES,
    HYPOTHESES,
    LABELS,
    REVISION,
    DebertaNliFeatures,
    validate_provider,
)
from message.nli_features import NliFeatures
from message.tests.test_nli_features import research_data
from message.train import train


def provider(root):
    root.mkdir()
    for name in FILES:
        (root / name).write_text("fixture " + name)
    write_json(root / "config.json", {"id2label": LABELS})
    write_json(
        root / "manifest.json",
        {
            "repository": ENCODER,
            "revision": REVISION,
            "files": {name: sha256(root / name) for name in FILES},
            "hypotheses": HYPOTHESES,
            "feature_code_sha256": sha256(Path("message/nli_features.py")),
            "provider_code_sha256": sha256(Path("message/nli_deberta.py")),
            "inference_dtype": "float32",
            "pair_batch_size": 16,
        },
    )
    return root


def test_larger_provider_checks_assets_both_code_versions_and_float32_protocol(tmp_path):
    root = provider(tmp_path / "provider")
    manifest = validate_provider(root)
    for key, replacement in [
        ("revision", "changed"),
        ("feature_code_sha256", "changed"),
        ("provider_code_sha256", "changed"),
        ("inference_dtype", "float16"),
        ("pair_batch_size", 32),
    ]:
        write_json(root / "manifest.json", {**manifest, key: replacement})
        with pytest.raises(ValueError, match="feature protocol"):
            validate_provider(root)
    write_json(root / "manifest.json", manifest)
    (root / "spm.model").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        validate_provider(root)


def test_neural_cache_restores_original_rows_duplicates_and_order(monkeypatch):
    features = DebertaNliFeatures("fixture")
    monkeypatch.setattr(DebertaNliFeatures, "_load", lambda self: None)
    features._tokenizer = lambda values, **kwargs: {
        "input_ids": [list(range(len(value.split()))) for value in values]
    }
    calls = []

    def extract(self, texts):
        calls.append(list(texts))
        return np.repeat([[0.1], [0.9]], 30, axis=1)

    monkeypatch.setattr(NliFeatures, "embeddings", extract)
    values = features.embeddings(
        ["Several ordinary project meeting notes", "Hello 12", "Hello 24", "Hello 12"]
    )
    assert calls == [["Hello 12", "Several ordinary project meeting notes"]]
    np.testing.assert_allclose(values[:, 0], [0.9, 0.1, 0.1, 0.1])
    assert values.shape == (4, 30)
    assert features.embeddings([]).shape == (0, 30)


def test_deberta_fitting_preserves_shared_protocol_and_guards_code_before_deserialization(
    tmp_path, monkeypatch
):
    data, encoder, output = (
        research_data(tmp_path / "data"),
        provider(tmp_path / "provider"),
        tmp_path / "model",
    )
    calls = []

    def embeddings(self, texts):
        assert self.batch_size == 16
        assert not any("test-only" in text for text in texts)
        calls.append(len(texts))
        return np.repeat([[0.9 if "request secret" in text else 0.1] for text in texts], 30, axis=1)

    monkeypatch.setattr(DebertaNliFeatures, "embeddings", embeddings)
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
        "message-0.17.0",
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
    )
    assert result["test_evaluated"] is False and calls == [32, 16, 1]
    manifest = result["manifest"]
    assert manifest["nli_preprocessing_sha256"] == sha256(Path("message/nli_features.py"))
    assert manifest["nli_deberta_preprocessing_sha256"] == sha256(Path("message/nli_deberta.py"))
    assert len(json.loads((output / "fitting.json").read_text())["candidates"]) == 12
    manifest.pop("nli_deberta_preprocessing_sha256")
    write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Missing.*binding"):
        MessageModel(output, allow_pending_internal=True)
    manifest["nli_deberta_preprocessing_sha256"] = "changed"
    write_json(output / "manifest.json", manifest)
    monkeypatch.setattr(
        "message.model.joblib.load", lambda path: pytest.fail("Deserialization preceded code guard")
    )
    with pytest.raises(ValueError, match="provider code"):
        MessageModel(output, allow_pending_internal=True)
