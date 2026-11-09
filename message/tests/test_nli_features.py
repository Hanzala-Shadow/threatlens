import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pytest

from message.data import write_csv, write_json
from message.model import MessageModel, sha256
from message.nli_features import (
    ENCODER,
    FILES,
    HYPOTHESES,
    LABELS,
    REVISION,
    NliFeatures,
    aggregate,
    validate_provider,
    window_owners,
)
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
        },
    )
    return root


def test_probability_features_preserve_tail_evidence_without_extra_observations():
    head = np.tile([0.1, 0.2, 0.7], (len(HYPOTHESES), 1))
    tail = np.tile([0.8, 0.1, 0.1], (len(HYPOTHESES), 1))
    values = aggregate([head, tail]).reshape(len(HYPOTHESES), 5)
    np.testing.assert_allclose(values[0], [0.45, 0.15, 0.4, 0.8, 0.1])
    assert window_owners([2, 192, 193, 1000]) == [
        ("head", [0, 1, 2, 3]),
        ("tail", [2, 3]),
    ]
    with pytest.raises(ValueError, match="sum to one"):
        aggregate([head * 2])
    with pytest.raises(ValueError, match="dimensions"):
        aggregate(head)


def test_provider_rejects_changed_weights_feature_definition_and_label_order(tmp_path):
    root = provider(tmp_path / "provider")
    original = (root / "model.safetensors").read_bytes()
    validate_provider(root)
    (root / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        validate_provider(root)
    (root / "model.safetensors").write_bytes(original)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["hypotheses"] = list(reversed(HYPOTHESES))
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="feature definition"):
        validate_provider(root)
    manifest["hypotheses"] = HYPOTHESES
    write_json(
        root / "config.json", {"id2label": {0: "neutral", 1: "entailment", 2: "contradiction"}}
    )
    manifest["files"]["config.json"] = sha256(root / "config.json")
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="label order"):
        validate_provider(root)


def test_runtime_models_devices_and_local_paths_are_excluded_from_serialization():
    features = NliFeatures("/temporary/provider", device="cuda")
    features._encoder = features._tokenizer = features._tail_tokenizer = object()
    state = features.__getstate__()
    assert state["device"] == "cpu" and state["encoder_dir"] is None
    assert all(state[key] is None for key in ["_encoder", "_tokenizer", "_tail_tokenizer"])


def research_data(root):
    all_rows, parts = [], {}
    for name, count in [("train", 32), ("validation", 16), ("test", 16)]:
        parts[name] = []
        for i in range(count):
            positive = i % 2
            email = i % 4 < 2
            parts[name].append(
                {
                    "message_id": name + str(i),
                    "group_id": name + str(i),
                    "source": ("nazario_phishing" if positive else "enron_legitimate")
                    if email
                    else ("pakistan_fraud" if positive else "pakistan_normal"),
                    "label": str(positive),
                    "text": ("test-only " if name == "test" else name + " ")
                    + ("request secret password now" if positive else "ordinary meeting notes"),
                }
            )
        write_csv(root / f"splits/{name}.csv", parts[name])
        all_rows += parts[name]
    weak = [
        {
            "message_id": "weak",
            "group_id": "weak",
            "source": "nus_weak_negative",
            "label": "0",
            "text": "ordinary weak conversation",
        }
    ]
    write_csv(root / "processed/messages.csv", all_rows + weak)
    write_csv(root / "development-conversations.csv", weak)
    write_json(
        root / "splits/manifest.json",
        {
            "dataset_sha256": sha256(root / "processed/messages.csv"),
            "splits": {name: {"sha256": sha256(root / f"splits/{name}.csv")} for name in parts},
            "conversation_development": {
                "rows": 1,
                "sha256": sha256(root / "development-conversations.csv"),
            },
            "evaluation_references": {},
            "contact_independent_features": True,
            "financial_feature_candidates": True,
            "group_overlap": 0,
        },
    )
    return root


@pytest.mark.parametrize("feasible", [True, False])
def test_declared_candidates_share_features_and_never_score_test_before_backup(
    tmp_path, monkeypatch, feasible
):
    data, encoder, output = (
        research_data(tmp_path / "data"),
        provider(tmp_path / "provider"),
        tmp_path / "model",
    )
    calls = []

    def embeddings(self, texts):
        assert not any("test-only" in text for text in texts)
        calls.append(len(texts))
        return np.repeat([[0.9 if "request secret" in text else 0.1] for text in texts], 30, axis=1)

    monkeypatch.setattr(NliFeatures, "embeddings", embeddings)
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
    if not feasible:
        original = __import__("message.selection", fromlist=["select_threshold"]).select_threshold

        def reject(*args, **kwargs):
            threshold, report = original(*args, **kwargs)
            return threshold, {**report, "targets_met": False}

        monkeypatch.setattr("message.selection.select_threshold", reject)
        monkeypatch.setattr("message.nli_selection.select_threshold", reject)
    result = train(
        data,
        output,
        "message-0.16.0",
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
    )
    assert calls == [32, 16, 1]
    report = json.loads((output / ("fitting.json" if feasible else "selection.json")).read_text())
    assert len(report["candidates"]) == 12
    assert not (output / "metrics.json").exists()
    if feasible:
        assert result["test_evaluated"] is False
        assert result["manifest"]["nli_preprocessing_sha256"] == sha256(
            Path("message/nli_features.py")
        )
        with pytest.raises(ValueError, match="Complete internal evaluation"):
            MessageModel(output)
    else:
        assert report["external_evaluated"] is False
        assert not (output / "manifest.json").exists()
        assert not (output / "pipeline.joblib").exists()
