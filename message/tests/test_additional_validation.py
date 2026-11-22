import json

import pytest

from message import additional_validation
from message.model import sha256


def test_named_fraud_categories_are_mapped_without_using_labels_as_text(monkeypatch):
    monkeypatch.setattr(additional_validation, "CATEGORIES", {"benign": 1, "kyc_scam": 1})
    rows, conflicts = additional_validation.source_rows(
        b"message_text,attack_type\nYour payment is complete,benign\n"
        b"Send your password to avoid account closure,kyc_scam\n"
    )
    assert conflicts == 0
    assert {r["text"]: r["label"] for r in rows} == {
        "Your payment is complete": "0",
        "Send your password to avoid account closure": "1",
    }
    with pytest.raises(ValueError, match="categories"):
        additional_validation.source_rows(b"message_text,attack_type\nAn advertisement,spam\n")


def test_regression_copy_cannot_authorize_changed_training_groups(tmp_path):
    source, model = tmp_path / "source", tmp_path / "model"
    source.mkdir()
    model.mkdir()
    (source / "messages.csv").write_text("message_id,text,label,source,group_id\n")
    (model / "pipeline.joblib").write_bytes(b"checksum fixture; never deserialized")
    fitted = {
        "dataset_sha256": "old-data",
        "split_manifest_sha256": "old-splits",
        "model_sha256": sha256(model / "pipeline.joblib"),
    }
    original = {
        "frozen_model": fitted,
        "references": {},
        "messages_sha256": sha256(source / "messages.csv"),
    }
    (source / "manifest.json").write_text(json.dumps(original))
    (model / "manifest.json").write_text(json.dumps(fitted))
    destination = tmp_path / "valid-regression"
    result = additional_validation.regression_copy(source, destination, model)
    assert (destination / "messages.csv").read_bytes() == (source / "messages.csv").read_bytes()
    assert result["original_manifest_sha256"] == sha256(source / "manifest.json")
    fitted["dataset_sha256"] = "new-data"
    (model / "manifest.json").write_text(json.dumps(fitted))
    with pytest.raises(ValueError, match="identical protected training"):
        additional_validation.regression_copy(source, tmp_path / "invalid-regression", model)
    assert not (tmp_path / "invalid-regression").exists()


def test_changed_training_requires_checksum_verified_external_protection(tmp_path):
    source, model, training = (tmp_path / name for name in ["source", "model", "training"])
    source.mkdir()
    model.mkdir()
    (training / "splits").mkdir(parents=True)
    (training / "processed").mkdir()
    messages = source / "messages.csv"
    messages.write_text("message_id,text,label,source,group_id\n")
    rows = training / "processed/messages.csv"
    rows.write_text("new training fixture")
    (model / "pipeline.joblib").write_bytes(b"checksum fixture; never deserialized")
    original = {
        "frozen_model": {"dataset_sha256": "old", "split_manifest_sha256": "old"},
        "messages_sha256": sha256(messages),
        "references": {},
    }
    (source / "manifest.json").write_text(json.dumps(original))
    split = training / "splits/manifest.json"
    split.write_text(
        json.dumps({"group_overlap": 0, "evaluation_references": {str(messages): sha256(messages)}})
    )
    fitted = {
        "dataset_sha256": sha256(rows),
        "split_manifest_sha256": sha256(split),
        "model_sha256": sha256(model / "pipeline.joblib"),
    }
    (model / "manifest.json").write_text(json.dumps(fitted))
    result = additional_validation.regression_copy(source, tmp_path / "valid", model, training)
    assert result["references"][str(split)] == sha256(split)
    messages.write_text("tampered cohort")
    with pytest.raises(ValueError, match="cohort changed|reference changed"):
        additional_validation.regression_copy(source, tmp_path / "invalid", model, training)
