import json
from types import SimpleNamespace

import pytest

from message import bangladesh_validation as validation
from message.data import write_json
from message.model import sha256


def test_financial_cohort_uses_only_declared_labels_and_latin_script(monkeypatch):
    monkeypatch.setitem(validation.SOURCE, "class_counts", {"scam": 2, "ham": 2})
    raw = (
        "label,message\nscam,Send your bank PIN to this caller\n"
        "ham,Your payment has completed\nscam,আপনার কোড পাঠান\nham,আপনার বিল পরিশোধিত\n"
    ).encode()
    rows, counts = validation.source_rows(raw)
    assert len(rows) == 2 and {row["label"] for row in rows} == {"0", "1"}
    assert all(all(ord(ch) < 128 for ch in row["text"] if ch.isalpha()) for row in rows)
    assert counts["latin_rows"] == 2 and counts["publisher_rows"] == 4


def test_financial_cohort_unknown_labels_and_extra_columns_fail_closed():
    with pytest.raises(ValueError, match="publisher labels"):
        validation.source_rows(b"label,message\nspam,unapproved label\n")
    with pytest.raises(ValueError, match="schema"):
        validation.source_rows(b"label,message,sender\nham,example,name\n")


def test_financial_cohort_requires_pre_fit_protection_before_any_predictions(tmp_path, monkeypatch):
    cohort, training = tmp_path / "cohort", tmp_path / "training"
    cohort.mkdir()
    (training / "processed").mkdir(parents=True)
    (training / "processed/messages.csv").write_text("training snapshot")
    write_json(training / "splits/manifest.json", {"evaluation_references": {}})
    write_json(cohort / "manifest.json", {"messages_sha256": "unprotected"})
    fitted = SimpleNamespace(
        manifest={
            "split_manifest_sha256": sha256(training / "splits/manifest.json"),
            "dataset_sha256": sha256(training / "processed/messages.csv"),
        }
    )
    monkeypatch.setattr(validation, "MessageModel", lambda _: fitted)

    def unexpected_score(*args, **kwargs):
        pytest.fail("Protection must be checked before model scoring")

    monkeypatch.setattr(validation, "text_report", unexpected_score)
    with pytest.raises(ValueError, match="pre-fit protection"):
        validation.evaluate(
            cohort, tmp_path / "model", training, tmp_path / "report.json", tmp_path / "suite.json"
        )
    assert not (cohort / "predictions.json").exists()


def test_financial_regression_preserves_source_and_first_predictions(tmp_path, monkeypatch):
    source, destination, model, training = [
        tmp_path / name for name in ["source", "copy", "model", "training"]
    ]
    source.mkdir()
    model.mkdir()
    (training / "processed").mkdir(parents=True)
    (source / "source.csv").write_bytes(b"publisher fixture")
    (source / "messages.csv").write_bytes(b"retained fixture")
    (source / "predictions.json").write_text("original predictions")
    (model / "pipeline.joblib").write_bytes(b"fitted fixture")
    (training / "processed/messages.csv").write_bytes(b"training fixture")
    monkeypatch.setitem(validation.SOURCE, "sha256", sha256(source / "source.csv"))
    original = {"messages_sha256": sha256(source / "messages.csv"), "references": {}}
    write_json(source / "manifest.json", original)
    split = {"evaluation_references": {str(source / "messages.csv"): original["messages_sha256"]}}
    write_json(training / "splits/manifest.json", split)
    fitted = {
        "model_sha256": sha256(model / "pipeline.joblib"),
        "dataset_sha256": sha256(training / "processed/messages.csv"),
        "split_manifest_sha256": sha256(training / "splits/manifest.json"),
    }
    write_json(model / "manifest.json", fitted)
    result = validation.regression_copy(source, destination, model, training)
    assert result["protected_reference_path"] == str(source / "messages.csv")
    assert result["frozen_model_sha256"] == fitted["model_sha256"]
    assert (source / "predictions.json").read_text() == "original predictions"
    assert not (destination / "predictions.json").exists()
    assert (destination / "messages.csv").read_bytes() == (source / "messages.csv").read_bytes()
    with pytest.raises(ValueError, match="first predictions"):
        validation.regression_copy(source, destination, model, training)
    split["evaluation_references"] = {}
    write_json(training / "splits/manifest.json", split)
    fitted["split_manifest_sha256"] = sha256(training / "splits/manifest.json")
    write_json(model / "manifest.json", fitted)
    with pytest.raises(ValueError, match="pre-fit protection"):
        validation.regression_copy(source, tmp_path / "unprotected", model, training)
    assert json.loads((source / "manifest.json").read_text()) == original
