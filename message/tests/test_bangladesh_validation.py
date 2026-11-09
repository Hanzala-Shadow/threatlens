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
