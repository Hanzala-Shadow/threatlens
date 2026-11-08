import pytest

from message import additional_validation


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
