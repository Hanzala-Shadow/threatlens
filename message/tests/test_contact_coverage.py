import pytest

from message.broader import record
from message.contact_coverage import vary
from message.train import WEAK_SOURCES, sample_weight


def test_contact_variants_preserve_the_benign_body_label_and_parent_group():
    observed = {}
    for index in range(300):
        parent = record(f"Bank receipt {index}: payment completed.", 0, "finee_weak_negative")
        parent["group_id"] = "one-parent-family"
        item, kind = vary(parent)
        assert item["text"].startswith(parent["text"])
        assert item["label"] == "0" and item["group_id"] == parent["group_id"]
        assert item["source"] in WEAK_SOURCES
        assert sample_weight(item, {}) == 0.5
        assert vary(parent) == (item, kind)
        observed.setdefault(kind, item)
    assert set(observed) == {"plain", "url", "phone", "email", "number"}
    assert ".example.invalid/" in observed["url"]["text"]
    assert "Reference ID:" in observed["number"]["text"]


def test_contact_variants_refuse_gold_or_positive_inputs():
    with pytest.raises(ValueError, match="weak benign"):
        vary(record("A legitimate email", 0, "enron_legitimate"))
    with pytest.raises(ValueError, match="weak benign"):
        vary(record("A fraudulent request", 1, "finee_weak_negative"))
