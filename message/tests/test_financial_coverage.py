import json

import pytest

from message.financial_coverage import message_text, source_rows
from message.train import sample_weight


def example(body, prefix="Extract the financial entities from the following message:"):
    return {
        "messages": [
            {"role": "system", "content": "Extract entities"},
            {"role": "user", "content": prefix + " " + body},
            {"role": "assistant", "content": json.dumps({"amount": 50})},
        ]
    }


def test_weak_source_keeps_only_body_and_rejects_unknown_instructions():
    assert message_text(example("Card payment settled.")) == "Card payment settled."
    assert message_text(example("Time 12:30; payment settled.")) == "Time 12:30; payment settled."
    with pytest.raises(ValueError, match="instruction"):
        message_text(example("Card payment settled.", prefix="Unknown instruction:"))
    with pytest.raises(ValueError, match="schema"):
        message_text({"messages": [{"role": "user", "content": "Receipt"}]})


def test_weak_source_has_half_weight_without_a_policy_override():
    assert sample_weight({"source": "finee_weak_negative"}, {}) == 0.5
    assert sample_weight({"source": "imc25_smishing"}, {}) == 1


def test_weak_source_caps_templates_and_never_uses_non_latin_messages(tmp_path, monkeypatch):
    import message.financial_coverage as module

    values = [example(f"Your card payment of USD {i} has settled.") for i in range(25)]
    values.append(example("आपका भुगतान सफल है"))
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(v) for v in values))
    monkeypatch.setitem(module.SOURCE, "rows", len(values))
    rows, counts = source_rows(path)
    assert len(rows) == 10
    assert counts["non_latin_script_excluded"] == 1
    assert {r["label"] for r in rows} == {"0"}
    assert {r["source"] for r in rows} == {"finee_weak_negative"}
