import pytest

from message.validation import convert_records, edit_distance, exclude_overlap, passes


def test_source_spam_stays_separate_and_conflicts_are_quarantined():
    rows, report = convert_records(
        [
            {"LABEL": "Smishing", "TEXT": "Verify your bank password"},
            {"LABEL": "spam", "TEXT": "Discount on our holiday sale"},
            {"LABEL": "HAM", "TEXT": "Lunch tomorrow?"},
            {"LABEL": "ham", "TEXT": "Conflicting example"},
            {"LABEL": "smishing", "TEXT": "conflicting  example"},
        ]
    )
    assert {r["label"] for r in rows} == {"0", "1", "spam"}
    assert len(rows) == 3
    assert report["exact_conflicts"] == 1


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError, match="Unknown source label"):
        convert_records([{"LABEL": "malicious", "TEXT": "Unspecified attack type"}])


def test_external_overlap_and_conflicting_templates_are_removed():
    def row(identifier, text, label):
        return {"message_id": identifier * 64, "text": text, "label": label, "group_id": ""}

    reference = [row("a", "Verify invoice 123 at https://one.invalid", "1")]
    external = [
        row("b", "Verify invoice 999 at https://two.invalid", "1"),
        row("c", "Your account number 123 is ready", "1"),
        row("d", "Your account number 999 is ready", "0"),
        row("e", "Can we meet for lunch tomorrow afternoon?", "0"),
    ]
    clean, report = exclude_overlap(reference, external)
    assert [r["message_id"] for r in clean] == ["e" * 64]
    assert report["overlapping_external_rows_removed"] == 1
    assert report["contradictory_external_rows_removed"] == 2


def test_gate_rejects_undefined_precision_and_failed_recall():
    target = {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05}
    assert not passes({"precision": None, "recall": 0, "false_positive_rate": 0}, target)
    assert not passes({"precision": 0.95, "recall": 0.8, "false_positive_rate": 0.01}, target)
    assert passes({"precision": 0.9, "recall": 0.85, "false_positive_rate": 0.05}, target)


def test_character_errors_include_insertions_deletions_and_substitutions():
    assert edit_distance("account", "acount!") == 2
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0
