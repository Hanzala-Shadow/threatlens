import pytest

from message.external import exclude_reference, workbook_records


def test_postfit_overlap_joins_contact_forms_and_transitive_supplied_groups():
    def row(identifier, text, label, group=""):
        return {
            "message_id": identifier * 64,
            "text": text,
            "label": label,
            "source": "external",
            "group_id": group,
        }

    reference = [row("a", "Verify invoice 123 at https://one.invalid", "1", "prior")]
    candidates = [
        row("b", "Verify invoice 999 at test@example.com", "1"),
        row("c", "An unrelated message linked by its supplied campaign", "1", "prior"),
        row("d", "Balance 123 is ready to collect", "0"),
        row("e", "Balance 999 is ready to collect", "1"),
        row("f", "See you at the library tomorrow afternoon", "0"),
    ]
    clean, accounting = exclude_reference(reference, candidates)
    assert [r["message_id"] for r in clean] == ["f" * 64]
    assert accounting["reference_overlap_rows_removed"] == 2
    assert accounting["conflicting_group_rows_removed"] == 2


def test_external_source_rejects_changed_workbook_before_parsing():
    with pytest.raises(ValueError, match="checksum mismatch"):
        workbook_records(b"changed or unverified source")
