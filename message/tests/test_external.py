import pytest

from message import external
from message.broader import record
from message.data import write_csv
from message.external import exclude_reference, workbook_records
from message.model import sha256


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


def test_postfit_recomputes_overlap_instead_of_trusting_a_zero_overlap_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(external, "REFERENCES", ["reference.csv"])
    monkeypatch.setattr(external, "verify_training", lambda *_: "verified-split")
    candidate = record("Verify invoice 999 at https://two.invalid", 1, "external")
    reference = record("Verify invoice 123 at test@example.com", 1, "training")
    write_csv("reference.csv", [reference])
    root = tmp_path / "external"
    (root / "raw").mkdir(parents=True)
    (root / "raw/source.xlsx").write_bytes(b"parser fixture")
    monkeypatch.setattr(external, "workbook_records", lambda _: ([candidate], {}))
    write_csv(root / "messages.csv", [candidate])
    model = {"model_sha256": "frozen", "threshold": 0.59, "model_version": "message-0.6.0"}
    manifest = {
        "post_fit_evaluation": model,
        "overlap_references": {"reference.csv": sha256("reference.csv")},
        "overlap_check": {"remaining_reference_group_overlap": 0},
    }
    with pytest.raises(ValueError, match="recomputed overlap exclusion"):
        external.verify_postfit(root, manifest, model, "unused")
