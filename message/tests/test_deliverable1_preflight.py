"""Synthetic checks for the private snapshot guard; no real messages are loaded."""

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from message.deliverable1_preflight import FIELDS, validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def row(number, label, source):
    return {
        "message_id": f"id-{number}",
        "text": f"synthetic sample {number}",
        "label": str(label),
        "source": source,
        "group_id": f"group-{number}",
    }


class SnapshotValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.parts = {
            "train": [row(1, 0, "enron_legitimate"), row(2, 1, "nazario_phishing")],
            "validation": [row(3, 0, "enron_legitimate"), row(4, 1, "nazario_phishing")],
            "test": [row(5, 0, "enron_legitimate"), row(6, 1, "nazario_phishing")],
        }
        self.weak = [row(7, 0, "nus_weak_negative")]
        write_csv(
            self.root / "processed/messages.csv",
            [*sum(self.parts.values(), []), *self.weak],
        )
        write_csv(self.root / "development-conversations.csv", self.weak)
        reference = self.root / "external.csv"
        reference.write_text("frozen independent cohort\n")
        self.manifest = {
            "dataset_sha256": sha(self.root / "processed/messages.csv"),
            "group_overlap": 0,
            "evaluation_references": {str(reference): sha(reference)},
            "conversation_development": {
                "rows": 1,
                "sha256": sha(self.root / "development-conversations.csv"),
                "source_counts": {"nus_weak_negative": 1},
            },
            "splits": {},
        }
        for name, rows in self.parts.items():
            path = self.root / f"splits/{name}.csv"
            write_csv(path, rows)
            self.manifest["splits"][name] = {
                "sha256": sha(path),
                "class_counts": dict(Counter(r["label"] for r in rows)),
                "source_class_counts": dict(
                    Counter(f'{r["source"]}:{r["label"]}' for r in rows)
                ),
                "groups": len(rows),
            }
        self.save_manifest()

    def save_manifest(self):
        (self.root / "splits/manifest.json").write_text(json.dumps(self.manifest))

    def test_valid_frozen_snapshot(self):
        report = validate(
            self.root,
            expected_dataset=self.manifest["dataset_sha256"],
            expected_split_manifest=sha(self.root / "splits/manifest.json"),
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["partitions"]["train"]["rows"], 2)

    def test_valid_message_longer_than_default_csv_field_limit(self):
        self.parts["train"][0]["text"] = "synthetic " + "x" * 131072
        processed = self.root / "processed/messages.csv"
        write_csv(processed, [*sum(self.parts.values(), []), *self.weak])
        self.manifest["dataset_sha256"] = sha(processed)
        train = self.root / "splits/train.csv"
        write_csv(train, self.parts["train"])
        self.manifest["splits"]["train"]["sha256"] = sha(train)
        self.save_manifest()

        original_limit = csv.field_size_limit()
        csv.field_size_limit(131072)
        try:
            report = validate(
                self.root,
                expected_dataset=self.manifest["dataset_sha256"],
                expected_split_manifest=sha(self.root / "splits/manifest.json"),
            )
        finally:
            csv.field_size_limit(original_limit)
        self.assertEqual(report["status"], "passed")

    def test_corrupted_processed_schema(self):
        path = self.root / "processed/messages.csv"
        path.write_text("message_id,label\nid-1,0\n")
        self.manifest["dataset_sha256"] = sha(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            validate(self.root)

    def test_missing_split(self):
        (self.root / "splits/test.csv").unlink()
        with self.assertRaisesRegex(ValueError, "test split checksum"):
            validate(self.root)

    def test_split_row_disagrees_with_processed(self):
        self.parts["train"][0]["text"] = "changed synthetic text"
        path = self.root / "splits/train.csv"
        write_csv(path, self.parts["train"])
        self.manifest["splits"]["train"]["sha256"] = sha(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "row differs"):
            validate(self.root)

    def test_group_leakage_even_with_updated_manifest(self):
        self.parts["test"][0]["group_id"] = self.parts["train"][0]["group_id"]
        processed = [*sum(self.parts.values(), []), *self.weak]
        write_csv(self.root / "processed/messages.csv", processed)
        self.manifest["dataset_sha256"] = sha(self.root / "processed/messages.csv")
        path = self.root / "splits/test.csv"
        write_csv(path, self.parts["test"])
        self.manifest["splits"]["test"]["sha256"] = sha(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Group leakage"):
            validate(self.root)

    def test_protected_reference_changed(self):
        (self.root / "external.csv").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Protected evaluation reference"):
            validate(self.root)

    def test_weak_source_in_gold_split(self):
        self.parts["validation"][0]["source"] = "nus_weak_negative"
        write_csv(
            self.root / "processed/messages.csv",
            [*sum(self.parts.values(), []), *self.weak],
        )
        self.manifest["dataset_sha256"] = sha(self.root / "processed/messages.csv")
        path = self.root / "splits/validation.csv"
        write_csv(path, self.parts["validation"])
        self.manifest["splits"]["validation"].update(
            sha256=sha(path),
            source_class_counts=dict(
                Counter(f'{r["source"]}:{r["label"]}' for r in self.parts["validation"])
            ),
        )
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Weak-labelled source"):
            validate(self.root)


if __name__ == "__main__":
    unittest.main()
