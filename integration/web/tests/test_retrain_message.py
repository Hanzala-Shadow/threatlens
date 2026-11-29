"""Synthetic intake checks for the drift-response batch."""

import csv
import tempfile
import unittest
from pathlib import Path

from integration.retrain_message import FIELDS, split_batch, validate_batch_manifest


class RetrainBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "batch.csv"
        self.rows = [
            {
                "message_id": f"new-{i}",
                "text": f"Example {i}",
                "label": str(i % 2),
                "source": "new_sms_synthetic",
                "group_id": f"group-{i}",
            }
            for i in range(100)
        ]

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

    def test_deterministic_disjoint_split(self):
        self.write()
        first = split_batch(self.path, set(), set())
        second = split_batch(self.path, set(), set())
        self.assertEqual(first, second)
        self.assertFalse({r["group_id"] for r in first[0]} & {r["group_id"] for r in first[1]})

    def test_existing_group_and_id_are_rejected(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "group"):
            split_batch(self.path, set(), {"group-1"})
        with self.assertRaisesRegex(ValueError, "ID"):
            split_batch(self.path, {"new-1"}, set())

    def test_demo_manifest_cannot_claim_independent_review(self):
        manifest = {
            "schema_version": 1,
            "batch_sha256": "expected",
            "source_description": "Fictional examples",
            "collected_at_utc": "2026-11-29T00:00:00Z",
            "source_role": "synthetic_demo",
            "synthetic_demo": True,
            "independent_of_frozen_test": False,
            "labels_human_reviewed": False,
        }
        validate_batch_manifest(manifest, "expected", demo_only=True)
        with self.assertRaises(ValueError):
            validate_batch_manifest(manifest, "expected")
        manifest["independent_of_frozen_test"] = True
        with self.assertRaises(ValueError):
            validate_batch_manifest(manifest, "expected", demo_only=True)


if __name__ == "__main__":
    unittest.main()
