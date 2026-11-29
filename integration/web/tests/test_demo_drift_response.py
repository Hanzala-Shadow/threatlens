"""The synthetic rehearsal remains isolated from production batch intake."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from integration.demo_drift_response import make_synthetic_batch, simulate_drift
from integration.retrain_message import FIELDS, split_batch


class DemoDriftResponseTests(unittest.TestCase):
    def test_drift_triggers_same_monitor_alert(self):
        output = io.StringIO()
        with redirect_stdout(output):
            alert = simulate_drift({"message": {"size": [10] * 5}})
        event = json.loads(output.getvalue())
        self.assertEqual(event["event"], "drift_alert")
        self.assertEqual(event["feature"], "size")
        self.assertGreaterEqual(alert["psi"], 0.2)

    def test_batch_is_visibly_synthetic_and_group_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.csv"
            make_synthetic_batch(path)
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, FIELDS)
                rows = list(reader)
            self.assertEqual(len(rows), 160)
            self.assertTrue(all(row["source"].endswith("_synthetic_demo") for row in rows))
            self.assertTrue(all("TRAINING SIMULATION" in row["text"] for row in rows))
            training, holdout = split_batch(path, set(), set())
            self.assertFalse(
                {row["group_id"] for row in training} & {row["group_id"] for row in holdout}
            )


if __name__ == "__main__":
    unittest.main()
