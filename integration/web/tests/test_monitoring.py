"""Synthetic tests for payload-free metrics and frozen-reference drift."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from integration.web.monitoring import Monitor, load_baseline, population_stability_index


class MonitorTests(unittest.TestCase):
    def test_baseline_validation_and_psi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text(
                json.dumps({"schema_version": 1, "routes": {"message": {"score": [6, 6, 6, 6, 6]}}})
            )
            self.assertEqual(load_baseline(path)["message"]["score"], [6] * 5)
            self.assertAlmostEqual(population_stability_index([6] * 5, [6] * 5), 0)
            path.write_text(
                json.dumps({"schema_version": 1, "routes": {"message": {"score": [1, 2]}}})
            )
            with self.assertRaises(ValueError):
                load_baseline(path)

    def test_metrics_and_alert_contain_only_bounded_categories(self):
        monitor = Monitor({"message": {"score": [6] * 5}}, window=30)
        output = io.StringIO()
        with redirect_stdout(output):
            for _ in range(30):
                monitor.observe("message", 200, 0.25, 120, 0.95)
        alert = json.loads(output.getvalue().strip())
        self.assertEqual(alert["event"], "drift_alert")
        self.assertEqual(alert["route"], "message")
        self.assertEqual(alert["feature"], "score")
        metrics = monitor.prometheus().decode()
        self.assertIn('threatlens_requests_total{route="message",status="2xx"} 30', metrics)
        self.assertIn('threatlens_drift_alert{route="message",feature="score"} 1', metrics)
        self.assertNotIn("submitted text", metrics)
        self.assertNotIn("127.0.0.1", metrics)


if __name__ == "__main__":
    unittest.main()
