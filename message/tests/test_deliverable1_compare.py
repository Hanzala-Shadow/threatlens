"""The rerun comparator must reject changes to frozen selection or test scores."""

import json
import tempfile
import unittest
from pathlib import Path

from message.deliverable1_compare import compare


class RerunComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.report = {
            "selected_feature_set": "financial_word_char",
            "selected_C": 4.0,
            "selected_class_weight": None,
            "test": {
                "precision": 0.9,
                "recall": 0.85,
                "f1": 0.87,
                "false_positive_rate": 0.04,
                "confusion_matrix": [[24, 1], [3, 17]],
                "denominators": {"sample_count": 45},
            },
        }
        self.model = {
            "source_commit": "frozen",
            "dataset_sha256": "dataset",
            "split_manifest_sha256": "split",
            "lock_sha256": "available",
            "model_sha256": "binary",
            "threshold": 0.486,
        }
        self.paths = [self.root / f"{name}.json" for name in ("actual", "model", "expected", "frozen")]
        self.save()

    def save(self):
        for path, value in zip(
            self.paths, (self.report, self.model, self.report, self.model), strict=True
        ):
            path.write_text(json.dumps(value))

    def test_matching_aggregates(self):
        result = compare(*self.paths)
        self.assertEqual(result["status"], "metrics_reproduced")

    def test_changed_threshold(self):
        altered = {**self.model, "threshold": 0.5}
        self.paths[1].write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "threshold"):
            compare(*self.paths)

    def test_changed_test_score(self):
        altered = {**self.report, "test": {**self.report["test"], "recall": 0.80}}
        self.paths[0].write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "recall"):
            compare(*self.paths)


if __name__ == "__main__":
    unittest.main()
