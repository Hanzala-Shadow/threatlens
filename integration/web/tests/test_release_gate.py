"""Fixed benchmark comparison on aggregate synthetic examples."""

import unittest

from integration.release_gate import no_regression


def report(tp=90, fp=5, fn=10, tn=95):
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (tn + fp),
        "denominators": {
            "sample_count": tp + fp + fn + tn,
            "recall": tp + fn,
            "false_positive_rate": tn + fp,
        },
    }


class ReleaseGateTests(unittest.TestCase):
    def test_equal_or_improved_candidate_passes(self):
        no_regression(report(), report())
        no_regression(report(tp=92, fp=3, fn=8, tn=97), report())

    def test_degraded_or_reshuffled_candidate_fails(self):
        for candidate in (
            report(tp=89, fp=5, fn=11, tn=95),
            report(tp=90, fp=6, fn=10, tn=94),
            report(tp=90, fp=5, fn=10, tn=96),
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                no_regression(candidate, report())

    def test_undefined_champion_precision_does_not_crash(self):
        champion = report(tp=0, fp=0, fn=10, tn=90)
        challenger = report(tp=2, fp=0, fn=8, tn=90)
        no_regression(challenger, champion)
        with self.assertRaisesRegex(ValueError, "false-positive rate"):
            no_regression(report(tp=2, fp=1, fn=8, tn=89), champion)


if __name__ == "__main__":
    unittest.main()
