import numpy as np
import pytest

from message.nli_selection import select

TARGETS = {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05}


class Features:
    def __init__(self, shift=0):
        self.shift = shift

    def configure(self, directory, device):
        assert device == "cpu"

    def transform(self, texts):
        return np.asarray([[0.4999 + 0.0001 * (text == "request") + self.shift] for text in texts])


class Classifier:
    def predict_proba(self, matrix):
        return np.column_stack([1 - matrix[:, 0], matrix[:, 0]])


def populations():
    return [
        {"source": source, "label": str(i % 2), "text": "request" if i % 2 else "ordinary"}
        for i, source in enumerate(
            ["enron_legitimate", "nazario_phishing", "pakistan_normal", "pakistan_fraud"]
        )
    ]


def test_boundary_cases_are_rescored_on_cpu_before_threshold_freeze():
    pipeline = type(
        "Pipeline", (), {"named_steps": {"tfidf": Features(), "classifier": Classifier()}}
    )()
    threshold, report, scores, weak = select(
        pipeline,
        populations(),
        [0.49995, 0.50005] * 2,
        [],
        [],
        TARGETS,
        "provider",
        {},
    )
    assert report["targets_met"] is True
    assert report["cpu_boundary_cases"] == 4
    assert 0 < report["gpu_cpu_max_score_difference"] < 0.0002
    np.testing.assert_allclose(scores, [0.4999, 0.5] * 2)
    assert 0.4999 < threshold < 0.5
    assert not len(weak)


def test_large_gpu_cpu_differences_refuse_a_frozen_operating_point():
    pipeline = type(
        "Pipeline", (), {"named_steps": {"tfidf": Features(0.02), "classifier": Classifier()}}
    )()
    with pytest.raises(ValueError, match="agreement failed"):
        select(pipeline, populations(), [0.49995, 0.50005] * 2, [], [], TARGETS, "provider", {})
