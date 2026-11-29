import numpy as np
import pytest

from message.model import MessageModel


class Pipeline:
    def __init__(self, values):
        self.values = values

    def predict_proba(self, texts):
        scores = np.asarray([self.values[text] for text in texts])
        return np.column_stack([1 - scores, scores])


def model(cpu):
    result = MessageModel.__new__(MessageModel)
    result.manifest = {"threshold": 0.5}
    result.pipeline = Pipeline({"near": 0.50004, "far": 0.9})
    result._cpu_pipeline = Pipeline({"near": cpu, "far": 0.9})
    result.device = "cuda"
    result.positive_index = 1
    result.cpu_boundary_cases = 0
    result.gpu_cpu_max_score_difference = 0.0
    return result


def test_gpu_evaluation_uses_cpu_decisions_near_the_frozen_threshold():
    scored = model(0.49996)
    assert scored.scores(["far", "near"]) == [0.9, 0.49996]
    assert scored.scoring_compute()["cpu_boundary_cases"] == 1
    assert scored.scoring_compute()["gpu_cpu_max_score_difference"] == pytest.approx(0.00008)
    assert scored.manifest["threshold"] == 0.5


def test_gpu_evaluation_refuses_unreliable_numerical_agreement():
    with pytest.raises(ValueError, match="agreement failed"):
        model(0.49).scores(["near"])


def test_gpu_evaluation_bounds_cpu_fallback_work_without_changing_the_threshold():
    with pytest.raises(ValueError, match="rerun this cohort on CPU"):
        model(0.49996).scores(["near"] * 513)
