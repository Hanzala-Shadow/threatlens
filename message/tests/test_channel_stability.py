import json

import numpy as np
import pytest

from message import channel_stability, selection
from message.train import train

TARGETS = {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05}


def test_vector_wilson_bounds_match_known_values_and_empty_denominators():
    lower, upper = channel_stability.wilson([5, 0, 100, 0], [10, 100, 100, 0])
    np.testing.assert_allclose(lower, [0.2365930905, 0, 0.9630065018, 0], atol=1e-10)
    np.testing.assert_allclose(upper, [0.7634069095, 0.0369934982, 1, 1], atol=1e-10)


@pytest.mark.parametrize("count,expected", [(4, False), (100, True)])
def test_channel_filter_is_stricter_than_point_gates_without_replacing_them(count, expected):
    rows, scores = [], []
    for source, label in [
        ("enron_legitimate", 0),
        ("nazario_phishing", 1),
        ("pakistan_normal", 0),
        ("pakistan_fraud", 1),
    ]:
        rows += [{"source": source, "label": str(label)} for _ in range(count)]
        scores += [0.9 if label else 0.1] * count
    _, point = selection.select_threshold(rows, scores, TARGETS, midpoints=True)
    _, conservative = channel_stability.select(rows, scores, TARGETS, midpoints=True)
    assert point["targets_met"] is True
    assert conservative["targets_met"] is expected
    assert conservative["channel_stability"]["targets_met"] is expected
    assert set(conservative["channel_stability"]["populations"]) == {"all", "email", "sms"}


def test_missing_gold_channel_fails_confidence_filter():
    rows = [{"source": "pakistan_fraud", "label": "1"}] * 100
    valid, diagnostic = channel_stability.channel_bounds(rows, [0.9] * 100, [0.5], TARGETS)
    assert not valid.any() and diagnostic["email"]["precision_lower"][0] == 0


def test_changed_channel_protocol_is_rejected(tmp_path, monkeypatch):
    policy = json.loads(channel_stability.POLICY_PATH.read_text())
    policy["wilson_z"] = 1.0
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(channel_stability, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        channel_stability.load_policy("message-0.22.0")


@pytest.mark.parametrize(
    "change",
    [
        {"fitting_device": "cuda"},
        {"nli_cache_dir": None},
        {"reserved_cohorts": []},
        {"defer_evaluation": False},
        {"track": True},
        {"nli_source_balanced": True},
    ],
)
def test_channel_trial_preserves_isolation(change):
    options = dict(
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder="provider",
        nli_cache_dir="cache",
        reserved_cohorts=["reserved"],
        fitting_device="cpu",
        nli_channel_stability=True,
    )
    options.update(change)
    with pytest.raises(ValueError, match="Blend fitting|one classifier experiment"):
        train("unused", "unused", "message-0.22.0", **options)
