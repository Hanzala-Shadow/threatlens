import json

import numpy as np
import pytest

from message import row_count_balance
from message.train import train


def test_row_counts_retain_confidence_ratios_and_ignore_labels_scores_and_text():
    rows = [{"source": "fintech_safe"}] * 8 + [{"source": "fintech_fraud"}] * 2
    rows += [{"source": "weak"}] * 2
    original = [5.0] * 10 + [0.5] * 2
    control, control_evidence = row_count_balance.training_weights(rows, original, 0.0)
    assert control == original and control_evidence["normalization_scale"] == 1
    adjusted, evidence = row_count_balance.training_weights(rows, original, 1.0)
    assert evidence["training_rows"] == 12 and evidence["mean_family_rows"] == 6
    assert evidence["families"]["fintech"]["rows"] == 10
    np.testing.assert_allclose(sum(adjusted), sum(original))
    np.testing.assert_allclose(sum(adjusted[:10]) / sum(adjusted[10:]), 10)
    changed = [{**r, "label": str(i % 2), "score": 1, "text": "unused"} for i, r in enumerate(rows)]
    assert row_count_balance.training_weights(changed, original, 1.0) == (adjusted, evidence)
    halfway, _ = row_count_balance.training_weights(rows, original, 0.5)
    np.testing.assert_allclose(sum(halfway[:10]) / sum(halfway[10:]), 10 * np.sqrt(5))
    np.testing.assert_allclose(sum(halfway), sum(original))
    assert row_count_balance.evidence_sha256(evidence) == row_count_balance.evidence_sha256(
        dict(reversed(list(evidence.items())))
    )


@pytest.mark.parametrize(
    "rows,original,power",
    [
        ([], [], 1),
        ([{"source": "a"}], [], 1),
        ([{"source": "a"}], [1], 0.2),
        ([{"source": "a"}], [float("nan")], 1),
        ([{"source": "a"}], [float("inf")], 1),
        ([{"source": "a"}], [0], 1),
        ([{"source": "a"}], [-1], 1),
        ([{"source": "a"}], ["1"], 1),
        ([{"source": ""}], [1], 1),
        ([{}], [1], 1),
    ],
)
def test_invalid_row_weight_inputs_fail(rows, original, power):
    with pytest.raises(ValueError):
        row_count_balance.training_weights(rows, original, power)


@pytest.mark.parametrize("field", ["training_rows", "adjusted_total_weight", "normalization_scale"])
def test_changed_fitted_weight_arithmetic_fails(field):
    _, evidence = row_count_balance.training_weights(
        [{"source": "a"}] * 8 + [{"source": "b"}] * 2,
        [0.5] * 8 + [5.0] * 2,
        1,
    )
    evidence[field] += 1
    with pytest.raises(ValueError, match="fitted row-count"):
        row_count_balance.validate_evidence(evidence)


def test_version_and_changed_row_count_protocol_fail(tmp_path, monkeypatch):
    row_count_balance.load_policy("message-0.23.0")
    with pytest.raises(ValueError, match="committed protocol"):
        row_count_balance.load_policy("message-0.22.0")
    policy = json.loads(row_count_balance.POLICY_PATH.read_text())
    policy["source_row_count_power"] = [0.0, 0.25]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(row_count_balance, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        row_count_balance.load_policy("message-0.23.0")
    with pytest.raises(ValueError, match="dedicated classifier"):
        train("unused", "unused", "message-0.23.0")


@pytest.mark.parametrize(
    "change",
    [
        {"fitting_device": "cuda"},
        {"nli_encoder": None},
        {"nli_cache_dir": None},
        {"broader": False},
        {"contact_independent": False},
        {"reserved_cohorts": []},
        {"defer_evaluation": False},
        {"track": True},
        {"nli_histogram": True},
        {"nli_blend": True},
        {"nli_source_balanced": True},
        {"nli_channel_stability": True},
    ],
)
def test_row_count_trial_cannot_bypass_isolation(change):
    options = dict(
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder="provider",
        nli_cache_dir="cache",
        reserved_cohorts=["reserved"],
        fitting_device="cpu",
        nli_row_count_balanced=True,
    )
    options.update(change)
    with pytest.raises(ValueError, match="Blend fitting|one classifier experiment"):
        train("unused", "unused", "message-0.23.0", **options)
