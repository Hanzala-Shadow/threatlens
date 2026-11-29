import json

import numpy as np
import pytest

from message import source_balance
from message.train import train


def test_source_mass_balancing_is_training_only_and_preserves_total_weight():
    rows = (
        [{"source": "fintech_safe"}] * 8
        + [{"source": "fintech_fraud"}] * 2
        + [{"source": "other"}] * 2
    )
    original = [5.0] * 10 + [1.0] * 2
    control, _ = source_balance.training_weights(rows, original, 0.0)
    assert control == original
    balanced, evidence = source_balance.training_weights(rows, original, 1.0)
    np.testing.assert_allclose(sum(balanced), 52)
    np.testing.assert_allclose(sum(balanced[:10]), sum(balanced[10:]))
    assert evidence["families"]["fintech"]["rows"] == 10
    assert evidence["families"]["fintech"]["original_mass"] == 50
    changed = [{**r, "label": str(i % 2), "text": "unused"} for i, r in enumerate(rows)]
    assert source_balance.training_weights(changed, original, 1.0) == (balanced, evidence)
    square_root, _ = source_balance.training_weights(rows, original, 0.5)
    np.testing.assert_allclose(sum(square_root[:10]) / sum(square_root[10:]), 5)


@pytest.mark.parametrize(
    "power,original", [(0.2, [1.0]), (1.0, []), (1.0, [float("nan")]), (1.0, [0.0])]
)
def test_invalid_source_weights_stop(power, original):
    with pytest.raises(ValueError):
        source_balance.training_weights([{"source": "source"}], original, power)


def test_changed_source_protocol_is_rejected(tmp_path, monkeypatch):
    policy = json.loads(source_balance.POLICY_PATH.read_text())
    policy["source_balance_power"] = [0.0, 0.25]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(source_balance, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        source_balance.load_policy("message-0.21.0")


@pytest.mark.parametrize(
    "change",
    [
        {"fitting_device": "cuda"},
        {"nli_cache_dir": None},
        {"reserved_cohorts": []},
        {"defer_evaluation": False},
        {"track": True},
        {"nli_blend": True},
    ],
)
def test_source_balance_cannot_bypass_isolation(change):
    options = dict(
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder="provider",
        nli_cache_dir="cache",
        reserved_cohorts=["reserved"],
        fitting_device="cpu",
        nli_source_balanced=True,
    )
    options.update(change)
    with pytest.raises(ValueError, match="Blend fitting|one classifier experiment"):
        train("unused", "unused", "message-0.21.0", **options)
