import numpy as np
import pytest

from message.data import group_rows, split_rows
from message.evaluate import choose_threshold, metrics


def test_threshold_uses_validation_labels():
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    labels = [0, 1, 0, 1]
    threshold = choose_threshold(labels, scores)
    assert threshold == 0.4
    assert metrics(labels, scores, threshold)["recall"] == 1.0


def test_undefined_precision_keeps_denominator():
    result = metrics([0, 1], [0.1, 0.2], 0.5)
    assert result["precision"] is None
    assert result["denominators"]["precision"] == 0
    assert result["confusion_matrix"] == [[1, 0], [1, 0]]


def test_template_campaign_is_grouped():
    rows = [
        {"message_id": "a" * 64, "text": "Verify account 123 https://one.invalid/", "label": "1"},
        {"message_id": "b" * 64, "text": "Verify account 999 https://two.invalid/", "label": "1"},
        {"message_id": "c" * 64, "text": "Team meeting notes tomorrow", "label": "0"},
    ]
    group_rows(rows)
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert rows[0]["group_id"] != rows[2]["group_id"]


def test_group_splits_are_disjoint_and_reproducible():
    rows = [
        {"message_id": str(i), "group_id": f"campaign-{i // 2}", "label": str((i // 2) % 2)}
        for i in range(140)
    ]
    first = split_rows(rows)
    assert first == split_rows(rows)
    groups = {name: {r["group_id"] for r in values} for name, values in first.items()}
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]
    assert not groups["train"] & groups["validation"]


def test_duplicate_templates_bridge_supplied_groups_transitively():
    rows = [
        {"message_id": "a" * 64, "text": "Receipt amount 123 paid", "group_id": "one"},
        {"message_id": "b" * 64, "text": "Receipt amount 999 paid", "group_id": "two"},
        {"message_id": "c" * 64, "text": "Completely different wording", "group_id": "two"},
        {"message_id": "d" * 64, "text": "A separate conversation", "group_id": "other"},
    ]
    group_rows(rows)
    assert rows[0]["group_id"] == rows[1]["group_id"] == rows[2]["group_id"]
    assert rows[3]["group_id"] != rows[0]["group_id"]


def test_degenerate_dataset_is_rejected():
    rows = [{"message_id": str(i), "group_id": f"campaign-{i}", "label": "0"} for i in range(70)]
    with pytest.raises(ValueError, match="Both classes"):
        split_rows(rows)
