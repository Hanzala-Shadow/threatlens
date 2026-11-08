import pytest

from message.broader import record
from message.repair import cap_groups
from message.selection import select_threshold


@pytest.mark.parametrize(
    ("prefix", "gate"),
    [
        ("fintech_", "financial_sms"),
        ("roman_training_", "roman_sms"),
        ("notification_synthetic", "notification_examples"),
    ],
)
def test_new_population_errors_cannot_be_hidden_by_other_sources(prefix, gate):
    rows, scores = [], []
    for source, label, score, count in [
        ("enron_legitimate", 0, 0.1, 200),
        ("nazario_phishing", 1, 0.95, 200),
        ("smishdetect_english", 0, 0.1, 200),
        ("imc25_smishing", 1, 0.95, 200),
        (prefix + "safe", 0, 0.9, 2),
        (prefix + "fraud", 1, 0.8, 2),
    ]:
        rows += [record(f"{source} {i}", label, source) for i in range(count)]
        scores += [score] * count
    _, result = select_threshold(
        rows,
        scores,
        {
            "precision_minimum": 0.9,
            "recall_minimum": 0.85,
            "false_positive_rate_maximum": 0.05,
        },
    )
    assert not result["targets_met"]
    assert gate in result


def test_repeated_financial_templates_are_capped_without_truncating_other_sources():
    rows = [dict(record(f"Financial {i}", 0, "fintech_safe"), group_id="same") for i in range(30)]
    rows += [
        dict(record(f"Original {i}", 0, "enron_legitimate"), group_id="other") for i in range(30)
    ]
    retained = cap_groups(list(reversed(rows)))
    assert sum(r["source"] == "fintech_safe" for r in retained) == 10
    assert sum(r["source"] == "enron_legitimate" for r in retained) == 30
    assert retained == cap_groups(rows)
