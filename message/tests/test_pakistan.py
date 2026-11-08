import csv
import io

from message.broader import record
from message.pakistan import convert, holdout
from message.selection import select_threshold


def test_reviewed_labels_keep_promotions_separate_from_fraud():
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["Label", "Messages"])
    writer.writeheader()
    for label, count in [("Normal", 2999), ("Promotional", 1499), ("fraud", 1119)]:
        writer.writerows({"Label": label, "Messages": f"{label} message {i}"} for i in range(count))
    rows, evidence = convert(buffer.getvalue().encode())
    assert len(rows) == 5617
    assert {(row["source"], row["label"]) for row in rows} == {
        ("pakistan_normal", "0"),
        ("pakistan_promotional", "0"),
        ("pakistan_fraud", "1"),
    }
    assert evidence["exact_label_conflicts"] == 0


def test_reviewed_holdout_keeps_campaigns_and_ids_disjoint():
    rows = [
        dict(record(f"SMS {i}", (i // 2) % 2, "pakistan_normal"), group_id=str(i // 2))
        for i in range(200)
    ]
    fitting, testing = holdout(rows)
    assert fitting and testing
    assert {row["group_id"] for row in fitting}.isdisjoint(row["group_id"] for row in testing)
    assert {row["message_id"] for row in fitting}.isdisjoint(row["message_id"] for row in testing)
    assert (fitting, testing) == holdout(rows)


def test_reviewed_source_failure_cannot_hide_in_other_sms_sources():
    rows, scores = [], []
    for source, label, values in [
        ("enron_legitimate", 0, [0.1] * 200),
        ("nazario_phishing", 1, [0.95] * 200),
        ("smishdetect_english", 0, [0.1] * 200),
        ("imc25_smishing", 1, [0.95] * 200),
        ("pakistan_normal", 0, [0.8] * 20),
        ("pakistan_fraud", 1, [0.7] * 20),
    ]:
        rows.extend(record(f"{source} {i}", label, source) for i in range(len(values)))
        scores.extend(values)
    _, result = select_threshold(
        rows,
        scores,
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
    )
    assert not result["targets_met"]
