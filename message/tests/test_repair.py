import pytest

from message.broader import record
from message.data import write_json
from message.repair import cap_groups
from message.selection import select_threshold
from message.verify_repair import checkpoint_stage


def test_completed_stage_receipt_covers_private_predictions_and_stays_outside_its_snapshot(
    tmp_path, monkeypatch
):
    model, data, output = (tmp_path / name for name in ["model", "private-data", "reports"])
    write_json(model / "manifest.json", {"model_version": "message-0.18.0"})
    calls = []

    def save(source, receipt, **kwargs):
        assert source == data and kwargs["model"] == model
        assert kwargs["additional_data"] == [output] and kwargs["log_receipt"] is True
        assert not receipt.is_relative_to(output) and not receipt.is_relative_to(data)
        calls.append(receipt.name)
        return {"stored": True}

    monkeypatch.setattr("message.checkpoint.save", save)
    assert checkpoint_stage(model, data, output, "sms") == {"stored": True}
    assert calls == ["checkpoint-base-sms-message-0.18.0.json"]


@pytest.mark.parametrize("version,stage", [("../other", "sms"), ("message-0.18.0", "../other")])
def test_stage_receipt_rejects_paths_in_model_or_stage_names(tmp_path, monkeypatch, version, stage):
    write_json(tmp_path / "model/manifest.json", {"model_version": version})
    monkeypatch.setattr(
        "message.checkpoint.save", lambda *args, **kwargs: pytest.fail("Invalid receipt uploaded")
    )
    with pytest.raises(ValueError, match="checkpoint name"):
        checkpoint_stage(tmp_path / "model", tmp_path / "data", tmp_path / "reports", stage)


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
