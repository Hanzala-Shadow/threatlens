from types import SimpleNamespace

import pytest

from message.broader import record
from message.data import write_csv, write_json
from message.model import sha256
from message.repair import cap_groups
from message.selection import select_threshold
from message.verify_repair import checkpoint_stage, text_report, validate_resume


def saved_text_case(tmp_path):
    rows = [
        {"message_id": "safe", "text": "Meeting at noon", "label": "0"},
        {"message_id": "phish", "text": "Send your password", "label": "1"},
    ]
    data, predictions, report = (tmp_path / name for name in ["data.csv", "scores.json", "r.json"])
    write_csv(data, rows)
    model = SimpleNamespace(
        manifest={"model_version": "message-0.18.0", "model_sha256": "a" * 64, "threshold": 0.8},
        scores=lambda *args, **kwargs: [0.1, 0.9],
    )
    text_report(model, data, predictions, report)
    model.scores = lambda *args, **kwargs: pytest.fail("Completed first scoring was repeated")
    return model, data, predictions, report


def test_resume_preserves_completed_report_and_prediction_bytes_without_inference(tmp_path):
    model, data, predictions, report = saved_text_case(tmp_path)
    original = [p.read_bytes() for p in [predictions, report]]
    assert text_report(model, data, predictions, report, resume=True)["recall"] == 1
    assert original == [p.read_bytes() for p in [predictions, report]]
    with pytest.raises(ValueError, match="Preserve existing first evidence"):
        text_report(model, data, predictions, report)


@pytest.mark.parametrize(
    "change", ["model", "rows", "prediction_order", "scores", "missing_report"]
)
def test_resume_rejects_mismatched_or_incomplete_first_evidence(tmp_path, change):
    import json

    model, data, predictions, report = saved_text_case(tmp_path)
    if change == "model":
        model.manifest["threshold"] = 0.7
    elif change == "rows":
        data.write_text(data.read_text().replace("Meeting", "Changed"))
    elif change == "missing_report":
        report.unlink()
    else:
        saved = json.loads(predictions.read_text())
        if change == "prediction_order":
            saved.reverse()
        else:
            saved[0]["score"] = 0.99
        write_json(predictions, saved)
    with pytest.raises(ValueError):
        text_report(model, data, predictions, report, resume=True)


def test_resume_audit_binds_original_report_and_private_prediction_hashes(tmp_path):
    model, data, predictions, report = saved_text_case(tmp_path)
    output, private = tmp_path / "reports", tmp_path / "private"
    target = private / "regression-predictions" / model.manifest["model_version"] / "r.json"
    target.parent.mkdir(parents=True)
    output.mkdir()
    target.write_bytes(predictions.read_bytes())
    (output / "r.json").write_bytes(report.read_bytes())
    audit = tmp_path / "audit.json"
    write_json(
        audit,
        {
            **model.manifest,
            "original_reports": {
                "r.json": {"bytes": report.stat().st_size, "sha256": sha256(report)}
            },
            "prediction_file_inventory_only": {
                "r.json": {"bytes": target.stat().st_size, "sha256": sha256(target)}
            },
        },
    )
    validate_resume(audit, model, private, output)
    target.write_text(target.read_text() + " ")
    with pytest.raises(ValueError, match="Original completed evidence changed"):
        validate_resume(audit, model, private, output)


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
