import json

import pytest

from message.calibration import calibrate, precision_at_prevalence, select
from message.data import read_csv, write_csv, write_json
from message.model import MessageModel, sha256
from message.tests.test_fitting_checkpoint import research_data
from message.train import complete_evaluation, train

TARGETS = {
    "precision_minimum": 0.9,
    "recall_minimum": 0.85,
    "false_positive_rate_maximum": 0.05,
}
POLICY = {
    "development_false_positive_maximum": 0.005,
    "stress_prevalences": [0.01, 0.05, 0.1],
    "ranking": "Strict development false-positive budget, then weakest recall.",
}


def examples(positive_count=100, low_positives=10):
    rows, scores = [], []
    for source, label, values in [
        ("enron_legitimate", 0, [0.1] * 20),
        ("nazario_phishing", 1, [0.95] * 20),
        ("smishdetect_english", 0, [0.1] * 19 + [0.8]),
        ("imc25_smishing", 1, [0.9] * (positive_count - low_positives) + [0.6] * low_positives),
    ]:
        for i, score in enumerate(values):
            rows.append({"source": source, "label": str(label), "message_id": source + str(i)})
            scores.append(score)
    return rows, scores


def test_conservative_calibration_reduces_false_alarms_without_changing_acceptance():
    rows, scores = examples()
    threshold, result = select(rows, scores, [], [], TARGETS, POLICY)
    assert result["targets_met"]
    assert 0.8 < threshold <= 0.9
    assert result["populations"]["sms"]["recall"] == 0.9
    assert result["populations"]["sms"]["false_positive_rate"] == 0
    assert TARGETS["false_positive_rate_maximum"] == 0.05


def test_calibration_cannot_relax_recall_to_hide_false_alarms():
    rows, scores = examples(low_positives=20)
    _, result = select(rows, scores, [], [], TARGETS, POLICY)
    assert not result["targets_met"]


def test_prevalence_is_a_diagnostic_and_never_changes_the_selected_threshold():
    rows, scores = examples()
    a, _ = select(rows, scores, [], [], TARGETS, POLICY)
    b, _ = select(rows, scores, [], [], TARGETS, {**POLICY, "stress_prevalences": [0.001, 0.8]})
    assert a == b
    assert precision_at_prevalence(0.9, 0.01, 0.05) == pytest.approx(0.8256880734)
    assert precision_at_prevalence(0, 0, 0.05) is None
    with pytest.raises(ValueError, match="Prevalence"):
        precision_at_prevalence(0.9, 0.01, 0)


def parent(tmp_path):
    data, model = research_data(tmp_path / "data"), tmp_path / "parent"
    rows = read_csv(data / "splits/validation.csv")
    sources = ["enron_legitimate", "nazario_phishing", "smishdetect_english", "imc25_smishing"]
    for i, row in enumerate(rows):
        row["source"] = sources[i % 4]
    write_csv(data / "splits/validation.csv", rows)
    weak = [
        {
            "message_id": "weak",
            "group_id": "weak",
            "source": "nus_weak_negative",
            "label": "0",
            "text": "Project lunch notes are ready",
        }
    ]
    write_csv(data / "development-conversations.csv", weak)
    manifest = json.loads((data / "splits/manifest.json").read_text())
    manifest["splits"]["validation"]["sha256"] = sha256(data / "splits/validation.csv")
    manifest["conversation_development"] = {
        "rows": 1,
        "sha256": sha256(data / "development-conversations.csv"),
    }
    write_json(data / "splits/manifest.json", manifest)
    train(data, model, "parent-test", defer_evaluation=True)
    complete_evaluation(data, model)
    policy = tmp_path / "policy.json"
    write_json(
        policy,
        {
            **POLICY,
            "parent_model_version": "parent-test",
            "parent_model_sha256": sha256(model / "pipeline.joblib"),
            "model_version": "calibration-test",
        },
    )
    return data, model, policy


def test_calibration_scores_development_only_and_preserves_parent_and_pipeline(
    tmp_path, monkeypatch
):
    data, base, policy = parent(tmp_path)
    before = (base / "manifest.json").read_bytes()
    original = MessageModel.scores
    seen = []

    def observe(self, texts, **kwargs):
        assert not any("test-only" in text or text.startswith("train ") for text in texts)
        seen.extend(texts)
        return original(self, texts, **kwargs)

    output = tmp_path / "calibrated"
    with monkeypatch.context() as phase:
        phase.setattr(MessageModel, "scores", observe)
        result = calibrate(base, data, output, policy)
    assert result["release_status"] == "pending_internal_evaluation"
    assert len(seen) == 9
    assert (base / "manifest.json").read_bytes() == before
    assert sha256(base / "pipeline.joblib") == sha256(output / "pipeline.joblib")
    assert not (output / "metrics.json").exists()
    with pytest.raises(ValueError, match="Preserve the previous"):
        calibrate(base, data, output, policy)
    complete_evaluation(data, output)
    assert MessageModel(output).manifest["model_version"] == "calibration-test"


def test_failed_calibration_does_not_create_a_model_or_score_test(tmp_path, monkeypatch):
    data, base, policy = parent(tmp_path)

    def inverted(self, texts, **kwargs):
        assert not any("test-only" in text for text in texts)
        return [0.99 if "Project" in text else 0.01 for text in texts]

    monkeypatch.setattr(MessageModel, "scores", inverted)
    output = tmp_path / "failed"
    result = calibrate(base, data, output, policy)
    assert result["status"] == "failed_development_targets"
    assert (output / "calibration.json").is_file()
    assert not (output / "manifest.json").exists()
    assert not (output / "pipeline.joblib").exists()
