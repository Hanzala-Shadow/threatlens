import csv
import io
from types import SimpleNamespace

import pytest

from message import nest_validation as validation
from message.data import write_csv, write_json
from message.model import sha256


def publisher():
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=validation.COLUMNS)
    writer.writeheader()
    for i in range(146):
        key = chr(97 + i // 26) + chr(97 + i % 26)
        writer.writerow(
            {
                **dict.fromkeys(validation.COLUMNS, ""),
                "record_id": str(i),
                "true_label": "legit" if i < 77 else "phish",
                "body": " ".join(
                    "token" + key + suffix
                    for suffix in ["alpha", "bravo", "charlie", "delta", "echo"]
                ),
                "subject": "do not use subject",
                "sender": "do not use sender",
                "has_request_personal_information": "do not use cue annotation",
            }
        )
    return stream.getvalue().encode()


def test_only_message_bodies_enter_the_classifier_rows():
    rows, lineage, counts = validation.source_rows(publisher())
    assert len(rows) == 146 and counts["exact_conflicts"] == 0
    assert {row["label"] for row in rows} == {"0", "1"}
    assert all("do not use" not in row["text"] for row in rows)
    assert sum(map(len, lineage.values())) == 146


@pytest.mark.parametrize("change", ["label", "identifier", "schema"])
def test_changed_labels_ids_or_schema_fail_before_scoring(change):
    raw = publisher()
    if change == "label":
        raw = raw.replace(b"legit", b"spam", 1)
    elif change == "identifier":
        raw = raw.replace(b"\r\n1,", b"\r\n0,", 1)
    else:
        raw = raw.replace(b"record_id", b"unexpected_id", 1)
    with pytest.raises(ValueError):
        validation.source_rows(raw)


def test_frozen_cohort_rejects_changed_references_without_overwriting_first_results(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    old = [
        {
            "message_id": "old",
            "group_id": "old",
            "source": "gold",
            "label": "0",
            "text": "Historical reference from a different source",
        }
    ]
    training, model = tmp_path / "training", tmp_path / "model"
    for path in [
        training / "processed/messages.csv",
        tmp_path / "past.csv",
        tmp_path / "data/processed/messages.csv",
        tmp_path / "data/broader-0.4.0/processed/messages.csv",
        tmp_path / "data/broader-0.6.0/processed/messages.csv",
        tmp_path / "data/roman-urdu-external/messages.csv",
    ]:
        write_csv(path, old)
    split = {
        "dataset_sha256": sha256(training / "processed/messages.csv"),
        "group_overlap": 0,
        "evaluation_references": {str(tmp_path / "past.csv"): sha256(tmp_path / "past.csv")},
    }
    write_json(training / "splits/manifest.json", split)
    model.mkdir()
    (model / "pipeline.joblib").write_bytes(b"frozen fixture")
    fitted = {
        "model_version": "fixture",
        "threshold": 0.5,
        "source_commit": "fixture",
        "model_sha256": sha256(model / "pipeline.joblib"),
        "dataset_sha256": split["dataset_sha256"],
        "split_manifest_sha256": sha256(training / "splits/manifest.json"),
    }
    write_json(model / "manifest.json", fitted)
    source = tmp_path / "source.csv"
    source.write_bytes(publisher())
    monkeypatch.setitem(validation.SOURCE, "bytes", source.stat().st_size)
    monkeypatch.setitem(validation.SOURCE, "sha256", sha256(source))
    monkeypatch.setattr(
        "message.nest_validation.subprocess.check_output", lambda *args, **kwargs: "fixture-source"
    )
    cohort = tmp_path / "cohort"
    manifest = validation.prepare(cohort, model, training, source)
    assert manifest["retained_rows"] == 146
    assert manifest["frozen_model"] == fitted
    assert not (cohort / "predictions.json").exists()
    with pytest.raises(ValueError, match="first NEST cohort"):
        validation.prepare(cohort, model, training, source)
    monkeypatch.setattr(
        validation,
        "MessageModel",
        lambda _: SimpleNamespace(manifest={**fitted, "mlflow_run_id": "published"}),
    )
    monkeypatch.setattr(
        validation,
        "evaluate_images",
        lambda *args, **kwargs: pytest.fail("Reference checks must precede predictions"),
    )
    (tmp_path / "past.csv").write_text("changed")
    with pytest.raises(ValueError, match="prior reference changed"):
        validation.evaluate(
            cohort, model, training, tmp_path / "report.json", tmp_path / "suite.json"
        )
    assert not (cohort / "predictions.json").exists()
    write_csv(tmp_path / "past.csv", old)
    original_manifest = (cohort / "manifest.json").read_bytes()
    write_json(cohort / "predictions/fixture/text.json", [{"score": 0.8}])
    next_model = tmp_path / "next-model"
    next_model.mkdir()
    (next_model / "pipeline.joblib").write_bytes(b"next frozen fixture")
    write_json(
        next_model / "manifest.json",
        {**fitted, "model_version": "next", "model_sha256": sha256(next_model / "pipeline.joblib")},
    )
    copied = tmp_path / "regression"
    repeated = validation.regression(cohort, copied, next_model, training)
    assert repeated["frozen_model"]["model_version"] == "next"
    assert repeated["original_frozen_model"] == fitted
    assert repeated["role"].startswith("Observed")
    assert (cohort / "manifest.json").read_bytes() == original_manifest
    assert (cohort / "predictions/fixture/text.json").exists()
    assert not (copied / "predictions").exists()
    assert (copied / "messages.csv").read_bytes() == (cohort / "messages.csv").read_bytes()
    with pytest.raises(ValueError, match="first NEST regression"):
        validation.regression(cohort, copied, next_model, training)
    frozen_source = copied / "source.csv"
    frozen_source.write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        validation.regression(copied, tmp_path / "changed", next_model, training)
    assert not (tmp_path / "changed").exists()


def test_small_sample_intervals_are_reported_without_replacing_acceptance_targets():
    assert validation.wilson(0, 0) is None
    lower, upper = validation.wilson(0, 77)
    assert lower == pytest.approx(0) and 0.04 < upper < 0.05
    lower, upper = validation.wilson(69, 69)
    assert 0.94 < lower < 1 and upper == pytest.approx(1)
