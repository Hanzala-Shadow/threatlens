import copy
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from message import phishfuzzer_validation as validation
from message.data import write_csv, write_json
from message.model import sha256


@pytest.fixture
def publisher(monkeypatch):
    rows = []
    for label in ["Valid", "Phishing"]:
        for _ in range(30):
            key = chr(97 + len(rows) // 26) + chr(97 + len(rows) % 26)
            rows.append(
                {
                    **dict.fromkeys(validation.COLUMNS, "metadata must not enter features"),
                    "No.": len(rows),
                    "Original_ID": len(rows),
                    "Type": label,
                    "Body": " ".join(
                        key + suffix for suffix in ["alpha", "bravo", "charlie", "delta", "echo"]
                    ),
                    "Source": "Manual",
                    "Created by": "Human",
                    "Language": "en",
                }
            )
    for changes in [
        {"Type": "Spam"},
        {"Type": "Spam", "Created by": "Huamn"},
        {"Type": "Spam", "Created by": None},
        {"Language": "no"},
        {"Source": "Nazario Line 3"},
    ]:
        rows.append({**rows[0], "No.": len(rows), "Original_ID": len(rows), **changes})
    monkeypatch.setattr(validation, "PUBLISHER_COUNTS", dict(Counter(r["Type"] for r in rows)))
    monkeypatch.setattr(
        validation,
        "MANUAL_COUNTS",
        dict(Counter(r["Type"] for r in rows if r["Source"] == "Manual")),
    )
    return rows


def test_only_literal_eligible_bodies_are_retained(publisher):
    rows, lineage, counts = validation.source_rows(json.dumps(publisher))
    assert len(rows) == 60 and set(row["label"] for row in rows) == {"0", "1"}
    assert all("metadata" not in row["text"] for row in rows)
    assert sum(map(len, lineage.values())) == 60
    assert counts["exclusions"] == {
        "ordinary_spam": 1,
        "unverified_creator": 2,
        "non_english": 1,
        "public_aggregation": 1,
    }


@pytest.mark.parametrize("change", ["label", "schema", "identifier", "seed", "body"])
def test_malformed_publisher_data_is_rejected(publisher, change):
    rows = copy.deepcopy(publisher)
    if change == "label":
        rows[0]["Type"] = "unknown"
    elif change == "schema":
        del rows[0]["Sender"]
    elif change == "identifier":
        rows[0]["No."] = rows[1]["No."]
    elif change == "seed":
        rows[0]["Original_ID"] = 999
    else:
        rows[0]["Body"] = ""
    with pytest.raises(ValueError):
        validation.source_rows(json.dumps(rows))


def test_freeze_quarantine_and_first_prediction_guards(tmp_path, monkeypatch, publisher):
    monkeypatch.chdir(tmp_path)
    old = [
        {
            "message_id": "old",
            "group_id": "old",
            "source": "gold",
            "label": "0",
            "text": "Different historical source content remains protected",
        }
    ]
    training, model, nest = tmp_path / "training", tmp_path / "model", tmp_path / "nest"
    reference = tmp_path / "prior.csv"
    for path in [
        reference,
        training / "processed/messages.csv",
        nest / "messages.csv",
        tmp_path / "data/processed/messages.csv",
        tmp_path / "data/broader-0.4.0/processed/messages.csv",
        tmp_path / "data/broader-0.6.0/processed/messages.csv",
        tmp_path / "data/roman-urdu-external/messages.csv",
    ]:
        write_csv(path, old)
    split = {
        "dataset_sha256": sha256(training / "processed/messages.csv"),
        "group_overlap": 0,
        "evaluation_references": {
            str(reference): sha256(reference),
            "data/processed/messages.csv": sha256(tmp_path / "data/processed/messages.csv"),
        },
    }
    write_json(training / "splits/manifest.json", split)
    write_json(nest / "manifest.json", {"messages_sha256": sha256(nest / "messages.csv")})
    model.mkdir()
    (model / "pipeline.joblib").write_bytes(b"frozen test fixture")
    fitted = {
        "model_version": "fixture",
        "model_sha256": sha256(model / "pipeline.joblib"),
        "threshold": 0.5,
        "source_commit": "fitted-source",
        "dataset_sha256": split["dataset_sha256"],
        "split_manifest_sha256": sha256(training / "splits/manifest.json"),
    }
    write_json(model / "manifest.json", fitted)
    source = tmp_path / "source.json"
    source.write_text(json.dumps(publisher))
    monkeypatch.setitem(validation.SOURCE, "bytes", source.stat().st_size)
    monkeypatch.setitem(validation.SOURCE, "sha256", sha256(source))
    monkeypatch.setattr(validation.subprocess, "check_output", lambda *a, **k: "validator-source")
    cohort = tmp_path / "cohort"
    manifest = validation.prepare(cohort, model, training, source, nest)
    assert manifest["retained_rows"] == 60
    assert manifest["retained_class_counts"] == {"0": 30, "1": 30}
    assert manifest["frozen_model"] == fitted
    assert not (cohort / "predictions").exists()
    with pytest.raises(ValueError, match="first PhishFuzzer cohort"):
        validation.prepare(cohort, model, training, source, nest)
    rows = validation.read_csv(cohort / "messages.csv")
    scores = {row["text"]: 0.9 if row["label"] == "1" else 0.1 for row in rows}
    classifier = SimpleNamespace(
        manifest=fitted, device="cpu", scores=lambda texts, **kw: [scores[text] for text in texts]
    )
    monkeypatch.setattr(validation, "MessageModel", lambda *a, **k: classifier)
    suite, report = tmp_path / "summary.json", tmp_path / "report.json"
    write_json(
        suite,
        {
            "model_sha256": fitted["model_sha256"],
            "checks": {"old": True},
            "report_sha256": {},
            "notes": [],
        },
    )
    write_json(
        tmp_path / "message/acceptance.json",
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
    )
    reference.write_text("changed")
    with pytest.raises(ValueError, match="protected reference changed"):
        validation.evaluate(cohort, model, training, report, suite)
    assert not report.exists() and not (cohort / "predictions").exists()
    with pytest.raises(ValueError, match="protected reference changed"):
        validation.prepare(tmp_path / "changed", model, training, source, nest)
    assert not (tmp_path / "changed").exists()
    write_csv(reference, old)
    protected = tmp_path / "data/processed/messages.csv"
    write_csv(protected, [dict(old[0], text="Changed valid historical source content")])
    with pytest.raises(ValueError, match="protected reference changed"):
        validation.prepare(tmp_path / "changed", model, training, source, nest)
    assert not (tmp_path / "changed").exists()
    write_csv(protected, old)
    result = validation.evaluate(cohort, model, training, report, suite)
    assert result["confusion_matrix"] == [[30, 0], [0, 30]]
    assert result["group_representatives"]["denominators"]["sample_count"] == 60
    first = (cohort / "predictions/fixture/text.json").read_bytes()
    with pytest.raises(ValueError, match="first PhishFuzzer predictions"):
        validation.evaluate(cohort, model, training, report, suite)
    assert (cohort / "predictions/fixture/text.json").read_bytes() == first
    assert json.loads(suite.read_text())["checks"]["phishfuzzer"] is True
