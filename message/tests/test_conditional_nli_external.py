import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from message import conditional_nli_external as external
from message.model import sha256


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def test_committed_policy_is_fixed_to_original_model_and_twelve_cohorts():
    policy = external.load_policy()
    assert tuple(item["name"] for item in policy["ordered_cohorts"]) == external.NAMES
    assert policy["fixed_model"]["pipeline_sha256"] == (
        "f999d198ff83aad4d68d8417bdf133145ede892731f9e2d1b19ee3b9d22c658e"
    )
    assert "current_internal" not in external.NAMES
    assert "phishfuzzer" not in external.NAMES
    for path, expected in policy["fixed_source_pointers"].items():
        assert sha256(Path(__file__).parents[2] / path) == expected


def prerequisite_fixture(tmp_path, monkeypatch):
    policy = copy.deepcopy(external.load_policy())
    root = tmp_path / "repo"
    model = root / "model"
    model.mkdir(parents=True)
    (model / "pipeline.joblib").write_bytes(b"synthetic model placeholder")
    fixed, prior = policy["fixed_model"], policy["required_prior_evidence"]
    fixed["pipeline_sha256"] = sha256(model / "pipeline.joblib")
    pretest = {
        "model_sha256": fixed["pipeline_sha256"],
        "threshold": fixed["threshold"],
        "dataset_sha256": fixed["training_data_sha256"],
        "split_manifest_sha256": fixed["split_manifest_sha256"],
        "lock_sha256": fixed["semantic_lock_sha256"],
    }
    save(model / "manifest.json", pretest)
    fixed["pretest_manifest_sha256"] = sha256(model / "manifest.json")
    evidence = {
        "pretest": pretest,
        "binding": {
            "status": "model_bound_unscored_membership",
            "model_sha256": fixed["pipeline_sha256"],
            "threshold": fixed["threshold"],
            "reserved_scored": False,
        },
        "recovery": {
            "status": "fresh_model_recovered_before_internal_scoring",
        },
    }
    paths = {
        "pretest": root / "message/reports/repair-0.25.0-pretest-manifest.json",
        "binding": root / "message/reports/repair-0.25.0-model-bound-reservation.json",
        "internal": root / "message/reports/repair-0.25.0-first-internal.json",
        "recovery": root / "message/reports/repair-0.25.0-fresh-recovery.json",
    }
    for name in ("pretest", "binding", "recovery"):
        save(paths[name], evidence[name])
    prior["model_bound_unscored_reservation_sha256"] = sha256(paths["binding"])
    prior["first_internal_recovery_sha256"] = sha256(paths["recovery"])
    evidence["recovery"]["model_bound_reservation_sha256"] = prior[
        "model_bound_unscored_reservation_sha256"
    ]
    save(paths["recovery"], evidence["recovery"])
    prior["first_internal_recovery_sha256"] = sha256(paths["recovery"])
    evidence["internal"] = {
        "model_bound_reservation_sha256": prior["model_bound_unscored_reservation_sha256"],
        "fresh_recovery_sha256": prior["first_internal_recovery_sha256"],
        "internal_targets_met": True,
        "status": "pending_separate_external_protocol",
        "reserved_scored": False,
        "external_scored": False,
        "populations": {name: {"targets_met": True} for name in ("all", "email", "sms")},
    }
    save(paths["internal"], evidence["internal"])
    prior["first_internal_report_sha256"] = sha256(paths["internal"])
    policy["fixed_source_pointers"] = {"data/source.dvc": ""}
    pointer = root / "data/source.dvc"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("original pointer\n")
    policy["fixed_source_pointers"]["data/source.dvc"] = sha256(pointer)
    monkeypatch.setattr(external, "load_policy", lambda: policy)
    return root, model, policy, paths


def test_external_requires_exact_first_pass_binding_and_original_pointers(tmp_path, monkeypatch):
    root, model, policy, paths = prerequisite_fixture(tmp_path, monkeypatch)
    assert external.verify_prerequisites(root, model) == policy
    monkeypatch.setattr(
        external,
        "MessageModel",
        lambda *args, **kwargs: SimpleNamespace(
            manifest={"model_sha256": policy["fixed_model"]["pipeline_sha256"]}
        ),
    )
    assert (
        external.load_frozen_model(root, model).manifest["model_sha256"]
        == policy["fixed_model"]["pipeline_sha256"]
    )
    (root / "data/source.dvc").write_text("changed\n")
    with pytest.raises(ValueError, match="pointer changed"):
        external.verify_prerequisites(root, model)
    (root / "data/source.dvc").write_text("original pointer\n")
    first = json.loads(paths["internal"].read_text())
    first["internal_targets_met"] = False
    save(paths["internal"], first)
    policy["required_prior_evidence"]["first_internal_report_sha256"] = sha256(paths["internal"])
    with pytest.raises(ValueError, match="prerequisites"):
        external.verify_prerequisites(root, model)


def test_gate_denominators_and_negative_only_semantics():
    gate = external.load_policy()["gate_policy"]
    passing = {
        "precision": 1.0,
        "recall": 1.0,
        "false_positive_rate": 0.0,
        "denominators": {"precision": 1, "recall": 1, "false_positive_rate": 1},
    }
    assert external._passes(passing, gate)
    for key in passing["denominators"]:
        changed = copy.deepcopy(passing)
        changed["denominators"][key] = 0
        assert not external._passes(changed, gate)
    negative = copy.deepcopy(passing)
    negative["precision"] = negative["recall"] = None
    negative["denominators"]["precision"] = 0
    negative["denominators"]["recall"] = 0
    assert external._passes(negative, gate, negative_only=True)
    negative["denominators"]["false_positive_rate"] = 0
    assert not external._passes(negative, gate, negative_only=True)


def test_original_cohort_manifest_and_messages_must_match(tmp_path):
    policy = external.load_policy()
    cohort = copy.deepcopy(policy["ordered_cohorts"][7])
    cohort["path"] = "data/synthetic"
    source = tmp_path / cohort["path"]
    source.mkdir(parents=True)
    messages = source / "messages.csv"
    messages.write_text(
        "message_id,text,label,source,group_id\na,safe,0,source,g1\nb,fraud,1,source,g2\n"
    )
    save(source / "manifest.json", {"messages_sha256": sha256(messages)})
    cohort["manifest_sha256"] = sha256(source / "manifest.json")
    cohort["messages_sha256"] = sha256(messages)
    assert external.verify_cohort_source(tmp_path, cohort)[0] == messages
    messages.write_text(messages.read_text().replace("safe", "changed"))
    with pytest.raises(ValueError, match="messages changed"):
        external.verify_cohort_source(tmp_path, cohort)
    messages.write_text(messages.read_text().replace("changed", "safe"))
    (source / "manifest.json").write_text("{}\n")
    with pytest.raises(ValueError, match="manifest changed"):
        external.verify_cohort_source(tmp_path, cohort)


def test_group_representatives_and_malawi_source_gates():
    gate = external.load_policy()["gate_policy"]
    rows = [
        {"message_id": "b", "group_id": "g1", "label": "0", "source": "malawi_human"},
        {"message_id": "a", "group_id": "g1", "label": "0", "source": "malawi_human"},
        {"message_id": "c", "group_id": "g2", "label": "1", "source": "malawi_human"},
        {"message_id": "d", "group_id": "g3", "label": "0", "source": "malawi_telco"},
    ]
    representatives, scores = external._group_representatives(rows, [0.1, 0.2, 0.9, 0.1])
    assert [row["message_id"] for row in representatives] == ["a", "c", "d"]
    assert scores == [0.2, 0.9, 0.1]
    cohort = {
        "name": "malawi",
        "kind": "text_with_source_subsets",
        "gates": ["all", "malawi_human", "malawi_telco_legitimate_fpr_only"],
    }
    populations = external._text_populations(rows, [0.1, 0.2, 0.9, 0.1], cohort, gate, 0.5)
    assert set(populations) == set(cohort["gates"])
    assert all(part["targets_met"] for part in populations.values())
    rows[-1]["source"] = "missing_telco"
    populations = external._text_populations(rows, [0.1, 0.2, 0.9, 0.1], cohort, gate, 0.5)
    assert populations["malawi_telco_legitimate_fpr_only"]["targets_met"] is False


def test_one_cohort_scores_once_and_keeps_text_out_of_report(tmp_path, monkeypatch):
    policy = copy.deepcopy(external.load_policy())
    policy["ordered_cohorts"][0] = {
        "name": "financial",
        "kind": "text",
        "path": "data/synthetic.csv",
        "gates": ["all"],
    }
    source = tmp_path / "data/synthetic.csv"
    source.parent.mkdir()
    source.write_text(
        "message_id,text,label,source,group_id\n"
        "a,private safe text,0,fixture,g1\n"
        "b,private fraud text,1,fixture,g2\n"
    )
    policy["ordered_cohorts"][0]["input_sha256"] = sha256(source)
    monkeypatch.setattr(external, "load_policy", lambda: policy)
    calls = []

    def score(texts, **kwargs):
        calls.append(texts)
        return [0.1, 0.9]

    model = SimpleNamespace(
        device="cpu",
        manifest={
            "model_sha256": policy["fixed_model"]["pipeline_sha256"],
            "threshold": policy["fixed_model"]["threshold"],
        },
        scores=score,
    )
    out = tmp_path / "out"
    report = external.score_first_cohort(tmp_path, model, "financial", out)
    assert report["all_fixed_targets_met"] is True
    assert len(calls) == 1
    assert "private safe text" not in (out / "financial.json").read_text()
    before = (out / "financial.json").read_bytes()
    with pytest.raises(ValueError, match="first external score"):
        external.score_first_cohort(tmp_path, model, "financial", out)
    assert len(calls) == 1
    assert (out / "financial.json").read_bytes() == before
    with pytest.raises(ValueError, match="order changed"):
        external.score_first_cohort(tmp_path, model, "sms", out)


def test_started_marker_survives_indeterminate_inference(tmp_path, monkeypatch):
    policy = copy.deepcopy(external.load_policy())
    policy["ordered_cohorts"][0] = {
        "name": "financial",
        "kind": "text",
        "path": "data/synthetic.csv",
        "gates": ["all"],
    }
    source = tmp_path / "data/synthetic.csv"
    source.parent.mkdir()
    source.write_text("message_id,text,label,source,group_id\na,safe,0,x,g1\nb,fraud,1,x,g2\n")
    policy["ordered_cohorts"][0]["input_sha256"] = sha256(source)
    monkeypatch.setattr(external, "load_policy", lambda: policy)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted inference")

    model = SimpleNamespace(
        device="cpu",
        manifest={
            "model_sha256": policy["fixed_model"]["pipeline_sha256"],
            "threshold": policy["fixed_model"]["threshold"],
        },
        scores=fail,
    )
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="interrupted"):
        external.score_first_cohort(tmp_path, model, "financial", out)
    assert (out / "financial.started.json").is_file()
    assert not (out / "financial.json").exists()
    with pytest.raises(ValueError, match="indeterminate"):
        external.score_first_cohort(tmp_path, model, "financial", out)


def test_controlled_ocr_empty_text_fails_without_exposing_image_content(tmp_path, monkeypatch):
    from message import images

    source = tmp_path / "images"
    source.mkdir()
    (source / "one.png").write_bytes(b"synthetic image")
    save(source / "screenshots.json", [{"path": "one.png", "label": 1}])
    monkeypatch.setattr(images, "decode_image", lambda raw: raw)
    ocr = SimpleNamespace(extract=lambda raw: [])
    model = SimpleNamespace(score=lambda text: SimpleNamespace(score=0.9))
    result = external._controlled_ocr(
        source, model, 0.5, external.load_policy()["gate_policy"], ocr
    )
    assert result["empty_ocr"] == 1
    assert result["targets_met"] is False
    assert "synthetic image" not in json.dumps(result)


def test_summary_requires_all_original_reports_and_preserves_first_bytes(tmp_path):
    policy = external.load_policy()
    output = tmp_path / "reports"
    output.mkdir()
    with pytest.raises(ValueError, match="Missing first"):
        external.summarize_first_cohorts(output, tmp_path / "summary.json")
    for cohort in policy["ordered_cohorts"]:
        name = cohort["name"]
        save(
            output / f"{name}.json",
            {
                "status": "first_external_cohort_complete",
                "cohort": name,
                "model_sha256": policy["fixed_model"]["pipeline_sha256"],
                "threshold": policy["fixed_model"]["threshold"],
                "external_policy_sha256": external.POLICY_SHA256,
                "reserved_scored": False,
                "populations": {
                    part: {"targets_met": name != "email"}
                    for part in external._expected_populations(cohort)
                },
                "all_fixed_targets_met": name != "email",
            },
        )
    result = external.summarize_first_cohorts(output, tmp_path / "summary.json")
    assert result["status"] == "failed_external_targets_reserved_blocked"
    before = (tmp_path / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="first .25 external summary"):
        external.summarize_first_cohorts(output, tmp_path / "summary.json")
    assert (tmp_path / "summary.json").read_bytes() == before
