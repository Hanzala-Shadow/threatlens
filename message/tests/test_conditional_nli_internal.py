import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from message import conditional_nli_internal as internal
from message.model import sha256


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def test_committed_policy_binds_original_first_model():
    policy = internal.load_policy()
    pretest = Path(__file__).parents[1] / "reports/repair-0.25.0-pretest-manifest.json"
    assert (
        internal.verify_pretest(pretest, policy)["model_sha256"]
        == policy["fixed_model"]["pipeline_sha256"]
    )
    assert policy["internal_gate"]["cohorts"] == ["all", "email", "sms"]


def test_pretest_tampering_and_nonempty_recovery_cache_are_rejected(tmp_path):
    pretest = tmp_path / "pretest.json"
    pretest.write_text("{}")
    with pytest.raises(ValueError, match="pretest manifest changed"):
        internal.verify_pretest(pretest, internal.load_policy())
    cache = tmp_path / "cache"
    assert internal.inspect_empty_cache(cache)["cache_files_before_pull"] == 0
    cache.mkdir()
    (cache / "object").write_bytes(b"old cache object")
    with pytest.raises(ValueError, match="not empty"):
        internal.inspect_empty_cache(cache)


def test_model_bound_reservation_validates_membership_and_first_bytes(tmp_path, monkeypatch):
    policy = copy.deepcopy(internal.load_policy())
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    reference_root = tmp_path / "references"
    protected = reference_root / "data/original.csv"
    protected.parent.mkdir(parents=True)
    protected.write_text("protected")
    messages = cohort / "messages.csv"
    messages.write_text(
        "message_id,text,label,source,group_id\n"
        "a,authored sample,0,fixture,g1\n"
        "b,another sample,1,fixture,g2\n"
    )
    (cohort / "source-records.json").write_text("{}\n")
    frozen_code = {"intent_features.py": "fixture-preprocessing"}
    pretest = {"model_sha256": "fixture-pipeline", "threshold": 0.7, "frozen_code": frozen_code}
    manifest = {
        "retained_rows": 2,
        "retained_class_counts": {"0": 1, "1": 1},
        "messages_sha256": sha256(messages),
        "lineage_sha256": sha256(cohort / "source-records.json"),
        "frozen_model": {
            "dataset_sha256": policy["fixed_inputs"]["dataset_sha256"],
            "split_manifest_sha256": policy["fixed_inputs"]["split_manifest_sha256"],
        },
        "preprocessing_sha256": "fixture-preprocessing",
        "quarantine_code_sha256": sha256(Path(internal.__file__).with_name("intent_data.py")),
        "references": {"data/original.csv": sha256(protected)},
    }
    save(cohort / "manifest.json", manifest)
    policy["fixed_inputs"].update(
        original_reserved_rows=2,
        original_reserved_manifest_sha256=sha256(cohort / "manifest.json"),
        original_reserved_messages_sha256=sha256(messages),
        original_reserved_lineage_sha256=sha256(cohort / "source-records.json"),
    )
    monkeypatch.setattr(internal, "load_policy", lambda: policy)
    monkeypatch.setattr(internal, "verify_pretest", lambda *args: pretest)
    pretest_path = tmp_path / "pretest.json"
    pretest_path.write_text("fixture")
    output = tmp_path / "membership.json"
    result = internal.bind_reserved(pretest_path, cohort, reference_root, output)
    assert result["model_sha256"] == "fixture-pipeline"
    assert result["reserved_scored"] is False
    assert "authored sample" not in output.read_text()
    before = output.read_bytes()
    with pytest.raises(ValueError, match="first .25 model-bound reservation"):
        internal.bind_reserved(pretest_path, cohort, reference_root, output)
    assert output.read_bytes() == before
    protected.write_text("altered")
    with pytest.raises(ValueError, match="protected reference changed"):
        internal.bind_reserved(pretest_path, cohort, reference_root, tmp_path / "second.json")


def test_internal_gate_zero_denominators_fail():
    policy = internal.load_policy()["internal_gate"]
    passing = {
        "precision": 1.0,
        "recall": 1.0,
        "false_positive_rate": 0.0,
        "denominators": {"precision": 2, "recall": 2, "false_positive_rate": 3},
    }
    assert internal._passes(passing, policy)
    for name in passing["denominators"]:
        changed = copy.deepcopy(passing)
        changed["denominators"][name] = 0
        assert not internal._passes(changed, policy)


def test_recovery_requires_empty_cache_exact_model_and_first_split(tmp_path, monkeypatch):
    policy = copy.deepcopy(internal.load_policy())
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "pipeline.joblib").write_bytes(b"synthetic classifier placeholder")
    pretest = {"model_sha256": sha256(model_dir / "pipeline.joblib")}
    save(model_dir / "manifest.json", pretest)
    policy["fixed_model"]["pipeline_sha256"] = pretest["model_sha256"]
    policy["fixed_model"]["first_pretest_manifest_sha256"] = sha256(model_dir / "manifest.json")
    policy["fixed_inputs"]["internal_test_sha256"] = "synthetic-test-sha"
    policy["fixed_inputs"]["internal_test_groups"] = 2
    split = tmp_path / "split.json"
    save(
        split,
        {
            "dataset_sha256": policy["fixed_inputs"]["dataset_sha256"],
            "splits": {
                "test": {
                    "sha256": policy["fixed_inputs"]["internal_test_sha256"],
                    "groups": 2,
                }
            },
        },
    )
    policy["fixed_inputs"]["split_manifest_sha256"] = sha256(split)
    binding = tmp_path / "binding.json"
    save(
        binding,
        {
            "status": "model_bound_unscored_membership",
            "model_sha256": pretest["model_sha256"],
            "threshold": policy["fixed_model"]["threshold"],
            "pretest_manifest_sha256": policy["fixed_model"]["first_pretest_manifest_sha256"],
            "internal_policy_sha256": internal.POLICY_SHA256,
            "original_cohort_manifest_sha256": policy["fixed_inputs"][
                "original_reserved_manifest_sha256"
            ],
            "original_cohort_pointer_sha256": policy["fixed_inputs"][
                "original_reserved_pointer_sha256"
            ],
            "original_cohort_directory_md5": policy["fixed_inputs"][
                "original_reserved_directory_md5"
            ],
            "original_messages_sha256": policy["fixed_inputs"]["original_reserved_messages_sha256"],
            "original_lineage_sha256": policy["fixed_inputs"]["original_reserved_lineage_sha256"],
            "retained_rows": policy["fixed_inputs"]["original_reserved_rows"],
            "dataset_sha256": policy["fixed_inputs"]["dataset_sha256"],
            "split_manifest_sha256": policy["fixed_inputs"]["split_manifest_sha256"],
            "reserved_scored": False,
            "internal_scored": False,
        },
    )
    monkeypatch.setattr(internal, "load_policy", lambda: policy)
    monkeypatch.setattr(internal, "verify_pretest", lambda *args: pretest)
    monkeypatch.setattr(
        internal,
        "MessageModel",
        lambda *args, **kwargs: SimpleNamespace(manifest=pretest),
    )
    empty = {"empty_dvc_cache_before_pull": True, "cache_files_before_pull": 0}
    model, proof = internal.verify_recovered_model(
        model_dir, model_dir / "manifest.json", binding, split, empty
    )
    assert model.manifest == pretest
    assert proof["accuracy_inference_performed"] is False
    with pytest.raises(ValueError, match="empty-cache"):
        internal.verify_recovered_model(
            model_dir, model_dir / "manifest.json", binding, split, {"cache_files_before_pull": 1}
        )
    (model_dir / "pipeline.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Recovered .25 model"):
        internal.verify_recovered_model(
            model_dir, model_dir / "manifest.json", binding, split, empty
        )


@pytest.mark.parametrize("email_scores,expected", [([0.1, 0.9], True), ([0.9, 0.1], False)])
def test_first_internal_report_is_aggregate_only_and_never_rewritten(
    tmp_path, monkeypatch, email_scores, expected
):
    policy = copy.deepcopy(internal.load_policy())
    policy["fixed_inputs"].update(
        internal_test_rows=4,
        internal_test_groups=4,
        internal_test_class_counts={"0": 2, "1": 2},
    )
    test = tmp_path / "test.csv"
    test.write_text(
        "message_id,text,label,source,group_id\n"
        "a,private email ordinary,0,enron_legitimate,g1\n"
        "b,private email phish,1,nazario_phishing,g2\n"
        "c,private sms ordinary,0,pakistan_normal,g3\n"
        "d,private sms phish,1,pakistan_fraud,g4\n"
    )
    policy["fixed_inputs"]["internal_test_sha256"] = sha256(test)
    binding = tmp_path / "membership.json"
    save(binding, {"reserved_scored": False})
    recovery = tmp_path / "recovery.json"
    save(
        recovery,
        {
            "status": "fresh_model_recovered_before_internal_scoring",
            "model_sha256": policy["fixed_model"]["pipeline_sha256"],
            "model_bound_reservation_sha256": sha256(binding),
            "accuracy_inference_performed": False,
            "reserved_scored": False,
        },
    )
    model = SimpleNamespace(
        device="cpu",
        manifest={
            "model_sha256": policy["fixed_model"]["pipeline_sha256"],
            "threshold": policy["fixed_model"]["threshold"],
        },
        scores=lambda texts: [*email_scores, 0.1, 0.9],
    )
    monkeypatch.setattr(internal, "load_policy", lambda: policy)
    output = tmp_path / "first.json"
    report = internal.score_first_internal(model, test, binding, recovery, output)
    assert report["internal_targets_met"] is expected
    assert report["populations"]["all"]["denominators"]["sample_count"] == 4
    assert "private email" not in output.read_text()
    original = output.read_bytes()
    with pytest.raises(ValueError, match="first .25 internal report"):
        internal.score_first_internal(model, test, binding, recovery, output)
    assert output.read_bytes() == original
