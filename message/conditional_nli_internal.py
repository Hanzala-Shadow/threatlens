"""Bound .25 reservation, fresh recovery, and first internal score only."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from message.data import read_csv
from message.evaluate import metrics
from message.model import MessageModel, sha256
from message.selection import channel

POLICY_PATH = Path(__file__).with_name("conditional_nli_internal_policy.json")
POLICY_SHA256 = "83946f519c9c3aaf309a71c29e1a6cec9ea705e4dd970e1df4df81f7f01613c0"


def load_policy():
    if sha256(POLICY_PATH) != POLICY_SHA256:
        raise ValueError("Committed .25 internal protocol changed")
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy["version"] != "message-0.25.0"
        or policy["stage"] != "model_bound_reservation_fresh_recovery_and_first_internal_test"
        or policy["internal_gate"]["cohorts"] != ["all", "email", "sms"]
        or policy["fixed_model"]["evaluation_stage"] != "pending_internal_evaluation"
    ):
        raise ValueError("Unexpected .25 internal protocol")
    return policy


def write_first(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_pretest(path, policy):
    path = Path(path)
    fixed, inputs = policy["fixed_model"], policy["fixed_inputs"]
    if sha256(path) != fixed["first_pretest_manifest_sha256"]:
        raise ValueError("First .25 pretest manifest changed")
    pretest = json.loads(path.read_text())
    for key, expected in [
        ("model_version", policy["version"]),
        ("source_commit", fixed["fitting_source_commit"]),
        ("experiment_protocol_sha256", fixed["training_policy_sha256"]),
        ("model_sha256", fixed["pipeline_sha256"]),
        ("threshold", fixed["threshold"]),
        ("evaluation_stage", fixed["evaluation_stage"]),
        ("dataset_sha256", inputs["dataset_sha256"]),
        ("split_manifest_sha256", inputs["split_manifest_sha256"]),
        ("lock_sha256", inputs["dependency_lock_sha256"]),
    ]:
        if pretest.get(key) != expected:
            raise ValueError("First .25 model binding changed: " + key)
    original = pretest["input_snapshot"]["original_reserved_exclusion_evidence"]
    if set(original) != {"data/phishfuzzer-external-0.17.0"}:
        raise ValueError("Original reserved exclusion membership changed")
    for key, expected in [
        ("manifest_sha256", inputs["original_reserved_manifest_sha256"]),
        ("messages_sha256", inputs["original_reserved_messages_sha256"]),
        ("lineage_sha256", inputs["original_reserved_lineage_sha256"]),
        ("dataset_sha256", inputs["dataset_sha256"]),
        ("split_manifest_sha256", inputs["split_manifest_sha256"]),
    ]:
        if original["data/phishfuzzer-external-0.17.0"].get(key) != expected:
            raise ValueError("Original reserved exclusion changed: " + key)
    return pretest


def bind_reserved(pretest_path, cohort_dir, references_root, output):
    """Read the original cohort once, verify all protected references, emit hashes only."""
    if Path(output).exists():
        raise ValueError("Preserve the first .25 model-bound reservation")
    policy = load_policy()
    pretest = verify_pretest(pretest_path, policy)
    cohort_dir, references_root = Path(cohort_dir), Path(references_root)
    inputs = policy["fixed_inputs"]
    manifest_path = cohort_dir / "manifest.json"
    if (
        sha256(manifest_path) != inputs["original_reserved_manifest_sha256"]
        or sha256(cohort_dir / "messages.csv") != inputs["original_reserved_messages_sha256"]
        or sha256(cohort_dir / "source-records.json") != inputs["original_reserved_lineage_sha256"]
        or any(cohort_dir.glob("predictions*"))
    ):
        raise ValueError("Original reserved cohort changed or was scored")
    manifest = json.loads(manifest_path.read_text())
    frozen = manifest["frozen_model"]
    if (
        manifest["retained_rows"] != inputs["original_reserved_rows"]
        or manifest["messages_sha256"] != inputs["original_reserved_messages_sha256"]
        or manifest["lineage_sha256"] != inputs["original_reserved_lineage_sha256"]
        or frozen["dataset_sha256"] != inputs["dataset_sha256"]
        or frozen["split_manifest_sha256"] != inputs["split_manifest_sha256"]
        or manifest["preprocessing_sha256"] != pretest["frozen_code"]["intent_features.py"]
        or manifest["quarantine_code_sha256"] != sha256(Path(__file__).with_name("intent_data.py"))
        or not manifest["references"]
    ):
        raise ValueError("Original reserved provenance or exclusion changed")
    for name, expected in manifest["references"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid protected reference path")
        path = references_root / relative
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError("Original protected reference changed: " + name)
    rows = read_csv(cohort_dir / "messages.csv")
    if (
        len(rows) != inputs["original_reserved_rows"]
        or Counter(row["label"] for row in rows) != manifest["retained_class_counts"]
        or len({row["message_id"] for row in rows}) != len(rows)
    ):
        raise ValueError("Original reserved row membership changed")
    result = {
        "status": "model_bound_unscored_membership",
        "model_version": policy["version"],
        "model_sha256": pretest["model_sha256"],
        "threshold": pretest["threshold"],
        "pretest_manifest_sha256": sha256(pretest_path),
        "internal_policy_sha256": POLICY_SHA256,
        "original_cohort_manifest_sha256": sha256(manifest_path),
        "original_cohort_pointer_sha256": inputs["original_reserved_pointer_sha256"],
        "original_cohort_directory_md5": inputs["original_reserved_directory_md5"],
        "original_messages_sha256": inputs["original_reserved_messages_sha256"],
        "original_lineage_sha256": inputs["original_reserved_lineage_sha256"],
        "retained_rows": len(rows),
        "protected_references": len(manifest["references"]),
        "protected_references_sha256": hashlib.sha256(
            json.dumps(manifest["references"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "dataset_sha256": inputs["dataset_sha256"],
        "split_manifest_sha256": inputs["split_manifest_sha256"],
        "reserved_scored": False,
        "internal_scored": False,
        "role": "Exact original reserved membership bound to .25; no predictions or acceptance.",
    }
    write_first(output, result)
    return result


def inspect_empty_cache(root):
    """Record an actually empty DVC cache before a new pull."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Fresh DVC cache root cannot be a symlink")
    files = [p for p in root.rglob("*") if p.is_file() or p.is_symlink()] if root.exists() else []
    if files:
        raise ValueError("Fresh DVC cache was not empty")
    return {"empty_dvc_cache_before_pull": True, "cache_files_before_pull": 0}


def verify_recovered_model(model_dir, pretest_path, binding_path, split_manifest_path, empty):
    """Check the pull and first model binding before loading trusted pickle bytes."""
    policy = load_policy()
    pretest = verify_pretest(pretest_path, policy)
    fixed, inputs = policy["fixed_model"], policy["fixed_inputs"]
    if empty != {"empty_dvc_cache_before_pull": True, "cache_files_before_pull": 0}:
        raise ValueError("Missing observed empty-cache proof")
    binding = json.loads(Path(binding_path).read_text())
    if (
        binding.get("status") != "model_bound_unscored_membership"
        or binding.get("model_sha256") != fixed["pipeline_sha256"]
        or binding.get("threshold") != fixed["threshold"]
        or binding.get("pretest_manifest_sha256") != fixed["first_pretest_manifest_sha256"]
        or binding.get("internal_policy_sha256") != POLICY_SHA256
        or binding.get("original_messages_sha256") != inputs["original_reserved_messages_sha256"]
        or binding.get("original_lineage_sha256") != inputs["original_reserved_lineage_sha256"]
        or binding.get("original_cohort_manifest_sha256")
        != inputs["original_reserved_manifest_sha256"]
        or binding.get("original_cohort_pointer_sha256")
        != inputs["original_reserved_pointer_sha256"]
        or binding.get("original_cohort_directory_md5") != inputs["original_reserved_directory_md5"]
        or binding.get("retained_rows") != inputs["original_reserved_rows"]
        or binding.get("dataset_sha256") != inputs["dataset_sha256"]
        or binding.get("split_manifest_sha256") != inputs["split_manifest_sha256"]
        or binding.get("reserved_scored") is not False
        or binding.get("internal_scored") is not False
    ):
        raise ValueError(".25 reserved membership is not bound to this model")
    model_dir = Path(model_dir)
    if (
        (model_dir / "pipeline.joblib").is_symlink()
        or sha256(model_dir / "pipeline.joblib") != fixed["pipeline_sha256"]
        or sha256(model_dir / "manifest.json") != fixed["first_pretest_manifest_sha256"]
        or sha256(split_manifest_path) != inputs["split_manifest_sha256"]
    ):
        raise ValueError("Recovered .25 model or split changed")
    split = json.loads(Path(split_manifest_path).read_text())
    if (
        split["dataset_sha256"] != inputs["dataset_sha256"]
        or split["splits"]["test"]["sha256"] != inputs["internal_test_sha256"]
        or split["splits"]["test"]["groups"] != inputs["internal_test_groups"]
    ):
        raise ValueError("Recovered internal split changed")
    model = MessageModel(model_dir, allow_pending_internal=True, device="cpu")
    if model.manifest != pretest:
        raise ValueError("Recovered manifest differs from the first pretest manifest")
    return model, {
        **empty,
        "status": "fresh_model_recovered_before_internal_scoring",
        "model_sha256": fixed["pipeline_sha256"],
        "model_manifest_sha256": fixed["first_pretest_manifest_sha256"],
        "model_bound_reservation_sha256": sha256(binding_path),
        "split_manifest_sha256": inputs["split_manifest_sha256"],
        "internal_test_sha256": inputs["internal_test_sha256"],
        "accuracy_inference_performed": False,
        "reserved_scored": False,
    }


def _passes(report, targets):
    denominators = report["denominators"]
    return bool(
        all(denominators[name] > 0 for name in ("precision", "recall", "false_positive_rate"))
        and report["precision"] >= targets["precision_minimum"]
        and report["recall"] >= targets["recall_minimum"]
        and report["false_positive_rate"] <= targets["legitimate_false_positive_rate_maximum"]
    )


def score_first_internal(model, test_path, binding_path, recovery_path, output):
    """One original group-held-out score, with aggregate-only durable output."""
    policy = load_policy()
    fixed, inputs = policy["fixed_model"], policy["fixed_inputs"]
    if Path(output).exists():
        raise ValueError("Preserve the first .25 internal report")
    recovery = json.loads(Path(recovery_path).read_text())
    if (
        recovery.get("status") != "fresh_model_recovered_before_internal_scoring"
        or recovery.get("model_sha256") != fixed["pipeline_sha256"]
        or recovery.get("model_bound_reservation_sha256") != sha256(binding_path)
        or recovery.get("accuracy_inference_performed") is not False
        or recovery.get("reserved_scored") is not False
        or model.device != "cpu"
        or model.manifest["model_sha256"] != fixed["pipeline_sha256"]
        or model.manifest["threshold"] != fixed["threshold"]
    ):
        raise ValueError(".25 first internal prerequisites not met")
    if sha256(test_path) != inputs["internal_test_sha256"]:
        raise ValueError("Original internal test changed")
    rows = read_csv(test_path)
    if (
        len(rows) != inputs["internal_test_rows"]
        or len({row["group_id"] for row in rows}) != inputs["internal_test_groups"]
        or Counter(row["label"] for row in rows) != inputs["internal_test_class_counts"]
        or len({row["message_id"] for row in rows}) != len(rows)
        or {channel(row) for row in rows} != {"email", "sms"}
    ):
        raise ValueError("Original internal membership changed")
    scores = model.scores([row["text"] for row in rows])
    populations = {}
    for name in policy["internal_gate"]["cohorts"]:
        pairs = [
            (int(row["label"]), score)
            for row, score in zip(rows, scores, strict=True)
            if name == "all" or channel(row) == name
        ]
        result = metrics(
            [label for label, _ in pairs],
            [score for _, score in pairs],
            fixed["threshold"],
        )
        populations[name] = {**result, "targets_met": _passes(result, policy["internal_gate"])}
    passed = all(part["targets_met"] for part in populations.values())
    result = {
        "model_version": policy["version"],
        "model_sha256": fixed["pipeline_sha256"],
        "threshold": fixed["threshold"],
        "internal_policy_sha256": POLICY_SHA256,
        "model_bound_reservation_sha256": sha256(binding_path),
        "fresh_recovery_sha256": sha256(recovery_path),
        "original_internal_test_sha256": inputs["internal_test_sha256"],
        "populations": populations,
        "internal_targets_met": passed,
        "status": "pending_separate_external_protocol" if passed else "failed_internal_targets",
        "reserved_scored": False,
        "external_scored": False,
        "model_run_created": False,
        "release_accepted": False,
        "limitations": [
            "Original group-held-out internal set, not independent human acceptance.",
            "Publisher labels and development sources do not establish genuine-device performance.",
        ],
    }
    write_first(output, result)
    return result
