"""Constrain development false alarms without refitting a frozen message pipeline."""

import argparse
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from message.data import read_csv, write_json
from message.evaluate import metrics
from message.finetune import validated_data
from message.model import MessageModel, sha256
from message.selection import channel, threshold_counts


def precision_at_prevalence(recall, false_positive_rate, prevalence):
    if not 0 < prevalence < 1:
        raise ValueError("Prevalence must be strictly between zero and one")
    true_positive = prevalence * recall
    denominator = true_positive + (1 - prevalence) * false_positive_rate
    return true_positive / denominator if denominator else None


def select(rows, scores, diagnostic, diagnostic_scores, targets, policy):
    scores = np.asarray(scores, dtype=float)
    diagnostic_scores = np.asarray(diagnostic_scores, dtype=float)
    if len(rows) != len(scores) or len(diagnostic) != len(diagnostic_scores):
        raise ValueError("Development rows and scores do not align")
    values = np.r_[scores, diagnostic_scores]
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid development scores")
    limit = policy["development_false_positive_maximum"]
    if not 0 <= limit <= targets["false_positive_rate_maximum"]:
        raise ValueError("Development budget must preserve the agreed false-positive ceiling")
    unique = np.unique(np.r_[0, values, 1])
    thresholds = (unique[:-1] + unique[1:]) / 2
    thresholds = thresholds[(thresholds > 0) & (thresholds < 1)]
    labels = np.asarray([int(row["label"]) for row in rows])
    populations = {"all": np.ones(len(rows), dtype=bool)}
    populations.update(
        {name: np.array([channel(row) == name for row in rows]) for name in ["email", "sms"]}
    )
    for name, prefix in [
        ("reviewed_regional_sms", "pakistan_"),
        ("financial_sms", "fintech_"),
        ("roman_sms", "roman_training"),
        ("notification_examples", "notification_synthetic"),
    ]:
        mask = np.array([row["source"].startswith(prefix) for row in rows])
        if mask.any():
            populations[name] = mask
    valid, weakest_recall = np.ones(len(thresholds), dtype=bool), np.ones(len(thresholds))
    for mask in populations.values():
        precision, recall, fpr, _, both = threshold_counts(labels[mask], scores[mask], thresholds)
        valid &= both & (precision >= targets["precision_minimum"])
        valid &= (recall >= targets["recall_minimum"]) & (fpr <= limit)
        weakest_recall = np.minimum(weakest_recall, recall)
    weak_sources = sorted({row["source"] for row in diagnostic})
    for source in weak_sources:
        selected = np.array([row["source"] == source for row in diagnostic])
        weak = threshold_counts([0] * int(selected.sum()), diagnostic_scores[selected], thresholds)
        valid &= weak[2] <= targets["false_positive_rate_maximum"]
    if len(diagnostic_scores):
        sms = populations["sms"]
        mixed = threshold_counts(
            np.r_[labels[sms], np.zeros(len(diagnostic_scores), dtype=int)],
            np.r_[scores[sms], diagnostic_scores],
            thresholds,
        )
        valid &= mixed[0] >= targets["precision_minimum"]
    overall = threshold_counts(labels, scores, thresholds)
    index = np.lexsort((thresholds, overall[0], overall[1], weakest_recall, valid))[-1]
    threshold = float(thresholds[index])
    report = {
        "targets_met": bool(valid[index]),
        "threshold": threshold,
        "threshold_candidates": len(thresholds),
        "valid_thresholds": int(valid.sum()),
        "worst_population_recall": float(weakest_recall[index]),
        "populations": {},
        "weak_source_diagnostics": {},
        "stress_note": "Assumed frequency scenarios only; actual acceptance uses observed labels.",
    }
    for name, mask in populations.items():
        result = metrics(labels[mask], scores[mask], threshold)
        result["observed_phishing_fraction"] = float(labels[mask].mean()) if mask.any() else None
        result["precision_sensitivity"] = {
            str(p): precision_at_prevalence(
                result["recall"] or 0, result["false_positive_rate"] or 0, p
            )
            for p in policy["stress_prevalences"]
        }
        report["populations"][name] = result
    for source in weak_sources:
        values = diagnostic_scores[[row["source"] == source for row in diagnostic]]
        report["weak_source_diagnostics"][source] = metrics([0] * len(values), values, threshold)
    return threshold, report


def calibrate(base, data, output, policy_path, device="cpu"):
    base, data, output, policy_path = map(Path, [base, data, output, policy_path])
    if output.exists():
        raise ValueError("Preserve the previous calibration result")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit calibration code and policy before scoring development data")
    policy = json.loads(policy_path.read_text())
    targets = json.loads(Path("message/acceptance.json").read_text())
    for prevalence in policy["stress_prevalences"]:
        precision_at_prevalence(1, 0, prevalence)
    fitted = MessageModel(base)
    if (
        fitted.manifest["model_version"] != policy["parent_model_version"]
        or fitted.manifest["model_sha256"] != policy["parent_model_sha256"]
        or policy["model_version"] == fitted.manifest["model_version"]
    ):
        raise ValueError("Calibration policy belongs to another frozen parent")
    manifest, _, development = validated_data(data)
    if fitted.manifest["dataset_sha256"] != manifest["dataset_sha256"] or fitted.manifest[
        "split_manifest_sha256"
    ] != sha256(data / "splits/manifest.json"):
        raise ValueError("Calibration input differs from the frozen parent")
    diagnostic = read_csv(data / "development-conversations.csv")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu or cuda")
    if device == "cuda":
        if not fitted.manifest.get("encoder"):
            raise ValueError("GPU scoring requires the verified encoder")
        import torch

        if not torch.cuda.is_available():
            raise ValueError("GPU calibration requires an available Colab GPU")
        fitted.pipeline.named_steps["tfidf"].configure(base / "encoder", device="cuda")
    rows = development + diagnostic
    scores = np.asarray(fitted.scores([row["text"] for row in rows], length_sorted=True))
    checked, maximum_difference = set(), 0.0
    while True:
        threshold, selection = select(
            development,
            scores[: len(development)],
            diagnostic,
            scores[len(development) :],
            targets,
            policy,
        )
        if device == "cpu" or not selection["targets_met"]:
            break
        near = [
            i
            for i, score in enumerate(scores)
            if abs(score - threshold) <= 0.0002 and i not in checked
        ]
        if not near:
            break
        if len(checked) + len(near) > 512:
            raise ValueError("Too many boundary cases; rerun calibration wholly on CPU")
        fitted.pipeline.named_steps["tfidf"].configure(base / "encoder", device="cpu")
        cpu = np.asarray(fitted.scores([rows[i]["text"] for i in near], length_sorted=True))
        maximum_difference = max(maximum_difference, float(np.max(np.abs(cpu - scores[near]))))
        if maximum_difference > 0.0002:
            raise ValueError("GPU/CPU calibration agreement failed")
        scores[near] = cpu
        checked.update(near)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    provenance = {
        "kind": "development_false_positive_budget",
        "parent_model_version": fitted.manifest["model_version"],
        "parent_model_sha256": fitted.manifest["model_sha256"],
        "parent_fitted_source_commit": fitted.manifest["source_commit"],
        "parent_threshold": fitted.manifest["threshold"],
        "policy": policy,
        "policy_sha256": sha256(policy_path),
        "code_sha256": sha256(Path(__file__)),
        "source_commit": source,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "validation_sha256": manifest["splits"]["validation"]["sha256"],
        "weak_development_sha256": manifest["conversation_development"]["sha256"],
        "pipeline_unchanged": True,
        "scoring_device": device,
        "cpu_boundary_cases": len(checked),
        "gpu_cpu_max_difference": maximum_difference,
        "test_evaluated": False,
        "external_evaluated": False,
        "selection": selection,
    }
    output.mkdir(parents=True)
    write_json(output / "calibration.json", provenance)
    if not selection["targets_met"]:
        return {
            "status": "failed_development_targets",
            "test_evaluated": False,
            "calibration": provenance,
        }
    for name in ["pipeline.joblib", "signature.json", "environment.json"]:
        shutil.copy2(base / name, output / name)
    if fitted.manifest.get("encoder"):
        shutil.copytree(base / "encoder", output / "encoder")
    parent_report = json.loads((base / "metrics.json").read_text())
    report = {
        **{
            key: parent_report[key]
            for key in [
                "selected_class_weight",
                "selected_feature_set",
                "selected_C",
                "weak_negative_training",
                "training_weight_policy",
                "candidate_encoder",
            ]
            if key in parent_report
        },
        "model_version": policy["model_version"],
        "source_commit": source,
        "data": manifest,
        "candidates": [],
        "calibration": provenance,
        "threshold_rule": policy["ranking"],
        "release_status": "pending_internal_evaluation",
        "compute": (
            "Frozen-pipeline development scoring and threshold calibration; no weight fitting"
        ),
    }
    artifact = {
        **fitted.manifest,
        "model_version": policy["model_version"],
        "source_commit": source,
        "threshold": threshold,
        "calibration": provenance,
        "mlflow_run_id": None,
        "evaluation_stage": "pending_internal_evaluation",
    }
    write_json(
        output / "calibration/development-predictions.json",
        [
            {
                "message_id": row["message_id"],
                "label": int(row["label"]),
                "source": row["source"],
                "score": float(score),
            }
            for row, score in zip(rows, scores, strict=True)
        ],
    )
    write_json(output / "fitting.json", report)
    write_json(output / "manifest.json", artifact)
    assert sha256(output / "pipeline.joblib") == fitted.manifest["model_sha256"]
    return {
        "manifest": artifact,
        "test_evaluated": False,
        "release_status": "pending_internal_evaluation",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["base", "data", "output", "policy"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = vars(parser.parse_args())
    args["policy_path"] = args.pop("policy")
    print(json.dumps(calibrate(**args), indent=2))
