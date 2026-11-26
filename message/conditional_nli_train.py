"""Single-candidate .25 CPU TRAIN/DEV fitting without held-out data access."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from message import channel_stability, conditional_nli, multiview_train
from message.evaluate import metrics

ROOT = Path(__file__).resolve().parent.parent
FILES = multiview_train.FILES


def write_original(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def runtime(policy):
    if ROOT.parent != Path("/content") or not ROOT.name.startswith("threatlens25-"):
        raise ValueError("Use a fresh isolated .25 cloud workspace")
    if platform.python_version() != policy["python_version"]:
        raise ValueError("Pinned .25 Python required")
    lock = ROOT / policy["dependency_lock"]["path"]
    if conditional_nli.digest(lock) != policy["dependency_lock"]["sha256"]:
        raise ValueError("Pinned .25 dependency lock changed")
    versions = {}
    for line in lock.read_text().splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != expected:
            raise ValueError("Pinned .25 dependency changed: " + name)
        versions[name] = actual
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, check=True)
    return {
        "python": platform.python_version(),
        "versions": versions,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }


def load_inputs(data, cache, encoder, policy):
    """Reuse the frozen .24 identity checker for the same three allowed populations."""
    motivation = {
        name: entry
        for name, entry in policy["motivation"].items()
        if isinstance(entry, dict) and {"path", "sha256"} <= set(entry)
    }
    if set(motivation) != {"training_family_transfer", "development_control"}:
        raise ValueError("Missing original TRAIN/DEV motivation bindings")
    return multiview_train.load_inputs(data, cache, encoder, {**policy, "motivation": motivation})


def fit_candidate(rows, matrices, weights, targets):
    classifier = conditional_nli.ConditionalNliClassifier().fit(
        matrices["train"], [int(row["label"]) for row in rows["train"]], weights
    )
    scores = classifier.predict_proba(matrices["validation"])[:, 1]
    weak_scores = classifier.predict_proba(matrices["weak"])[:, 1]
    threshold, selection = channel_stability.select(
        rows["validation"],
        scores,
        targets,
        weak_scores,
        [row["source"] for row in rows["weak"]],
        midpoints=True,
    )
    result = metrics([int(row["label"]) for row in rows["validation"]], scores, threshold)
    candidate = {
        "configuration": classifier.configuration(),
        "threshold": threshold,
        "fit_evidence": classifier.fit_evidence_,
        "validation": result,
        **selection,
    }
    print(json.dumps({"completed_candidate": candidate}, allow_nan=False), flush=True)
    return classifier, candidate


def train(data, cache, encoder, output):
    data, cache, encoder, output = map(Path, (data, cache, encoder, output))
    if output.exists():
        raise ValueError("Preserve the first .25 fitting attempt and output")
    policy = conditional_nli.load_policy()
    observed_runtime = runtime(policy)
    manifest, rows, cached, provider = load_inputs(data, cache, encoder, policy)
    weights = multiview_train.confidence_weights(
        rows["train"], policy["input_snapshot"]["original_confidence_weight_policy"]
    )
    if weights.sum() != policy["input_snapshot"]["original_total_weight"]:
        raise ValueError("Original TRAIN confidence mass changed")
    output.mkdir(parents=True)
    features, matrices = multiview_train.feature_matrices(rows, cached, encoder)
    targets = json.loads(Path(__file__).with_name("acceptance.json").read_text())
    classifier, candidate = fit_candidate(rows, matrices, weights, targets)
    control = policy["motivation"]["development_control"]["fixed_control_worst_channel_f1"]
    passes = bool(candidate["targets_met"] and candidate["channel_stability"]["targets_met"])
    status = (
        "pending_internal_evaluation"
        if passes and candidate["worst_channel_f1"] > control
        else "failed_development_targets"
        if not passes
        else "failed_fixed_control_comparison"
    )
    binding = {
        "model_version": conditional_nli.VERSION,
        "classifier_family": conditional_nli.FAMILY,
        "training_objective_experiment": conditional_nli.EXPERIMENT,
        "experiment_protocol_sha256": conditional_nli.POLICY_SHA256,
        "conditional_code": conditional_nli.code_bindings(),
        "frozen_code": policy["frozen_code"],
        "input_snapshot": policy["input_snapshot"],
        "input_snapshot_sha256": conditional_nli.canonical_sha256(policy["input_snapshot"]),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": policy["input_snapshot"]["split_manifest_sha256"],
        "lock_sha256": policy["dependency_lock"]["sha256"],
        "source_commit": observed_runtime["source_commit"],
        "fitting_device": "cpu",
        "conditional_parameters": classifier.configuration(),
        "fit_evidence": classifier.fit_evidence_,
        "fit_evidence_sha256": conditional_nli.canonical_sha256(classifier.fit_evidence_),
        "channel_stability": candidate["channel_stability"],
        "development_targets_met": passes,
        "worst_channel_f1": candidate["worst_channel_f1"],
        "evaluation_stage": status,
    }
    report = {
        **binding,
        "runtime": observed_runtime,
        "candidate": candidate,
        "fixed_control_worst_channel_f1": control,
        "status": status,
        "data": manifest,
        "candidate_encoder": provider,
        "test_evaluated": False,
        "external_evaluated": False,
        "provider_feature_calls": 0,
        "classifier_fits": 1,
        "dataset_csv_reads": {name: 1 for name in FILES},
        "held_out_csv_reads": 0,
        "accuracy_evaluations": {"development": 1, "held_out": 0},
        "model_runs": 0,
        "label_changes": 0,
        "row_removals": 0,
        "limitations": policy["limitations"],
        "release_status": status,
    }
    if status != "pending_internal_evaluation":
        write_original(output / "selection.json", report)
        return {"status": status, "test_evaluated": False}
    classifier.input_snapshot_ = policy["input_snapshot"]
    classifier.channel_stability_ = candidate["channel_stability"]
    conditional_nli.validate_manifest(binding, "cpu")
    (output / "encoder").mkdir()
    for name in [*provider["files"], "manifest.json"]:
        shutil.copy2(encoder / name, output / "encoder" / name)
    pipeline = Pipeline([("tfidf", features), ("classifier", classifier)])
    joblib.dump(pipeline, output / "pipeline.joblib", compress=3)
    artifact = {
        **binding,
        "model_sha256": conditional_nli.digest(output / "pipeline.joblib"),
        "threshold": candidate["threshold"],
        "positive_class": 1,
        "sklearn_version": sklearn.__version__,
        "mlflow_run_id": None,
        "feature_set": "lexical_nli_conditional",
        "encoder": provider,
        "semantic_dependency_versions": {
            name: importlib.metadata.version(name).split("+")[0]
            for name in ("torch", "transformers", "huggingface-hub", "safetensors")
        },
    }
    for name, key in (
        ("features.py", "preprocessing_sha256"),
        ("financial_features.py", "financial_preprocessing_sha256"),
        ("intent_features.py", "intent_preprocessing_sha256"),
        ("nli_features.py", "nli_preprocessing_sha256"),
        ("nli_statements.py", "nli_statement_preprocessing_sha256"),
        ("semantic.py", "semantic_preprocessing_sha256"),
    ):
        artifact[key] = policy["frozen_code"][name]
    conditional_nli.validate_fitted(pipeline, artifact)
    write_original(output / "fitting.json", report)
    write_original(output / "manifest.json", artifact)
    return {"status": status, "test_evaluated": False, "manifest": artifact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "encoder", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    result = train(**vars(parser.parse_args()))
    print(
        json.dumps({"conditional_nli_fitting_complete": result["status"], "test_evaluated": False}),
        flush=True,
    )


if __name__ == "__main__":
    main()
