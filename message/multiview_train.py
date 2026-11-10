"""Bounded .24 CPU TRAIN/DEV fitting, with no held-out data access or tracking."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline

from message import channel_stability, multiview
from message.evaluate import metrics
from message.intent_features import contact_independent_text
from message.nli_statements import StatementNliFeatures, validate_provider

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "train": "splits/train.csv",
    "validation": "splits/validation.csv",
    "weak": "development-conversations.csv",
}
WEAK = {
    "nus_weak_negative",
    "finee_weak_negative",
    *["finee_weak_negative_" + name for name in ("url", "phone", "email", "number")],
}


def write_original(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def runtime(policy):
    if ROOT.parent != Path("/content") or not ROOT.name.startswith("threatlens24-"):
        raise ValueError("Use a fresh isolated .24 cloud workspace")
    if platform.python_version() != policy["python_version"]:
        raise ValueError("Pinned .24 Python required")
    lock = ROOT / policy["dependency_lock"]["path"]
    if multiview.digest(lock) != policy["dependency_lock"]["sha256"]:
        raise ValueError("Pinned .24 dependency lock changed")
    versions = {}
    for line in lock.read_text().splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != expected:
            raise ValueError("Pinned .24 dependency changed: " + name)
        versions[name] = actual
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, check=True)
    return {
        "python": platform.python_version(),
        "versions": versions,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }


def checked_json(path, expected):
    if path.is_symlink() or multiview.digest(path) != expected:
        raise ValueError("Original input fingerprint changed: " + path.name)
    return json.loads(path.read_text())


def load_inputs(data, cache, encoder, policy):
    """Read exactly three allowed CSV populations, never nli_cache.load/validated_data."""
    snapshot = policy["input_snapshot"]
    for key in ("data_pointer", "cache_pointer", "provider_pointer"):
        entry = snapshot[key]
        if multiview.digest(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Original DVC pointer changed")
    for entry in policy["motivation"].values():
        if multiview.digest(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Original motivation evidence changed")
    manifest = checked_json(data / "splits/manifest.json", snapshot["split_manifest_sha256"])
    state = checked_json(cache / "manifest.json", snapshot["cache_manifest_sha256"])
    provider = checked_json(encoder / "manifest.json", snapshot["provider_manifest_sha256"])
    validate_provider(encoder)  # Hashes/configuration only; constructs no encoder.
    if (
        manifest["dataset_sha256"] != snapshot["dataset_sha256"]
        or not manifest.get("contact_independent_features")
        or manifest.get("training_weight_policy") != snapshot["original_confidence_weight_policy"]
        or state.get("status") != "complete"
        or state["fingerprint"]["device"] != "cpu"
        or state["fingerprint"]["dataset_sha256"] != snapshot["dataset_sha256"]
        or state["fingerprint"]["split_manifest_sha256"] != snapshot["split_manifest_sha256"]
        or state["fingerprint"]["provider_manifest_sha256"] != snapshot["provider_manifest_sha256"]
    ):
        raise ValueError("Original fitting snapshot changed")
    # Match the original dataset loader without truncating or excluding long texts.
    csv.field_size_limit(16 * 1024 * 1024)
    rows, matrices = {}, {}
    for name, relative in FILES.items():
        limits = snapshot["populations"][name]
        path = data / relative
        if path.is_symlink() or multiview.digest(path) != limits["input_sha256"]:
            raise ValueError("Original CSV fingerprint changed: " + name)
        with path.open(newline="") as stream:
            rows[name] = list(csv.DictReader(stream))
        population = rows[name]
        if len(population) != limits["rows"] or any(
            set(row) != {"message_id", "group_id", "source", "text", "label"}
            or not all(row.values())
            or row["label"] not in {"0", "1"}
            for row in population
        ):
            raise ValueError("Original CSV schema or population changed")
        if name == "weak":
            if any(row["source"] not in WEAK or row["label"] != "0" for row in population):
                raise ValueError("Invalid weak development population")
            info = manifest["conversation_development"]
        else:
            if set(row["label"] for row in population) != {"0", "1"}:
                raise ValueError("Both classes required in gold fitting populations")
            if name == "validation" and any(row["source"] in WEAK for row in population):
                raise ValueError("Weak labels cannot enter gold development")
            info = manifest["splits"][name]
        expected_rows = info["rows"] if name == "weak" else sum(info["class_counts"].values())
        if info["sha256"] != limits["input_sha256"] or expected_rows != len(population):
            raise ValueError("Original split membership changed")
        if (
            name != "weak"
            and dict(Counter(row["label"] for row in population)) != info["class_counts"]
        ):
            raise ValueError("Original split label counts changed")
        entry = state["populations"][name]
        unique = list(dict.fromkeys(contact_independent_text(row["text"]) for row in population))
        projection = hashlib.sha256(json.dumps(unique, ensure_ascii=False).encode()).hexdigest()
        matrix_path = cache / f"{name}.npy"
        if (
            projection != entry["projection_sha256"]
            or len(unique) != entry["unique_inputs"]
            or entry["matrix_sha256"] != limits["matrix_sha256"]
            or matrix_path.is_symlink()
            or multiview.digest(matrix_path) != limits["matrix_sha256"]
        ):
            raise ValueError("Original cached row alignment changed")
        values = np.load(matrix_path, allow_pickle=False)
        if (
            values.dtype != np.float32
            or values.shape != (len(population), 40)
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
            or not np.allclose(values.reshape(-1, 8, 5)[:, :, :3].sum(-1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid original NLI probability matrix")
        matrices[name] = values
    for first, second in (("train", "validation"), ("train", "weak"), ("validation", "weak")):
        for key in ("message_id", "group_id"):
            if {row[key] for row in rows[first]} & {row[key] for row in rows[second]}:
                raise ValueError("Fitting/development membership overlap")
    if dict(Counter(row["source"] for row in rows["train"])) != snapshot["training_source_counts"]:
        raise ValueError("Original TRAIN source or label counts changed")
    return manifest, rows, matrices, provider


def confidence_weights(rows, policy):
    weights = []
    prefixes = sorted(policy.items(), key=lambda item: -len(item[0]))
    for row in rows:
        weights.append(
            next(
                (float(w) for p, w in prefixes if row["source"].startswith(p)),
                0.5 if row["source"] in WEAK else 1.0,
            )
        )
    return np.asarray(weights)


def feature_matrices(rows, cached, encoder):
    features = StatementNliFeatures(str(encoder), lexical=True, device="cpu")
    features.fit([row["text"] for row in rows["train"]])
    matrices = {
        name: sparse.hstack(
            [
                features.lexical_.transform([row["text"] for row in population]),
                sparse.csr_matrix(cached[name] * 3),
            ],
            format="csr",
        )
        for name, population in rows.items()
    }
    return features, matrices


def fit_candidates(rows, matrices, weights, policy, targets):
    candidates, selected = [], None
    for ratio, C, weight in multiview.configurations(policy):
        classifier = multiview.MultiviewClassifier(C, ratio, weight).fit(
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
            "masked_view_ratio": ratio,
            "C": C,
            "class_weight": weight,
            "threshold": threshold,
            "view_evidence": classifier.view_evidence_,
            "validation": result,
            **selection,
        }
        candidates.append(candidate)
        rank = (
            selection["targets_met"],
            selection["worst_channel_f1"],
            result["f1"] or 0,
            result["precision"] or 0,
        )
        if selected is None or rank > selected[0]:
            selected = (rank, classifier, threshold, candidate)
        print(json.dumps({"completed_candidate": candidate}, allow_nan=False), flush=True)
    return candidates, selected


def train(data, cache, encoder, output):
    data, cache, encoder, output = map(Path, (data, cache, encoder, output))
    if output.exists():
        raise ValueError("Preserve the first .24 fitting attempt and output")
    policy = multiview.load_policy()
    observed_runtime = runtime(policy)
    manifest, rows, cached, provider = load_inputs(data, cache, encoder, policy)
    weights = confidence_weights(
        rows["train"], policy["input_snapshot"]["original_confidence_weight_policy"]
    )
    if weights.sum() != policy["input_snapshot"]["original_total_weight"]:
        raise ValueError("Original TRAIN confidence mass changed")
    output.mkdir(parents=True)
    features, matrices = feature_matrices(rows, cached, encoder)
    targets = json.loads(Path(__file__).with_name("acceptance.json").read_text())
    candidates, selected = fit_candidates(rows, matrices, weights, policy, targets)
    rank, classifier, threshold, candidate = selected
    status = (
        "failed_development_targets"
        if not rank[0]
        else "selected_control_not_advanced"
        if not classifier.masked_view_ratio
        else "pending_internal_evaluation"
    )
    binding = {
        "model_version": multiview.VERSION,
        "classifier_family": multiview.FAMILY,
        "training_objective_experiment": multiview.EXPERIMENT,
        "experiment_protocol_sha256": multiview.POLICY_SHA256,
        "multiview_code": multiview.code_bindings(),
        "frozen_code": policy["frozen_code"],
        "input_snapshot": policy["input_snapshot"],
        "input_snapshot_sha256": multiview.canonical_sha256(policy["input_snapshot"]),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": policy["input_snapshot"]["split_manifest_sha256"],
        "lock_sha256": policy["dependency_lock"]["sha256"],
        "source_commit": observed_runtime["source_commit"],
        "fitting_device": "cpu",
        "multiview_parameters": classifier.configuration(),
        "view_evidence": classifier.view_evidence_,
        "view_evidence_sha256": multiview.canonical_sha256(classifier.view_evidence_),
        "channel_stability": candidate["channel_stability"],
        "development_targets_met": bool(rank[0]),
    }
    report = {
        **binding,
        "runtime": observed_runtime,
        "candidates": candidates,
        "selected_candidate": candidate,
        "status": status,
        "data": manifest,
        "candidate_encoder": provider,
        "test_evaluated": False,
        "external_evaluated": False,
        "provider_feature_calls": 0,
        "classifier_fits": 24,
        "dataset_csv_reads": {name: 1 for name in FILES},
        "held_out_csv_reads": 0,
        "accuracy_evaluations": {"development": 12, "held_out": 0},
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
    multiview.validate_manifest(binding, "cpu")
    (output / "encoder").mkdir()
    for name in [*provider["files"], "manifest.json"]:
        shutil.copy2(encoder / name, output / "encoder" / name)
    pipeline = Pipeline([("tfidf", features), ("classifier", classifier)])
    joblib.dump(pipeline, output / "pipeline.joblib", compress=3)
    artifact = {
        **binding,
        "model_sha256": multiview.digest(output / "pipeline.joblib"),
        "threshold": threshold,
        "positive_class": 1,
        "sklearn_version": sklearn.__version__,
        "evaluation_stage": status,
        "mlflow_run_id": None,
        "feature_set": "lexical_nli_multiview",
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
    multiview.validate_fitted(pipeline, artifact)
    write_original(output / "fitting.json", report)
    write_original(output / "manifest.json", artifact)
    return {"status": status, "test_evaluated": False, "manifest": artifact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "encoder", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    result = train(**vars(parser.parse_args()))
    print(
        json.dumps({"multiview_fitting_complete": result["status"], "test_evaluated": False}),
        flush=True,
    )


if __name__ == "__main__":
    main()
