"""Fixed TRAIN-only source-family transfer diagnostic; never selects a model."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from message.intent_features import contact_independent_text, intent_vectorizer
from message.nli_blend import NliBlendClassifier

POLICY_PATH = Path(__file__).with_name("source_transfer_audit_policy.json")
POLICY_SHA256 = "60ef4e0574733c4a9aeae833b3d4750d8788da0a77b2a4e5a9cf7524da84f093"
AUDIT_NAME = "train-source-transfer-2026-11-11.json"
FOLDS = ["fintech", "notification", "pakistan", "roman_training", "smishdetect_english"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError("Original source-transfer input fingerprint changed")
    return path


def load_policy():
    checked(POLICY_PATH, POLICY_SHA256)
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy["stage"] != "train_source_family_transfer_audit_2026_11_11"
        or policy["fold_order"] != FOLDS
        or policy["budget"]
        != {
            "folds": 5,
            "linear_fits": 5,
            "histogram_fits": 5,
            "provider_feature_calls": 0,
            "development_and_held_out_csv_reads": 0,
            "threshold_searches": 0,
            "model_runs": 0,
        }
        or policy["fixed_baseline"]["classifier"] != "NliBlendClassifier"
        or policy["fixed_baseline"]["linear_C"] != 4.0
        or policy["fixed_baseline"]["linear_class_weight"] is not None
        or policy["fixed_baseline"]["histogram_weight"] != 0.1
    ):
        raise ValueError("Source-transfer scope differs from committed protocol")
    return policy


def runtime(root, policy):
    root = Path(root)
    if root.parent != Path("/content") or not root.name.startswith("threatlens-source-transfer-"):
        raise ValueError("Use a fresh isolated source-transfer cloud workspace")
    if platform.python_version() != "3.11.14":
        raise ValueError("Pinned source-transfer Python required")
    for name, expected in policy["frozen_code_sha256"].items():
        checked(root / "message" / name, expected)
    lock = root / "message/requirements-semantic.lock"
    versions = {}
    for line in lock.read_text().splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != expected:
            raise ValueError("Pinned source-transfer dependency changed: " + name)
        versions[name] = actual
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    return {
        "python": platform.python_version(),
        "versions": versions,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
    }


def family(source, policy):
    for prefix, name in policy["family_mapping"]["prefixes"].items():
        if source.startswith(prefix):
            return name
    return source


def confidence_weights(rows, policy):
    values = policy["fixed_baseline"]["original_confidence_weights"]
    prefixes = sorted(values.items(), key=lambda item: -len(item[0]))
    return np.asarray(
        [
            next(
                (float(weight) for prefix, weight in prefixes if row["source"].startswith(prefix)),
                1.0,
            )
            for row in rows
        ],
        dtype=np.float64,
    )


def load_train(root, data, cache, policy):
    """Open only original TRAIN CSV and its two manifests plus the original TRAIN matrix."""
    root, data, cache = map(Path, (root, data, cache))
    snapshot = policy["input_snapshot"]
    audit_path = checked(
        root / policy["motivation"]["source"], policy["motivation"]["source_sha256"]
    )
    original = json.loads(audit_path.read_text())["counts"]
    split_path = checked(data / "splits/manifest.json", snapshot["split_manifest_sha256"])
    manifest = json.loads(split_path.read_text())
    cache_path = checked(cache / "manifest.json", snapshot["cache_manifest_sha256"])
    cache_manifest = json.loads(cache_path.read_text())
    if (
        manifest["dataset_sha256"] != snapshot["dataset_sha256"]
        or manifest["splits"]["train"]["sha256"] != snapshot["train_csv_sha256"]
        or manifest["splits"]["train"]["class_counts"] != snapshot["labels"]
        or manifest.get("training_weight_policy")
        != policy["fixed_baseline"]["original_confidence_weights"]
        or cache_manifest.get("status") != "complete"
        or cache_manifest["fingerprint"]["device"] != "cpu"
        or cache_manifest["fingerprint"]["dataset_sha256"] != snapshot["dataset_sha256"]
        or cache_manifest["fingerprint"]["split_manifest_sha256"]
        != snapshot["split_manifest_sha256"]
        or cache_manifest["fingerprint"]["provider_manifest_sha256"]
        != snapshot["provider_manifest_sha256"]
    ):
        raise ValueError("Original source-transfer snapshot changed")
    csv_path = checked(data / "splits/train.csv", snapshot["train_csv_sha256"])
    csv.field_size_limit(16 * 1024 * 1024)
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    schema = {"message_id", "group_id", "source", "text", "label"}
    if (
        len(rows) != snapshot["rows"]
        or any(
            set(row) != schema or not all(row.values()) or row["label"] not in {"0", "1"}
            for row in rows
        )
        or dict(Counter(row["label"] for row in rows)) != snapshot["labels"]
        or len({row["message_id"] for row in rows}) != len(rows)
        or len({row["group_id"] for row in rows}) != original["original_group_count"]
    ):
        raise ValueError("Original TRAIN rows or labels changed")
    sources = defaultdict(Counter)
    families = defaultdict(Counter)
    for row in rows:
        sources[row["source"]][row["label"]] += 1
        families[family(row["source"], policy)][row["label"]] += 1
    if (
        set(sources) != set(original["sources"])
        or any(
            dict(sources[name]) != info["label_counts"]
            for name, info in original["sources"].items()
        )
        or len(families) != 11
        or any(dict(families[name]) != policy["fixed_held_out_families"][name] for name in FOLDS)
    ):
        raise ValueError("Original TRAIN family membership changed")
    unique = list(dict.fromkeys(contact_independent_text(row["text"]) for row in rows))
    projection = hashlib.sha256(json.dumps(unique, ensure_ascii=False).encode()).hexdigest()
    cache_train = cache_manifest["populations"]["train"]
    matrix_path = checked(cache / "train.npy", snapshot["train_nli_matrix_sha256"])
    if (
        projection != original["projection_order_sha256"]
        or projection != cache_train["projection_sha256"]
        or len(unique) != cache_train["unique_inputs"]
        or cache_train["matrix_sha256"] != snapshot["train_nli_matrix_sha256"]
    ):
        raise ValueError("Original TRAIN projection/cache alignment changed")
    matrix = np.load(matrix_path, allow_pickle=False)
    if (
        matrix.dtype != np.float32
        or matrix.shape != (len(rows), 40)
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or (matrix > 1).any()
        or not np.allclose(matrix.reshape(-1, 8, 5)[:, :, :3].sum(-1), 1, atol=1e-5)
    ):
        raise ValueError("Original TRAIN NLI matrix changed")
    return rows, matrix, {name: dict(families[name]) for name in FOLDS}


def fold_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        set(labels.tolist()) != {0, 1}
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid source-transfer fold labels or scores")
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.5, labels=[0, 1]).ravel()
    return {
        "denominators": {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())},
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "fixed_0_5_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def audit_folds(rows, nli, policy, completed=None, start=None, save=None):
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    names = np.asarray([family(row["source"], policy) for row in rows])
    texts = [row["text"] for row in rows]
    weights = confidence_weights(rows, policy)
    output = dict(completed or {})
    for name in FOLDS:
        if name in output:
            continue
        audit_mask = names == name
        fit_mask = ~audit_mask
        if set(labels[fit_mask].tolist()) != {0, 1} or set(labels[audit_mask].tolist()) != {0, 1}:
            raise ValueError("Source-transfer fold lost a class")
        if start is not None:
            start(name)
        fit_indices = np.flatnonzero(fit_mask)
        audit_indices = np.flatnonzero(audit_mask)
        vectorizer = intent_vectorizer().fit([texts[index] for index in fit_indices])
        fit_matrix = sparse.hstack(
            [
                vectorizer.transform([texts[index] for index in fit_indices]),
                sparse.csr_matrix(nli[fit_indices] * 3),
            ],
            format="csr",
        )
        audit_matrix = sparse.hstack(
            [
                vectorizer.transform([texts[index] for index in audit_indices]),
                sparse.csr_matrix(nli[audit_indices] * 3),
            ],
            format="csr",
        )
        baseline = policy["fixed_baseline"]
        classifier = NliBlendClassifier(
            C=baseline["linear_C"],
            histogram_weight=baseline["histogram_weight"],
            class_weight=baseline["linear_class_weight"],
        ).fit(fit_matrix, labels[fit_mask], sample_weight=weights[fit_mask])
        scores = classifier.predict_proba(audit_matrix)[:, 1]
        result = fold_metrics(labels[audit_mask], scores)
        if result["denominators"] != policy["fixed_held_out_families"][name]:
            raise ValueError("Source-transfer fold denominator changed")
        output[name] = result
        if save is not None:
            save(name, result)
        print(json.dumps({"source_transfer_fold_complete": name}, allow_nan=False), flush=True)
    return output


def fold_checkpoints(output, policy, observed_runtime):
    """Preserve completed aggregate folds so a failed stage never refits them."""
    directory = output.parent / (output.stem + ".fold-checkpoints")
    binding = {
        "policy_sha256": POLICY_SHA256,
        "source_commit": observed_runtime["source_commit"],
        "input_snapshot": policy["input_snapshot"],
    }
    if directory.exists():
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Source-transfer checkpoint directory changed")
        manifest = json.loads((directory / "binding.json").read_text())
        if manifest != binding:
            raise ValueError("Source-transfer checkpoint binding changed")
    else:
        directory.mkdir()
        with (directory / "binding.json").open("x") as stream:
            stream.write(json.dumps(binding, indent=2, allow_nan=False) + "\n")
    expected = {
        "binding.json",
        *(name + ".json" for name in FOLDS),
        *(name + ".started.json" for name in FOLDS),
    }
    if any(path.is_symlink() or path.name not in expected for path in directory.iterdir()):
        raise ValueError("Unexpected source-transfer checkpoint")
    completed = {}
    for name in FOLDS:
        path = directory / (name + ".json")
        started = directory / (name + ".started.json")
        if started.exists() and json.loads(started.read_text()) != binding:
            raise ValueError("Source-transfer fold-start binding changed")
        if started.exists() and not path.exists():
            raise ValueError("Indeterminate source-transfer fold; do not refit automatically")
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if (
            result.get("family") != name
            or result.get("binding") != binding
            or result.get("metrics", {}).get("denominators")
            != policy["fixed_held_out_families"][name]
            or set(result["metrics"])
            != {
                "denominators",
                "roc_auc",
                "average_precision",
                "brier_score",
                "fixed_0_5_confusion",
            }
            or any(
                not np.isfinite(result["metrics"][key]) or not 0 <= result["metrics"][key] <= 1
                for key in ("roc_auc", "average_precision", "brier_score")
            )
        ):
            raise ValueError("Completed source-transfer fold checkpoint changed")
        completed[name] = result["metrics"]

    def start(name):
        with (directory / (name + ".started.json")).open("x") as stream:
            stream.write(json.dumps(binding, indent=2, allow_nan=False) + "\n")

    def save(name, metrics):
        with (directory / (name + ".json")).open("x") as stream:
            stream.write(
                json.dumps(
                    {"family": name, "binding": binding, "metrics": metrics},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )

    return completed, start, save


def run(root, data, cache, output):
    root, output = Path(root), Path(output)
    if output.name != AUDIT_NAME or not output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Source-transfer aggregate must stay in its isolated cloud workspace")
    if output.exists():
        raise FileExistsError("Preserve first source-transfer aggregate")
    policy = load_policy()
    observed_runtime = runtime(root, policy)
    rows, matrix, families = load_train(root, data, cache, policy)
    if not output.parent.is_dir():
        raise ValueError("Create a fresh source-transfer proof directory before fitting")
    completed, start, save = fold_checkpoints(output, policy, observed_runtime)
    folds = audit_folds(rows, matrix, policy, completed=completed, start=start, save=save)
    report = {
        "stage": policy["stage"],
        "status": "report_only_complete",
        "policy_sha256": POLICY_SHA256,
        "runtime": observed_runtime,
        "input_snapshot": policy["input_snapshot"],
        "family_denominators": families,
        "folds": folds,
        "training_csv_reads": 1,
        "development_and_held_out_csv_reads": 0,
        "linear_fits": 5,
        "histogram_fits": 5,
        "provider_feature_calls": 0,
        "threshold_searches": 0,
        "model_runs": 0,
        "model_artifacts": 0,
        "label_changes": 0,
        "row_removals": 0,
        "release_status": "not_evaluated",
        "limitations": [
            "These are original TRAIN labels and not independent validation or model acceptance.",
            "Two mixed-label families contain label-pure subsource names; "
            "family transfer does not prove causal source invariance.",
            "The descriptive 0.5 confusion tables are not calibrated or selected "
            "decision thresholds.",
            "The same historical TRAIN data, frozen NLI representations and "
            "unaudited publisher labels remain in use.",
        ],
    }
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.data, args.cache, args.output), allow_nan=False))
