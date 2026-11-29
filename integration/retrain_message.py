"""CPU-only drift response for a new, independently labelled message batch.

The selected 0.12.0 feature set, C, class weights and threshold stay fixed.
This command never changes the deployed artifact or registry alias. It writes
only aggregate reports and an eligible challenger to a private output path.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from integration.release_gate import MODEL, REPORT, no_regression

FIELDS = ["message_id", "text", "label", "source", "group_id"]
ROOT = Path(__file__).resolve().parents[1]


def validate_batch_manifest(manifest, batch_sha, demo_only=False):
    common = (
        manifest.get("schema_version") == 1
        and manifest.get("batch_sha256") == batch_sha
        and bool(manifest.get("source_description"))
        and bool(manifest.get("collected_at_utc"))
    )
    if demo_only:
        valid_role = (
            manifest.get("source_role") == "synthetic_demo"
            and manifest.get("synthetic_demo") is True
            and manifest.get("independent_of_frozen_test") is False
            and manifest.get("labels_human_reviewed") is False
        )
    else:
        valid_role = (
            manifest.get("source_role") == "new_labeled_drift_batch"
            and manifest.get("independent_of_frozen_test") is True
            and manifest.get("labels_human_reviewed") is True
            and manifest.get("synthetic_demo") is not True
        )
    if not (common and valid_role):
        raise ValueError("New batch provenance and label review are incomplete")


def split_batch(path, existing_ids, existing_groups):
    """Validate and make a deterministic whole-group 80/20 simulation split."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("New batch has an invalid schema")
        rows = list(reader)
    if len(rows) < 50:
        raise ValueError("New batch needs at least 50 independently labelled rows")
    ids, groups = set(), set()
    for row in rows:
        if (
            None in row
            or any(not isinstance(row[name], str) or not row[name].strip() for name in FIELDS)
            or row["label"] not in ("0", "1")
            or not row["source"].startswith(("new_sms_", "new_email_"))
            or len(row["text"].encode()) > 256 * 1024
        ):
            raise ValueError("New batch has malformed or oversized rows")
        if row["message_id"] in ids or row["message_id"] in existing_ids:
            raise ValueError("New batch duplicates an existing message ID")
        ids.add(row["message_id"])
        groups.add(row["group_id"])
    if groups & existing_groups:
        raise ValueError("New batch shares a group with the frozen snapshot")
    training, holdout = [], []
    for row in rows:
        hashed = hashlib.sha256(row["group_id"].encode()).digest()[0]
        (holdout if hashed < 51 else training).append(row)
    for name, part in (("training", training), ("holdout", holdout)):
        if len(part) < 10 or {row["label"] for row in part} != {"0", "1"}:
            raise ValueError(f"New batch {name} role lacks both classes or enough rows")
    return training, holdout


def score_report(model, rows, threshold):
    from message.evaluate import metrics

    scores = model.scores([row["text"] for row in rows], length_sorted=True)
    return metrics([int(row["label"]) for row in rows], scores, threshold)


def run(champion_dir, data_dir, batch_path, batch_manifest_path, output, demo_only=False):
    import joblib
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from message.data import read_csv
    from message.deliverable1_preflight import validate
    from message.financial_features import financial_vectorizer
    from message.model import MessageModel, sha256
    from message.selection import by_channel
    from message.train import sample_weight

    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(ROOT):
        raise ValueError("Use a new private output directory outside the repository")
    frozen = json.loads(MODEL.read_text())
    champion_report = json.loads(REPORT.read_text())
    validate(data_dir, frozen["dataset_sha256"], frozen["split_manifest_sha256"])
    champion = MessageModel(champion_dir)
    if champion.manifest["model_sha256"] != frozen["model_sha256"]:
        raise ValueError("The configured champion differs from selected 0.12.0")
    batch_sha = sha256(batch_path)
    batch_manifest = json.loads(Path(batch_manifest_path).read_text())
    validate_batch_manifest(batch_manifest, batch_sha, demo_only=demo_only)
    base = Path(data_dir)
    original_train = read_csv(base / "splits/train.csv")
    original_test = read_csv(base / "splits/test.csv")
    processed = read_csv(base / "processed/messages.csv")
    fresh_train, fresh_holdout = split_batch(
        batch_path, {row["message_id"] for row in processed}, {row["group_id"] for row in processed}
    )
    synthetic_rows = [
        row["source"].endswith("_synthetic_demo") for row in (*fresh_train, *fresh_holdout)
    ]
    if demo_only and not all(synthetic_rows):
        raise ValueError("Synthetic demo cannot include real-source rows")
    if not demo_only and any(synthetic_rows):
        raise ValueError("Real retraining cannot include synthetic demo rows")
    lineage = {
        "schema_version": 1,
        "base_dataset_sha256": frozen["dataset_sha256"],
        "base_split_manifest_sha256": frozen["split_manifest_sha256"],
        "new_batch_sha256": batch_sha,
        "new_batch_manifest_sha256": sha256(batch_manifest_path),
        "new_train_groups_sha256": hashlib.sha256(
            "\n".join(sorted({row["group_id"] for row in fresh_train})).encode()
        ).hexdigest(),
        "new_holdout_groups_sha256": hashlib.sha256(
            "\n".join(sorted({row["group_id"] for row in fresh_holdout})).encode()
        ).hexdigest(),
        "new_train_rows": len(fresh_train),
        "new_holdout_rows": len(fresh_holdout),
    }
    lineage_bytes = json.dumps(lineage, sort_keys=True, separators=(",", ":")).encode()
    combined_data_sha = hashlib.sha256(
        (frozen["dataset_sha256"] + ":" + batch_sha).encode()
    ).hexdigest()
    combined_split_sha = hashlib.sha256(lineage_bytes).hexdigest()
    policy = json.loads((base / "splits/manifest.json").read_text()).get(
        "training_weight_policy", {}
    )
    combined = [*original_train, *fresh_train]
    pipeline = Pipeline(
        [
            ("tfidf", financial_vectorizer()),
            (
                "classifier",
                LogisticRegression(C=4.0, max_iter=1000, class_weight=None, random_state=42),
            ),
        ]
    )
    pipeline.fit(
        [row["text"] for row in combined],
        [int(row["label"]) for row in combined],
        classifier__sample_weight=[sample_weight(row, policy) for row in original_train]
        + [1.0] * len(fresh_train),
    )
    threshold = frozen["threshold"]

    # Use a small in-memory adapter; no candidate artifact is written before all gates pass.
    class Candidate:
        def scores(self, texts, length_sorted=False):
            return [float(value) for value in pipeline.predict_proba(texts)[:, 1]]

    candidate = Candidate()
    current_test = score_report(champion, original_test, threshold)
    if current_test != champion_report["test"]:
        raise ValueError("Champion no longer reproduces the frozen test")
    old = score_report(candidate, original_test, threshold)
    old_scores = candidate.scores([row["text"] for row in original_test])
    old_channels = by_channel(original_test, old_scores, threshold)
    new_champion = score_report(champion, fresh_holdout, threshold)
    new_candidate = score_report(candidate, fresh_holdout, threshold)
    accepted, reason = True, None
    try:
        no_regression(old, champion_report["test"])
        for name, baseline in champion_report["test_channels"].items():
            no_regression(old_channels[name], baseline)
        no_regression(new_candidate, new_champion)
    except ValueError as exc:
        accepted, reason = False, str(exc)
    report = {
        "status": (
            "demo_champion_retained"
            if demo_only
            else "eligible_challenger"
            if accepted
            else "rejected_champion_retained"
        ),
        "reason": (
            "Synthetic demo data cannot establish production promotion" if demo_only else reason
        ),
        "demo_only": demo_only,
        "quality_gate_passed": accepted,
        "quality_gate_reason": reason,
        "champion_model_sha256": frozen["model_sha256"],
        "batch_sha256": batch_sha,
        "batch_training_rows": len(fresh_train),
        "batch_holdout_rows": len(fresh_holdout),
        "batch_training_labels": dict(Counter(row["label"] for row in fresh_train)),
        "batch_holdout_labels": dict(Counter(row["label"] for row in fresh_holdout)),
        "threshold": threshold,
        "frozen_test": old,
        "frozen_test_channels": old_channels,
        "new_holdout_champion": new_champion,
        "new_holdout_challenger": new_candidate,
        "notes": (
            "Synthetic rehearsal only; no model artifact or registry change is allowed."
            if demo_only
            else "New batch provenance and independent acceptance require review."
        ),
    }
    output.mkdir(parents=True)
    output.chmod(0o700)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "split-lineage.json").write_bytes(lineage_bytes)
    if accepted and not demo_only:
        artifact = output / "candidate"
        artifact.mkdir(mode=0o700)
        (artifact / "split-lineage.json").write_bytes(lineage_bytes)
        joblib.dump(pipeline, artifact / "pipeline.joblib", compress=3)
        manifest = {
            **frozen,
            "model_version": "message-drift-challenger",
            "model_sha256": sha256(artifact / "pipeline.joblib"),
            "sklearn_version": sklearn.__version__,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "retraining_implementation_sha256": sha256(Path(__file__)),
            "mlflow_run_id": None,
            "dataset_sha256": combined_data_sha,
            "split_manifest_sha256": combined_split_sha,
            "base_dataset_sha256": frozen["dataset_sha256"],
            "base_split_manifest_sha256": frozen["split_manifest_sha256"],
            "retraining_batch_sha256": batch_sha,
            "retraining_policy": "fixed_0.12.0_financial_word_char_C4_threshold",
            "evaluation_stage": "pending_internal_evaluation",
        }
        (artifact / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--batch-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.champion_dir, args.data_dir, args.batch, args.batch_manifest, args.output)
    print(json.dumps({"status": report["status"], "reason": report["reason"]}))


if __name__ == "__main__":
    main()
