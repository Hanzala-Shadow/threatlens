"""Evaluate a saved message candidate against the frozen 0.12.0 benchmark.

Runs only in an authorized private environment. Emits aggregate counts and
metrics, never message text, IDs, or per-row predictions.
"""

import argparse
import hashlib
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "message/reports/repair-0.12.0-training.json"
MODEL = Path(__file__).resolve().parents[1] / "message/reports/repair-0.12.0-model.json"


def no_regression(actual, baseline):
    for name in ("precision", "recall", "f1"):
        if baseline[name] is None:
            continue
        if actual[name] is None or actual[name] + 1e-12 < baseline[name]:
            raise ValueError(f"{name} below frozen champion")
    if actual["false_positive_rate"] > baseline["false_positive_rate"] + 1e-12:
        raise ValueError("false-positive rate exceeds frozen champion")
    if actual["denominators"]["sample_count"] != baseline["denominators"]["sample_count"]:
        raise ValueError("Fixed test sample count changed")
    if actual["denominators"]["recall"] != baseline["denominators"]["recall"]:
        raise ValueError("Fixed positive count changed")
    if (
        actual["denominators"]["false_positive_rate"]
        != baseline["denominators"]["false_positive_rate"]
    ):
        raise ValueError("Fixed negative count changed")


def evaluate(model_dir, data_dir):
    from message.data import read_csv
    from message.deliverable1_preflight import validate
    from message.evaluate import metrics
    from message.model import MessageModel
    from message.selection import by_channel

    frozen_model = json.loads(MODEL.read_text())
    champion = json.loads(REPORT.read_text())
    preflight = validate(
        data_dir, frozen_model["dataset_sha256"], frozen_model["split_manifest_sha256"]
    )
    # Private evaluation may load a pending candidate; serving still refuses it.
    candidate = MessageModel(model_dir, allow_pending_internal=True)
    same_snapshot = all(
        candidate.manifest.get(name) == frozen_model[name]
        for name in ("dataset_sha256", "split_manifest_sha256")
    )
    derived_snapshot = (
        candidate.manifest.get("base_dataset_sha256") == frozen_model["dataset_sha256"]
        and candidate.manifest.get("base_split_manifest_sha256")
        == frozen_model["split_manifest_sha256"]
        and isinstance(candidate.manifest.get("retraining_batch_sha256"), str)
        and len(candidate.manifest["retraining_batch_sha256"]) == 64
        and candidate.manifest.get("dataset_sha256") != frozen_model["dataset_sha256"]
        and candidate.manifest.get("split_manifest_sha256") != frozen_model["split_manifest_sha256"]
    )
    if not (same_snapshot or derived_snapshot):
        raise ValueError("Candidate training lineage does not bind the frozen test snapshot")
    if derived_snapshot:
        lineage_path = Path(model_dir) / "split-lineage.json"
        lineage_bytes = lineage_path.read_bytes()
        if hashlib.sha256(lineage_bytes).hexdigest() != candidate.manifest["split_manifest_sha256"]:
            raise ValueError("Candidate split lineage checksum mismatch")
        lineage = json.loads(lineage_bytes)
        if (
            lineage.get("base_dataset_sha256") != frozen_model["dataset_sha256"]
            or lineage.get("base_split_manifest_sha256") != frozen_model["split_manifest_sha256"]
            or lineage.get("new_batch_sha256") != candidate.manifest["retraining_batch_sha256"]
        ):
            raise ValueError("Candidate split lineage differs from the model manifest")
    rows = read_csv(Path(data_dir) / "splits/test.csv")
    scores = candidate.scores([row["text"] for row in rows], length_sorted=True)
    threshold = candidate.manifest["threshold"]
    result = metrics([int(row["label"]) for row in rows], scores, threshold)
    channels = by_channel(rows, scores, threshold)
    no_regression(result, champion["test"])
    for name, baseline in champion["test_channels"].items():
        if name not in channels:
            raise ValueError(f"Missing fixed {name} channel")
        no_regression(channels[name], baseline)
    return {
        "status": "passed",
        "model_version": candidate.manifest["model_version"],
        "model_sha256": candidate.manifest["model_sha256"],
        "dataset_sha256": preflight["dataset_sha256"],
        "split_manifest_sha256": preflight["split_manifest_sha256"],
        "threshold": threshold,
        "test": result,
        "test_channels": channels,
        "comparison": (
            "frozen champion reproduced and meets fixed benchmark"
            if candidate.manifest["model_sha256"] == frozen_model["model_sha256"]
            else "candidate meets no-regression gate on fixed benchmark"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model_dir, args.data_dir), sort_keys=True))


if __name__ == "__main__":
    main()
