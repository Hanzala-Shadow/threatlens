"""Rehearse message drift response with synthetic data in private compute.

This exercises the production monitor and fixed retraining comparison. It
never writes model weights, changes MLflow, or alters the serving champion.
"""

import argparse
import csv
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from integration.release_gate import MODEL
from integration.retrain_message import FIELDS, ROOT, run, split_batch
from integration.web.monitoring import Monitor, load_baseline

SIZE_EXAMPLES = (32, 128, 512, 2048, 8192)


def make_synthetic_batch(path):
    """Create fixed, visibly synthetic rows for the isolated rehearsal."""
    rows = []
    for index in range(160):
        channel = "sms" if index % 2 == 0 else "email"
        label = (index // 2) % 2
        if label:
            text = (
                f"TRAINING SIMULATION {index}: A fictional account warning asks "
                "the recipient to visit example.invalid and enter a password."
            )
        else:
            text = (
                f"TRAINING SIMULATION {index}: A fictional team confirms "
                "the scheduled meeting and sends ordinary notes."
            )
        rows.append(
            {
                "message_id": f"synthetic-demo-{index:04d}",
                "text": text,
                "label": str(label),
                "source": f"new_{channel}_synthetic_demo",
                "group_id": f"synthetic-demo-group-{index:04d}",
            }
        )
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def simulate_drift(reference):
    """Feed 50 simulated requests to the same monitor used by the gateway."""
    size_counts = reference["message"]["size"]
    rarest = min(range(5), key=size_counts.__getitem__)
    monitor = Monitor(reference, window=50, psi_threshold=0.2)
    for _ in range(50):
        monitor.observe("message", 200, 0.01, input_bytes=SIZE_EXAMPLES[rarest])
    if ("message", "size") not in monitor.alerted:
        raise RuntimeError("Synthetic input shift did not trigger the drift monitor")
    return {"route": "message", "feature": "size", "psi": monitor.drift["message", "size"]}


def rehearse(champion_dir, data_dir, baseline_path, output):
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(ROOT):
        raise ValueError("Use a new private output directory outside the repository")
    frozen = json.loads(MODEL.read_text())
    baseline = json.loads(Path(baseline_path).read_text())
    for name in ("dataset_sha256", "split_manifest_sha256", "model_sha256"):
        if baseline.get(name) != frozen[name]:
            raise ValueError(f"Drift baseline {name} differs from the frozen champion")
    if baseline.get("source") != "frozen_message_0.12.0_validation_distribution":
        raise ValueError("Drift baseline must come from frozen validation")
    reference = load_baseline(baseline_path)
    if "message" not in reference or "size" not in reference["message"]:
        raise ValueError("Message size drift reference is missing")
    alert = simulate_drift(reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="threatlens-synthetic-", dir=output.parent) as temp:
        batch = Path(temp) / "batch.csv"
        manifest_path = Path(temp) / "manifest.json"
        make_synthetic_batch(batch)
        # Check the synthetic sample has both labels in both group-disjoint roles.
        split_batch(batch, set(), set())
        from message.model import sha256

        manifest = {
            "schema_version": 1,
            "batch_sha256": sha256(batch),
            "source_role": "synthetic_demo",
            "synthetic_demo": True,
            "independent_of_frozen_test": False,
            "labels_human_reviewed": False,
            "source_description": "Fictional SMS and email examples for rehearsal only",
            "collected_at_utc": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
        report = run(champion_dir, data_dir, batch, manifest_path, output, demo_only=True)
    summary = {
        "schema_version": 1,
        "status": "synthetic_rehearsal_complete",
        "alert": alert,
        "retraining_triggered": True,
        "quality_gate_passed": report["quality_gate_passed"],
        "decision": "champion_retained",
        "model_artifact_written": False,
        "registry_changed": False,
        "serving_changed": False,
        "note": "Synthetic data cannot establish accuracy or authorize production promotion.",
    }
    (output / "demo-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(
        json.dumps(
            rehearse(args.champion_dir, args.data_dir, args.baseline, args.output),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
