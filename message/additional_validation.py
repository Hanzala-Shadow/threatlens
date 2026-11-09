"""Freeze and score a separate publisher-labelled Indian financial SMS test source."""

import argparse
import csv
import io
import json
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

from message.broader import deduplicate, record
from message.data import read_csv, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import MessageModel, sha256
from message.validation import passes
from message.verify_repair import text_report

REVISION = "c74137dbd620f01428aee9649a6f3d4237a075f5"
URL = (
    f"https://raw.githubusercontent.com/iritikrajput/smisdroid/{REVISION}/"
    "model_training/testcase/test.csv"
)
SOURCE_SHA256 = "9d7dfcb0df188309700f942956b373e5cb9ce9a5c37dc1ee16893756e08ef84a"
CATEGORIES = {
    "benign": 1364,
    "phishing_link": 383,
    "account_block_scam": 154,
    "fake_payment_portal": 311,
    "impersonation": 390,
    "kyc_scam": 398,
}


def source_rows(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != ["message_text", "attack_type"]:
        raise ValueError("Unexpected source schema")
    records = list(reader)
    if Counter(r["attack_type"] for r in records) != CATEGORIES:
        raise ValueError("Unexpected publisher categories")
    return deduplicate(
        [
            record(r["message_text"], int(r["attack_type"] != "benign"), "indian_external")
            for r in records
        ]
    )


def prepare(root, model, training_data):
    root, model, training_data = Path(root), Path(model), Path(training_data)
    if root.exists():
        raise ValueError("Use a new directory for the additional cohort")
    fitted = json.loads((model / "manifest.json").read_text())
    if sha256(model / "pipeline.joblib") != fitted["model_sha256"]:
        raise ValueError("Fitted model changed")
    if sha256(training_data / "splits/manifest.json") != fitted["split_manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    training = json.loads((training_data / "splits/manifest.json").read_text())
    references = dict(training["evaluation_references"])
    for folder in [
        "data/broader-0.6.0",
        "data/repair-0.7.0",
        "data/repair-0.8.0",
        str(training_data),
    ]:
        path = Path(folder) / "processed/messages.csv"
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Prior observation reference changed")
    with urllib.request.urlopen(URL, timeout=60) as response:
        raw = response.read(1_000_001)
    root.mkdir(parents=True)
    source = root / "source.csv"
    source.write_bytes(raw)
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("Publisher file checksum mismatch")
    candidates, conflicts = source_rows(raw)
    reference_rows = [row for path in references for row in read_csv(path)]
    retained, accounting = exclude_reference(
        reference_rows, candidates, normalizer=financial_contact
    )
    write_csv(root / "messages.csv", retained)
    manifest = {
        "dataset_id": "smisdroid_indian_test_v1",
        "source": "https://github.com/iritikrajput/smisdroid",
        "source_revision": REVISION,
        "source_url": URL,
        "source_sha256": SOURCE_SHA256,
        "publisher_category_counts": CATEGORIES,
        "labels": "benign=0; five explicitly named financial fraud categories=1",
        "exact_conflicts": conflicts,
        "exclusions": accounting,
        "retained_rows": len(retained),
        "class_counts": dict(Counter(r["label"] for r in retained)),
        "group_counts": dict(
            Counter(label for _, label in {(r["group_id"], r["label"]) for r in retained})
        ),
        "messages_sha256": sha256(root / "messages.csv"),
        "frozen_model": fitted,
        "references": references,
        "role": "Post-fit, separate-source publisher-labelled text evaluation; never fitted.",
        "limitations": [
            "Publisher describes curated financial messages; collection/generation are unaudited.",
            "No independent human annotation review or explicit data redistribution licence found.",
            "Private research evaluation only; no claim of representative real-world accuracy.",
            "Approximate grouping can miss related campaigns.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def evaluate(root, model, output, suite=None, device="cpu"):
    root, model, output = Path(root), Path(model), Path(output)
    if output.exists() or (root / "predictions.json").exists():
        raise ValueError("Preserve the additional cohort's first predictions")
    manifest = json.loads((root / "manifest.json").read_text())
    fitted = MessageModel(model) if device == "cpu" else MessageModel(model, device=device)
    for key in ["model_version", "model_sha256", "threshold", "split_manifest_sha256"]:
        if fitted.manifest[key] != manifest["frozen_model"][key]:
            raise ValueError("Model changed after cohort freeze")
    if sha256(root / "messages.csv") != manifest["messages_sha256"]:
        raise ValueError("Frozen messages changed")
    for path, expected in manifest["references"].items():
        if sha256(path) != expected:
            raise ValueError("Prior observation reference changed")
    result = text_report(fitted, root / "messages.csv", root / "predictions.json", output)
    result.update(
        {
            "role": manifest["role"],
            "source": manifest["source"],
            "cohort_manifest_sha256": sha256(root / "manifest.json"),
            "class_counts": manifest["class_counts"],
            "group_counts": manifest["group_counts"],
            "limitations": manifest["limitations"],
        }
    )
    write_json(output, result)
    if suite:
        suite = Path(suite)
        summary = json.loads(suite.read_text())
        if summary["model_sha256"] != result["model_sha256"] or "indian" in summary["checks"]:
            raise ValueError("Suite model mismatch or additional result already included")
        targets = json.loads(Path("message/acceptance.json").read_text())
        summary["checks"]["indian"] = passes(result, targets)
        summary["report_sha256"]["indian"] = sha256(output)
        summary["numerical_targets_met"] = all(summary["checks"].values())
        summary["release_status"] = (
            "pending_independent_review"
            if summary["numerical_targets_met"]
            else "failed_numerical_targets"
        )
        summary["notes"].append(manifest["role"])
        write_json(suite, summary)
    return result


def regression_copy(source, destination, model, training_data=None):
    source, destination, model = Path(source), Path(destination), Path(model)
    if destination.exists():
        raise ValueError("Preserve earlier additional-source predictions")
    manifest = json.loads((source / "manifest.json").read_text())
    fitted = json.loads((model / "manifest.json").read_text())
    identical_training = all(
        fitted[key] == manifest["frozen_model"][key]
        for key in ["dataset_sha256", "split_manifest_sha256"]
    )
    if not identical_training:
        if training_data is None:
            raise ValueError("Regression copy requires identical protected training groups")
        training_data = Path(training_data)
        training_manifest = training_data / "splits/manifest.json"
        training_rows = training_data / "processed/messages.csv"
        training = json.loads(training_manifest.read_text())
        if (
            sha256(training_manifest) != fitted["split_manifest_sha256"]
            or sha256(training_rows) != fitted["dataset_sha256"]
            or training["group_overlap"] != 0
            or manifest["messages_sha256"] not in training["evaluation_references"].values()
        ):
            raise ValueError("New training data does not protect the frozen external cohort")
        manifest["references"].update(training["evaluation_references"])
        manifest["references"].update(
            {
                str(training_manifest): sha256(training_manifest),
                str(training_rows): sha256(training_rows),
            }
        )
    if sha256(model / "pipeline.joblib") != fitted["model_sha256"]:
        raise ValueError("Fitted model changed")
    if sha256(source / "messages.csv") != manifest["messages_sha256"]:
        raise ValueError("Original additional cohort changed")
    for path, expected in manifest["references"].items():
        if sha256(path) != expected:
            raise ValueError("Prior observation reference changed")
    destination.mkdir(parents=True)
    shutil.copy2(source / "messages.csv", destination / "messages.csv")
    manifest.update(
        {
            "original_manifest_sha256": sha256(source / "manifest.json"),
            "frozen_model": fitted,
            "role": "Observed separate-source Indian text regression; unchanged and never fitted.",
        }
    )
    write_json(destination / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "evaluate", "regression"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--training-data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--from-root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.root, args.model, args.training_data)
    elif args.action == "regression":
        result = regression_copy(args.from_root, args.root, args.model, args.training_data)
    else:
        result = evaluate(args.root, args.model, args.output, args.suite, args.device)
    print(json.dumps(result, indent=2, allow_nan=False))
