"""Freeze a separate synthetic enterprise-email stress test without fitting its messages."""

import argparse
import csv
import io
import json
import math
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from message.broader import deduplicate, record
from message.data import read_csv, write_csv, write_json
from message.evaluate import metrics
from message.intent_data import regroup
from message.model import MessageModel, sha256
from message.validation import passes
from message.verify_repair import text_report

SOURCE = {
    "record": "https://www.kaggle.com/datasets/emilywinokur/synthetic-email-corpus",
    "url": (
        "https://www.kaggle.com/api/v1/datasets/download/emilywinokur/"
        "synthetic-email-corpus/final_email_dataset.csv?datasetVersionNumber=4"
    ),
    "paper": "https://arxiv.org/abs/2609.04474",
    "authors": "Winokur, Treiman, Moore, Schutte, Ingram and Sanchez (2026)",
    "title": "NEST-Phish Email Dataset, version 4",
    "licence": "CC BY-SA 4.0 (publisher metadata)",
    "bytes": 65668,
    "sha256": "6dca04a523126eb08d83378b2de1cd869a721e60c8032d2eaaf118d0f42aee67",
    "rows": 146,
    "class_counts": {"legit": 77, "phish": 69},
}
COLUMNS = [
    "record_id",
    "theme",
    "date",
    "sender",
    "recipient",
    "subject",
    "body",
    "true_label",
    "has_link",
    "has_attachment",
    "has_generic_greeting",
    "has_urgent_language",
    "has_external_sender",
    "has_request_personal_information",
    "total_signals",
]


def source_rows(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    values = list(reader)
    if reader.fieldnames != COLUMNS or len(values) != SOURCE["rows"]:
        raise ValueError("Unexpected NEST source schema or row count")
    if any(
        set(row) != set(COLUMNS) or any(value is None for value in row.values()) for row in values
    ):
        raise ValueError("Malformed NEST source record")
    if Counter(row["true_label"] for row in values) != SOURCE["class_counts"]:
        raise ValueError("NEST publisher labels changed")
    identifiers = [row["record_id"] for row in values]
    if len(set(identifiers)) != len(values) or any(not value.strip() for value in identifiers):
        raise ValueError("NEST publisher identifiers are empty or duplicated")
    candidates, lineage = [], {}
    for row in values:
        item = record(row["body"], int(row["true_label"] == "phish"), "nest_synthetic_email")
        if item is None:
            raise ValueError("Empty or oversized NEST message body")
        candidates.append(item)
        lineage.setdefault(item["message_id"], []).append(row["record_id"])
    rows, conflicts = deduplicate(candidates)
    return (
        rows,
        lineage,
        {"publisher_rows": len(values), "exact_conflicts": conflicts, "unique_rows": len(rows)},
    )


def prepare(root, model, training_data, source_file):
    root, model, training_data, source_file = map(Path, [root, model, training_data, source_file])
    if root.exists():
        raise ValueError("Preserve the first NEST cohort snapshot")
    if source_file.stat().st_size != SOURCE["bytes"] or sha256(source_file) != SOURCE["sha256"]:
        raise ValueError("NEST publisher size or checksum changed")
    fitted = json.loads((model / "manifest.json").read_text())
    training = json.loads((training_data / "splits/manifest.json").read_text())
    if (
        sha256(model / "pipeline.joblib") != fitted["model_sha256"]
        or sha256(training_data / "splits/manifest.json") != fitted["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted["dataset_sha256"]
        or training["group_overlap"] != 0
    ):
        raise ValueError("NEST frozen model or protected training snapshot changed")
    references = dict(training["evaluation_references"])
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("NEST prior reference changed")
    for path in [
        training_data / "processed/messages.csv",
        Path("data/processed/messages.csv"),
        Path("data/broader-0.4.0/processed/messages.csv"),
        Path("data/broader-0.6.0/processed/messages.csv"),
        Path("data/roman-urdu-external/messages.csv"),
    ]:
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("NEST prior reference changed")
    candidates, lineage, counts = source_rows(source_file.read_bytes())
    retained, _, exclusions, _ = regroup(
        [row for path in references for row in read_csv(path)],
        candidates,
        [],
    )
    classes = dict(Counter(row["label"] for row in retained))
    groups = dict(
        Counter(label for _, label in sorted({(row["group_id"], row["label"]) for row in retained}))
    )
    if any(classes.get(label, 0) < 30 or groups.get(label, 0) < 10 for label in ["0", "1"]):
        raise ValueError("Insufficient independent NEST bodies or campaign/label groups")
    root.mkdir(parents=True)
    shutil.copy2(source_file, root / "source.csv")
    write_csv(root / "messages.csv", retained)
    write_json(
        root / "source-records.json",
        {row["message_id"]: lineage[row["message_id"]] for row in retained},
    )
    result = {
        **SOURCE,
        "source_counts": counts,
        "exclusions": exclusions,
        "retained_rows": len(retained),
        "retained_class_counts": classes,
        "class_group_counts": groups,
        "messages_sha256": sha256(root / "messages.csv"),
        "lineage_sha256": sha256(root / "source-records.json"),
        "references": references,
        "frozen_model": fitted,
        "preparation_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "preprocessing_sha256": sha256(Path(__file__).with_name("intent_features.py")),
        "quarantine_code_sha256": sha256(Path(__file__).with_name("intent_data.py")),
        "role": "New separate-publisher synthetic enterprise-email stress check; never fitted.",
        "input_policy": (
            "Literal body only; subject, sender, labels, themes and cue annotations "
            "are not classifier inputs."
        ),
        "label_policy": "Publisher legit=0 and phish=1; no relabelling based on predictions.",
        "limitations": [
            "Messages are synthetic examples from a fictitious enterprise.",
            "Publisher reports human review; ThreatLens has not adjudicated its labels.",
            "Some labels require sender, URL or attachment context beyond a body-only score.",
            "Small theme populations and related templates limit statistical generalization.",
            "Encoder pretraining contamination and missed related campaigns remain possible.",
        ],
    }
    write_json(root / "manifest.json", result)
    return result


def wilson(successes, trials):
    if not trials:
        return None
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z * z / trials
    middle = (rate + z * z / (2 * trials)) / denominator
    width = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, middle - width), min(1.0, middle + width)]


def evaluate(root, model, training_data, output, suite, device="cpu"):
    root, model, training_data, output, suite = map(
        Path, [root, model, training_data, output, suite]
    )
    if output.exists() or (root / "predictions.json").exists():
        raise ValueError("Preserve the first NEST predictions")
    cohort = json.loads((root / "manifest.json").read_text())
    fitted = MessageModel(model) if device == "cpu" else MessageModel(model, device=device)
    if (
        any(
            fitted.manifest.get(key) != cohort["frozen_model"].get(key)
            for key in [
                "model_version",
                "model_sha256",
                "threshold",
                "source_commit",
                "dataset_sha256",
                "split_manifest_sha256",
                "intent_preprocessing_sha256",
                "nli_preprocessing_sha256",
                "encoder",
            ]
        )
        or sha256(training_data / "splits/manifest.json")
        != fitted.manifest["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted.manifest["dataset_sha256"]
        or sha256(root / "source.csv") != SOURCE["sha256"]
        or sha256(root / "messages.csv") != cohort["messages_sha256"]
        or sha256(root / "source-records.json") != cohort["lineage_sha256"]
    ):
        raise ValueError("NEST frozen input or model changed")
    for path, expected in cohort["references"].items():
        if sha256(path) != expected:
            raise ValueError("NEST prior reference changed")
    summary = json.loads(suite.read_text())
    if summary["model_sha256"] != fitted.manifest["model_sha256"] or "nest" in summary["checks"]:
        raise ValueError("NEST suite mismatch or first result already included")
    report = text_report(fitted, root / "messages.csv", root / "predictions.json", output)
    rows, predictions = (
        read_csv(root / "messages.csv"),
        json.loads((root / "predictions.json").read_text()),
    )
    chosen = {}
    for i, row in enumerate(rows):
        key = (row["group_id"], row["label"])
        if key not in chosen or row["message_id"] < rows[chosen[key]]["message_id"]:
            chosen[key] = i
    selected = sorted(chosen.values(), key=lambda i: rows[i]["message_id"])
    report["group_representatives"] = metrics(
        [int(rows[i]["label"]) for i in selected],
        [predictions[i]["score"] for i in selected],
        fitted.manifest["threshold"],
    )
    (tn, fp), (fn, tp) = report["confusion_matrix"]
    report.update(
        {
            **{
                key: cohort[key]
                for key in [
                    "role",
                    "record",
                    "limitations",
                    "input_policy",
                    "retained_class_counts",
                    "class_group_counts",
                ]
            },
            "cohort_manifest_sha256": sha256(root / "manifest.json"),
            "wilson_95_intervals": {
                "precision": wilson(tp, tp + fp),
                "recall": wilson(tp, tp + fn),
                "false_positive_rate": wilson(fp, fp + tn),
            },
            "interval_note": (
                "Uncertainty diagnostic only; agreed point-estimate targets remain unchanged."
            ),
            "representative_policy": (
                "First content hash per campaign and label, selected independently of scores."
            ),
        }
    )
    write_json(output, report)
    targets = json.loads(Path("message/acceptance.json").read_text())
    summary["checks"]["nest"] = passes(report, targets)
    summary["checks"]["nest_group_representatives"] = passes(
        report["group_representatives"], targets
    )
    summary["report_sha256"]["nest"] = sha256(output)
    summary["numerical_targets_met"] = all(summary["checks"].values())
    summary["release_status"] = (
        "pending_independent_review"
        if summary["numerical_targets_met"]
        else "failed_numerical_targets"
    )
    summary["notes"].append(cohort["role"])
    write_json(suite, summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ["root", "model", "training-data", "source-file"]:
        prep.add_argument("--" + name, type=Path, required=True)
    score = commands.add_parser("evaluate")
    for name in ["root", "model", "training-data", "output", "suite"]:
        score.add_argument("--" + name, type=Path, required=True)
    score.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = vars(parser.parse_args())
    command = args.pop("command")
    print(json.dumps((prepare if command == "prepare" else evaluate)(**args), indent=2))
