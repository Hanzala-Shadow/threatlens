"""Reserve publisher-labelled manual English email seeds without fitting them."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from message.broader import deduplicate, record
from message.data import read_csv, write_csv, write_json
from message.evaluate import metrics
from message.intent_data import regroup
from message.model import MessageModel, sha256
from message.nest_validation import wilson
from message.validation import passes
from message.verify_repair import text_report

SOURCE = {
    "record": "https://github.com/DataPhish/PhishFuzzer",
    "paper": "https://arxiv.org/abs/2511.21448v5",
    "revision": "2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5",
    "file": "PhishFuzzer_emails_original_seed_v1.json",
    "bytes": 8218997,
    "sha256": "394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765",
    "licence": "CC BY-NC 4.0; third-party source terms remain applicable (publisher)",
    "authors": "Toth, Gruschka and Bisztray (2026)",
}
COLUMNS = {
    "Body",
    "Created by",
    "File",
    "Language",
    "Motivation",
    "No.",
    "Original_ID",
    "Sender",
    "Source",
    "Subject",
    "Type",
    "URL",
    "Year",
}
PUBLISHER_COUNTS = {"Phishing": 1126, "Spam": 1074, "Valid": 1100}
MANUAL_COUNTS = {"Phishing": 103, "Spam": 95, "Valid": 102}
MINIMUM_CLASS_ROWS = 30
MODEL_KEYS = [
    "model_version",
    "model_sha256",
    "threshold",
    "source_commit",
    "dataset_sha256",
    "split_manifest_sha256",
    "intent_preprocessing_sha256",
    "nli_preprocessing_sha256",
    "nli_deberta_preprocessing_sha256",
    "encoder",
]


def source_rows(raw):
    values = json.loads(raw)
    if (
        not isinstance(values, list)
        or len(values) != sum(PUBLISHER_COUNTS.values())
        or any(not isinstance(row, dict) or set(row) != COLUMNS for row in values)
        or Counter(row["Type"] for row in values) != PUBLISHER_COUNTS
    ):
        raise ValueError("Unexpected PhishFuzzer seed schema or label counts")
    identifiers = [row["No."] for row in values]
    if any(type(value) is not int for value in identifiers) or len(set(identifiers)) != len(values):
        raise ValueError("PhishFuzzer seed identifiers are invalid or duplicated")
    manual = [row for row in values if row["Source"] == "Manual"]
    if Counter(row["Type"] for row in manual) != MANUAL_COUNTS or any(
        type(row["Original_ID"]) is not int or row["Original_ID"] != row["No."] for row in manual
    ):
        raise ValueError("PhishFuzzer manual seed provenance changed")
    candidates, lineage, exclusions = [], {}, Counter()
    for row in values:
        reason = (
            "public_aggregation"
            if row["Source"] != "Manual"
            else "non_english"
            if row["Language"] != "en"
            else "unverified_creator"
            if row["Created by"] != "Human"
            else "ordinary_spam"
            if row["Type"] == "Spam"
            else None
        )
        if reason:
            exclusions[reason] += 1
            continue
        if not isinstance(row["Body"], str):
            raise ValueError("PhishFuzzer body must be literal text")
        item = record(row["Body"], int(row["Type"] == "Phishing"), "phishfuzzer_manual_email")
        if item is None:
            raise ValueError("Empty or oversized eligible PhishFuzzer body")
        candidates.append(item)
        lineage.setdefault(item["message_id"], []).append(row["No."])
    rows, conflicts = deduplicate(candidates)
    return (
        rows,
        lineage,
        {
            "publisher_rows": len(values),
            "manual_rows": len(manual),
            "eligible_rows_before_deduplication": len(candidates),
            "exclusions": dict(exclusions),
            "exact_conflicts": conflicts,
            "unique_rows": len(rows),
        },
    )


def prepare(root, model, training_data, source_file, nest=Path("data/nest-external-0.16.0")):
    root, model, training_data, source_file, nest = map(
        Path, [root, model, training_data, source_file, nest]
    )
    if root.exists():
        raise ValueError("Preserve the first PhishFuzzer cohort")
    if source_file.stat().st_size != SOURCE["bytes"] or sha256(source_file) != SOURCE["sha256"]:
        raise ValueError("PhishFuzzer publisher size or checksum changed")
    fitted = json.loads((model / "manifest.json").read_text())
    training = json.loads((training_data / "splits/manifest.json").read_text())
    if (
        sha256(model / "pipeline.joblib") != fitted["model_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted["dataset_sha256"]
        or sha256(training_data / "splits/manifest.json") != fitted["split_manifest_sha256"]
        or training["group_overlap"] != 0
    ):
        raise ValueError("PhishFuzzer frozen model or fitting snapshot changed")
    references = dict(training["evaluation_references"])
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("PhishFuzzer protected reference changed")
    for path in [
        training_data / "processed/messages.csv",
        Path("data/processed/messages.csv"),
        Path("data/broader-0.4.0/processed/messages.csv"),
        Path("data/broader-0.6.0/processed/messages.csv"),
        Path("data/roman-urdu-external/messages.csv"),
        nest / "messages.csv",
    ]:
        references[str(path)] = sha256(path)
    nest_manifest = json.loads((nest / "manifest.json").read_text())
    if references[str(nest / "messages.csv")] != nest_manifest["messages_sha256"]:
        raise ValueError("Protected NEST cohort changed")
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("PhishFuzzer protected reference changed")
    candidates, lineage, counts = source_rows(source_file.read_bytes())
    rows, _, exclusions, _ = regroup(
        [row for path in references for row in read_csv(path)], candidates, []
    )
    classes = dict(Counter(row["label"] for row in rows))
    groups = dict(Counter(label for _, label in {(row["group_id"], row["label"]) for row in rows}))
    if any(
        classes.get(label, 0) < MINIMUM_CLASS_ROWS or groups.get(label, 0) < 10
        for label in ["0", "1"]
    ):
        raise ValueError("Insufficient separate PhishFuzzer bodies or groups")
    root.mkdir(parents=True)
    shutil.copy2(source_file, root / "source.json")
    write_csv(root / "messages.csv", rows)
    write_json(
        root / "source-records.json",
        {row["message_id"]: lineage[row["message_id"]] for row in rows},
    )
    result = {
        **SOURCE,
        "source_counts": counts,
        "quarantine": exclusions,
        "retained_rows": len(rows),
        "retained_class_counts": classes,
        "class_group_counts": groups,
        "messages_sha256": sha256(root / "messages.csv"),
        "lineage_sha256": sha256(root / "source-records.json"),
        "references": references,
        "frozen_model": fitted,
        "preparation_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "preparation_code_sha256": sha256(Path(__file__)),
        "preprocessing_sha256": sha256(Path(__file__).with_name("intent_features.py")),
        "quarantine_code_sha256": sha256(Path(__file__).with_name("intent_data.py")),
        "input_policy": (
            "Literal body only; sender, subject, URL metadata, annotations and labels excluded."
        ),
        "selection_policy": (
            "Original seeds with Source=Manual, Language=en, Created by=Human; "
            "Valid=0, Phishing=1. Spam excluded. No generated variants."
        ),
        "role": "Reserved separate-publisher manual English email check; never fitted or scored.",
        "limitations": [
            "Publisher provenance and labels are not independently adjudicated here.",
            "Small convenience sample; latent sender/campaign relationships may remain.",
            "Some labels need sender, URL or attachment context beyond the message body.",
            "Public encoder pretraining overlap is not independently audited.",
            "Text-only convenience sample; genuine device screenshots remain required.",
        ],
    }
    write_json(root / "manifest.json", result)
    return result


def evaluate(root, model, training_data, output, suite, device="cpu"):
    root, model, training_data, output, suite = map(
        Path, [root, model, training_data, output, suite]
    )
    if output.exists() or (root / "predictions").exists():
        raise ValueError("Preserve the first PhishFuzzer predictions")
    cohort = json.loads((root / "manifest.json").read_text())
    fitted = MessageModel(model, device=device)
    if (
        any(fitted.manifest.get(key) != cohort["frozen_model"].get(key) for key in MODEL_KEYS)
        or sha256(training_data / "splits/manifest.json")
        != fitted.manifest["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted.manifest["dataset_sha256"]
        or sha256(root / "source.json") != SOURCE["sha256"]
        or sha256(root / "messages.csv") != cohort["messages_sha256"]
        or sha256(root / "source-records.json") != cohort["lineage_sha256"]
        or sha256(Path(__file__)) != cohort["preparation_code_sha256"]
        or sha256(Path(__file__).with_name("intent_features.py")) != cohort["preprocessing_sha256"]
        or sha256(Path(__file__).with_name("intent_data.py")) != cohort["quarantine_code_sha256"]
    ):
        raise ValueError("PhishFuzzer frozen model, code or input changed")
    for path, expected in cohort["references"].items():
        if sha256(path) != expected:
            raise ValueError("PhishFuzzer protected reference changed")
    summary = json.loads(suite.read_text())
    if (
        summary["model_sha256"] != fitted.manifest["model_sha256"]
        or "phishfuzzer" in summary["checks"]
    ):
        raise ValueError("PhishFuzzer suite mismatch or first result already included")
    predictions = root / "predictions" / fitted.manifest["model_version"] / "text.json"
    report = text_report(fitted, root / "messages.csv", predictions, output)
    rows, scores = read_csv(root / "messages.csv"), json.loads(predictions.read_text())
    selected = {}
    for index in sorted(range(len(rows)), key=lambda i: rows[i]["message_id"]):
        selected.setdefault((rows[index]["group_id"], rows[index]["label"]), index)
    representatives = sorted(selected.values())
    report["group_representatives"] = metrics(
        [int(rows[i]["label"]) for i in representatives],
        [scores[i]["score"] for i in representatives],
        fitted.manifest["threshold"],
    )
    (tn, fp), (fn, tp) = report["confusion_matrix"]
    report.update(
        {
            **{
                key: cohort[key]
                for key in [
                    "record",
                    "paper",
                    "selection_policy",
                    "input_policy",
                    "limitations",
                    "retained_class_counts",
                    "class_group_counts",
                ]
            },
            "cohort_manifest_sha256": sha256(root / "manifest.json"),
            "role": "First frozen separate-publisher manual English email check; never fitted.",
            "wilson_95_intervals": {
                "precision": wilson(tp, tp + fp),
                "recall": wilson(tp, tp + fn),
                "false_positive_rate": wilson(fp, fp + tn),
            },
            "interval_note": "Uncertainty diagnostic; agreed point-estimate targets unchanged.",
        }
    )
    write_json(output, report)
    targets = json.loads(Path("message/acceptance.json").read_text())
    summary["checks"]["phishfuzzer"] = passes(report, targets)
    summary["checks"]["phishfuzzer_group_representatives"] = passes(
        report["group_representatives"], targets
    )
    summary["report_sha256"]["phishfuzzer"] = sha256(output)
    summary["numerical_targets_met"] = all(summary["checks"].values())
    summary["release_status"] = (
        "pending_independent_review"
        if summary["numerical_targets_met"]
        else "failed_numerical_targets"
    )
    summary["notes"].append(report["role"])
    write_json(suite, summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ["root", "model", "training-data", "source-file"]:
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--nest", type=Path, default=Path("data/nest-external-0.16.0"))
    score = commands.add_parser("evaluate")
    for name in ["root", "model", "training-data", "output", "suite"]:
        score.add_argument("--" + name, type=Path, required=True)
    score.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    options = vars(parser.parse_args())
    action = options.pop("command")
    print(json.dumps({"prepare": prepare, "evaluate": evaluate}[action](**options), indent=2))
