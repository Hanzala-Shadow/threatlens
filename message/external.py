"""Freeze and audit an additional source against an already fitted model."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from message.broader import deduplicate, record
from message.data import group_rows, read_csv, write_csv, write_json
from message.evaluate import metrics
from message.features import contact_canonicalize
from message.model import sha256

SOURCE = {
    "dataset_id": "roman_urdu_external_v1",
    "title": "Roman Urdu Phishing SMS Dataset for Smishing Detection Research",
    "author": "Ghufran Siddiq",
    "record": "https://zenodo.org/records/21810885",
    "url": "https://zenodo.org/records/21810885/files/phishing_dataset_1000.xlsx?download=1",
    "publication_date": "2026-08-05",
    "licence": "CC BY 4.0 (Zenodo API metadata)",
    "md5": "c75f4d913d9e83da4da1e60e5b095593",
    "sha256": "3b5bd433e772943271021d4c46dcee34deb91e524a72be559780b3b488dd9319",
    "annotation": "Publisher labels; collection and independent annotation audit not established.",
}
REFERENCES = [
    "data/broader-0.6.0/processed/messages.csv",
    "data/broader-0.4.0/processed/messages.csv",
    "data/processed/messages.csv",
    "data/independent/messages.csv",
    "data/independent/ordinary-spam.csv",
    "data/pakistan/training.csv",
    "data/pakistan/evaluation/messages.csv",
    "data/pakistan/evaluation/ordinary-spam.csv",
]


def workbook_records(raw):
    """Read literal source cells only; do not evaluate formulas or use normalized text."""
    if hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        raise ValueError("External workbook checksum mismatch")
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(info.file_size for info in archive.infolist()) > 2 * 1024 * 1024:
            raise ValueError("External workbook exceeds expanded size limit")
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(t.text or "" for t in item.findall(".//s:t", ns))
                for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", ns)
            ]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        values = []
        for row in sheet.findall("s:sheetData/s:row", ns):
            cells = {}
            for cell in row.findall("s:c", ns):
                if cell.find("s:f", ns) is not None:
                    raise ValueError("Unexpected formula in external data")
                value = cell.find("s:v", ns)
                text = "" if value is None else value.text
                if cell.get("t") == "s":
                    text = strings[int(text)]
                elif cell.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                cells[re.sub(r"[0-9]", "", cell.get("r"))] = text
            values.append(cells)
    expected = {
        "A": "ID",
        "B": "Raw_text",
        "C": "Labels",
        "D": "Source_Type",
        "E": "Normalized_text",
    }
    if not values or values[0] != expected or len(values) != 1001:
        raise ValueError("Unexpected external workbook schema or size")
    if Counter(r["C"] for r in values[1:]) != {"0": 595, "1": 405}:
        raise ValueError("External labels differ from published counts")
    rows, categories = [], {}
    for value in values[1:]:
        row = record(value["B"], int(value["C"]), SOURCE["dataset_id"])
        if row is None:
            raise ValueError("Empty or oversized external message")
        if value["D"].startswith("Phishing - ") != (value["C"] == "1"):
            raise ValueError("External category and label disagree")
        rows.append(row)
        categories[row["message_id"]] = value["D"]
    rows, conflicts = deduplicate(rows)
    if conflicts or len(rows) != 1000:
        raise ValueError("Unexpected duplicate or conflicting external messages")
    return rows, categories


def exclude_reference(reference, candidates, normalizer=contact_canonicalize):
    """Join supplied groups and contact-normalized templates before excluding overlaps."""
    combined = [dict(row, text=normalizer(row["text"])) for row in reference + candidates]
    group_rows(combined)
    known = {r["group_id"] for r in combined[: len(reference)]}
    grouped = combined[len(reference) :]
    labels = {}
    for row in grouped:
        labels.setdefault(row["group_id"], set()).add(row["label"])
    conflicts = {group for group, values in labels.items() if len(values) > 1}
    retained = [
        dict(row, group_id=grouped_row["group_id"])
        for row, grouped_row in zip(candidates, grouped, strict=True)
        if grouped_row["group_id"] not in known | conflicts
    ]
    return retained, {
        "reference_rows": len(reference),
        "reference_overlap_rows_removed": sum(r["group_id"] in known for r in grouped),
        "conflicting_group_rows_removed": sum(r["group_id"] in conflicts for r in grouped),
        "remaining_reference_group_overlap": 0,
        "method": "Shared contacts; templates and supplied groups; MinHash128/Jaccard >=0.85",
    }


def verify_training(training_data, model):
    training_data = Path(training_data)
    split = training_data / "splits/manifest.json"
    if (
        sha256(split) != model["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != model["dataset_sha256"]
        or json.loads(split.read_text())["group_overlap"] != 0
        or training_data.as_posix() != "data/broader-0.6.0"
    ):
        raise ValueError("Frozen model training references do not match")
    return sha256(split)


def verify_postfit(root, manifest, model, training_data):
    evidence = manifest["post_fit_evaluation"]
    split_hash = verify_training(training_data, model)
    if (
        evidence["model_sha256"] != model["model_sha256"]
        or evidence["threshold"] != model["threshold"]
        or evidence["model_version"] != model["model_version"]
        or set(manifest["overlap_references"]) != set(REFERENCES)
        or any(sha256(p) != h for p, h in manifest["overlap_references"].items())
    ):
        raise ValueError("Post-fit evaluation references changed")
    candidates, _ = workbook_records((Path(root) / "raw/source.xlsx").read_bytes())
    reference = [row for path in REFERENCES for row in read_csv(path)]
    clean, accounting = exclude_reference(reference, candidates)
    if clean != read_csv(Path(root) / "messages.csv") or accounting != manifest["overlap_check"]:
        raise ValueError("Post-fit cohort does not match recomputed overlap exclusion")
    return split_hash


def prepare(root, model_path, training_data):
    from message.validation import render_screenshots

    root, model_path = Path(root), Path(model_path)
    if root.exists():
        raise ValueError("Use a new directory to preserve the frozen external cohort")
    model = json.loads((model_path / "manifest.json").read_text())
    verify_training(training_data, model)
    if sha256(model_path / "pipeline.joblib") != model["model_sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    with urllib.request.urlopen(SOURCE["url"], timeout=90) as response:
        raw = response.read(200001)
    if len(raw) > 200000:
        raise ValueError("External download exceeds size limit")
    candidates, categories = workbook_records(raw)
    reference = [row for path in REFERENCES for row in read_csv(path)]
    clean, accounting = exclude_reference(reference, candidates)
    (root / "raw").mkdir(parents=True)
    (root / "raw/source.xlsx").write_bytes(raw)
    write_csv(root / "messages.csv", clean)
    write_csv(root / "ordinary-spam.csv", [])
    write_json(
        root / "categories.json", {r["message_id"]: categories[r["message_id"]] for r in clean}
    )
    images = render_screenshots(
        root, clean, 30, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    manifest = {
        "dataset_id": SOURCE["dataset_id"],
        "source": SOURCE,
        "source_columns": ["ID", "Raw_text", "Labels", "Source_Type", "Normalized_text"],
        "input_column": "Raw_text",
        "missing_advertised_column": "Template_ID",
        "label_review": SOURCE["annotation"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "reference_sha256": model["dataset_sha256"],
        "overlap_references": {p: sha256(p) for p in REFERENCES},
        "overlap_check": accounting,
        "binary_class_counts": dict(Counter(r["label"] for r in clean)),
        "binary_groups": len({r["group_id"] for r in clean}),
        "groups_per_class": {
            label: len({r["group_id"] for r in clean if r["label"] == label})
            for label in ["0", "1"]
        },
        "messages_sha256": sha256(root / "messages.csv"),
        "ordinary_spam_sha256": sha256(root / "ordinary-spam.csv"),
        "categories_sha256": sha256(root / "categories.json"),
        "screenshots_sha256": sha256(root / "screenshots.json"),
        "screenshots": images,
        "post_fit_evaluation": {
            "model_version": model["model_version"],
            "model_sha256": model["model_sha256"],
            "threshold": model["threshold"],
            "selection": "All non-overlapping groups; no fitting, selection, or threshold changes.",
            "group_summary": "First content hash per group, chosen before scoring.",
        },
        "use": "External evaluation only, frozen after model fitting and before scoring.",
        "limitations": [
            "Roman Urdu/English adds distribution shift; performance is source specific.",
            "Collection method, dates, authenticity, and independent annotation not established.",
            "Advertised Template_ID is absent; approximate grouping can miss related templates.",
            "Publisher normalized text, label, ID, and source type are never model inputs.",
            "Controlled paired renderings are not independent messages or genuine phone captures.",
            "Passing an additional dataset would not prove the absence of overfitting.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def summarize(root, report_path):
    root, report_path = Path(root), Path(report_path)
    report = json.loads(report_path.read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if sha256(root / "categories.json") != manifest["categories_sha256"]:
        raise ValueError("Frozen category checksum mismatch")
    categories = json.loads((root / "categories.json").read_text())
    rows = read_csv(root / "messages.csv")
    predictions = json.loads(
        (root / "predictions" / report["model_version"] / "text.json").read_text()
    )
    by_id = {row["message_id"]: row for row in predictions}

    def score(part):
        return metrics(
            [int(row["label"]) for row in part],
            [by_id[row["message_id"]]["score"] for row in part],
            report["threshold"],
        )

    representatives = {}
    for row in sorted(rows, key=lambda r: r["message_id"]):
        representatives.setdefault(row["group_id"], row)
    report["group_representatives"] = score(list(representatives.values()))
    report["source_categories"] = {
        category: score([r for r in rows if categories[r["message_id"]] == category])
        for category in sorted(set(categories.values()))
    }
    report["interpretation"] = (
        "Additional source test of the unchanged model. No training or threshold adjustment used "
        "these observations. Group representatives reduce repeated-template influence. Results "
        "cannot establish absence of overfitting or generalization to all messages."
    )
    write_json(report_path, report)
    return report


def publish(root, model_path, report_path):
    """Store the new cohort and audit reference; link the existing fitted model."""
    import mlflow
    from dvc.repo import Repo
    from mlflow.tracking import MlflowClient

    from message.publish import authenticated_storage
    from message.validation import track_evaluation

    root, model_path, report_path = Path(root), Path(model_path), Path(report_path)
    username = os.environ.get("MLFLOW_TRACKING_USERNAME")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if username != "Hanzala-Shadow" or not password:
        raise ValueError("Configure private project credentials at runtime")
    model = json.loads((model_path / "manifest.json").read_text())
    report = json.loads(report_path.read_text())
    if (
        report["model_sha256"] != model["model_sha256"]
        or report["threshold"] != model["threshold"]
        or sha256(root / "manifest.json") != report["dataset_manifest_sha256"]
        or "group_representatives" not in report
    ):
        raise ValueError("External evidence does not match the frozen model and cohort")
    publication_path = report_path.with_name(report_path.stem + "-publication.json")
    if publication_path.exists():
        raise ValueError("External publication evidence already exists")
    mlflow.set_tracking_uri("https://dagshub.com/Hanzala-Shadow/threatlens.mlflow")
    model_run = model["mlflow_run_id"]
    run_id = track_evaluation(report_path, model_run)
    client = MlflowClient()
    for channel in ["text", "screenshots", "group_representatives"]:
        for key in ["precision", "recall", "false_positive_rate"]:
            value = report[channel].get(key)
            if value is not None:
                client.log_metric(model_run, "additional_external_" + channel + "_" + key, value)
    client.set_tag(model_run, "additional_external_status", report["acceptance_status"])
    client.set_tag(model_run, "additional_external_run_id", run_id)
    client.log_artifact(model_run, str(report_path), artifact_path="verification")
    targets = [str(root), "data/broader-0.4.0"]
    with authenticated_storage(Path.cwd(), username, password):
        with Repo(Path.cwd()) as repo:
            repo.add(targets)
            uploaded = repo.push(targets=targets, remote="dagshub", jobs=2)
            if repo.status(targets=targets, cloud=True, remote="dagshub"):
                raise RuntimeError("External dataset storage is not synchronized")
    publication = {
        "dataset_id": SOURCE["dataset_id"],
        "model_version": model["model_version"],
        "model_sha256": model["model_sha256"],
        "model_run_id": model_run,
        "validation_run_id": run_id,
        "uploaded_objects": uploaded,
        "synchronized_targets": targets,
        "dvc_synchronization": "passed",
        "runtime_credentials_removed": not Path(".dvc/config.local").exists(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_manifest_sha256": sha256(root / "manifest.json"),
        "report_sha256": sha256(report_path),
        "unchanged_model_artifact": sha256(model_path / "pipeline.joblib") == model["model_sha256"],
    }
    write_json(publication_path, publication)
    client.log_artifact(run_id, str(publication_path), artifact_path="publication")
    return publication


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "summarize", "publish"])
    parser.add_argument("--root", type=Path, default=Path("data/roman-urdu-external"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/message-0.6.0"))
    parser.add_argument("--training-data", type=Path, default=Path("data/broader-0.6.0"))
    parser.add_argument(
        "--report", type=Path, default=Path("artifacts/roman-urdu-validation-0.6.0.json")
    )
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.root, args.model, args.training_data)
    elif args.command == "summarize":
        result = summarize(args.root, args.report)
    else:
        result = publish(args.root, args.model, args.report)
    print(json.dumps(result, indent=2, allow_nan=False))
