"""Freeze human-translated Malawian SMS against an already fitted model."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from message.broader import deduplicate, record
from message.data import read_csv, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import MessageModel, sha256
from message.validation import passes
from message.verify_repair import text_report

SOURCE = {
    "record": "https://zenodo.org/records/14607454",
    "url": (
        "https://zenodo.org/api/records/14607454/files/SMS_Fraud_Chichewa_Dataset_SM.xlsx/content"
    ),
    "authors": "Amelia Taylor and Amoss Robert (2025)",
    "title": "SMS Fraud Classification dataset for Chichewa",
    "licence": "CC-BY-4.0 (Zenodo API metadata)",
    "bytes": 144191,
    "md5": "f3199e0d0ac120cf128b714ee686caa4",
    "sha256": "4f83cfaab196f8fab3bdbf9c89e15313ddaa889da066335fcc2f35cc6b3f487a",
}
SHEETS = {
    "D_HT": ("sheet2.xml", "malawi_human", {"fraud": 338, "normal": 338}),
    "telcoSMS_HT": ("sheet5.xml", "malawi_telco", {"normal": 148}),
}


def workbook_rows(raw):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 2 * 1024 * 1024:
            raise ValueError("Malawi workbook exceeds expanded size limit")
        strings = [
            "".join(t.text or "" for t in item.findall(".//s:t", ns))
            for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", ns)
        ]
        names = [
            item.get("name")
            for item in ET.fromstring(archive.read("xl/workbook.xml")).findall(
                "s:sheets/s:sheet", ns
            )
        ]
        if names[1:2] != ["D_HT"] or names[4:5] != ["telcoSMS_HT"]:
            raise ValueError("Malawi source sheet order changed")
        records, counts = [], {}
        for name, (file, source, expected) in SHEETS.items():
            cells = []
            sheet = ET.fromstring(archive.read("xl/worksheets/" + file))
            for row in sheet.findall("s:sheetData/s:row", ns):
                values = {}
                for cell in row.findall("s:c", ns):
                    if cell.find("s:f", ns) is not None:
                        raise ValueError("Unexpected formula in Malawi source")
                    value = cell.find("s:v", ns)
                    text = "" if value is None else value.text
                    if cell.get("t") == "s":
                        text = strings[int(text)]
                    elif cell.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                    if text:
                        values[re.sub(r"[0-9]", "", cell.get("r"))] = text
                if values:
                    cells.append(values)
            if not cells or cells[0] != {"A": "ID", "B": "Text", "C": "Label"}:
                raise ValueError("Unexpected Malawi header")
            rows = cells[1:]
            if (
                any(set(row) != {"A", "B", "C"} for row in rows)
                or Counter(row["C"] for row in rows) != expected
                or len({row["A"] for row in rows}) != len(rows)
            ):
                raise ValueError("Malawi publisher rows or labels changed")
            counts[name] = dict(Counter(row["C"] for row in rows))
            for row in rows:
                item = record(row["B"], int(row["C"] == "fraud"), source)
                if item is None:
                    raise ValueError("Empty or oversized Malawi message")
                records.append(item)
    return records, counts


def model_identity(model):
    model = Path(model)
    manifest = json.loads((model / "manifest.json").read_text())
    if sha256(model / "pipeline.joblib") != manifest["model_sha256"]:
        raise ValueError("Frozen Malawi evaluation model changed")
    return {
        key: manifest[key]
        for key in [
            "model_version",
            "model_sha256",
            "threshold",
            "split_manifest_sha256",
            "dataset_sha256",
        ]
    }


def prepare(root, model, training_data):
    root, training_data = Path(root), Path(training_data)
    if root.exists():
        raise ValueError("Preserve the first Malawi cohort snapshot")
    frozen = model_identity(model)
    split = training_data / "splits/manifest.json"
    processed = training_data / "processed/messages.csv"
    if (
        sha256(split) != frozen["split_manifest_sha256"]
        or sha256(processed) != frozen["dataset_sha256"]
    ):
        raise ValueError("Malawi evaluation training snapshot mismatch")
    training = json.loads(split.read_text())
    references = dict(training["evaluation_references"])
    for path in [
        processed,
        Path("data/processed/messages.csv"),
        Path("data/broader-0.4.0/processed/messages.csv"),
        Path("data/broader-0.6.0/processed/messages.csv"),
    ]:
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Malawi prior observation reference changed")
    with urllib.request.urlopen(SOURCE["url"], timeout=60) as response:
        raw = response.read(SOURCE["bytes"] + 1)
    if (
        len(raw) != SOURCE["bytes"]
        or hashlib.md5(raw, usedforsecurity=False).hexdigest() != SOURCE["md5"]
        or hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]
    ):
        raise ValueError("Malawi workbook checksum or size mismatch")
    candidates, counts = workbook_rows(raw)
    candidates, conflicts = deduplicate(candidates)
    retained, overlap = exclude_reference(
        [row for path in references for row in read_csv(path)],
        candidates,
        normalizer=financial_contact,
    )
    for source, labels in [("malawi_human", {"0", "1"}), ("malawi_telco", {"0"})]:
        if {r["label"] for r in retained if r["source"] == source} != labels:
            raise ValueError("Required Malawi evaluation population missing")
    root.mkdir(parents=True)
    (root / "source.xlsx").write_bytes(raw)
    write_csv(root / "messages.csv", retained)
    manifest = {
        **SOURCE,
        "frozen_model": frozen,
        "preparation_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "publisher_counts": counts,
        "label_policy": "fraud=1; normal=0; human translations only; retain telecom negatives.",
        "exact_conflicts": conflicts,
        "overlap": overlap,
        "retained_rows": len(retained),
        "class_counts": dict(Counter(row["label"] for row in retained)),
        "source_counts": dict(Counter(row["source"] for row in retained)),
        "messages_sha256": sha256(root / "messages.csv"),
        "references": references,
        "training_manifest_path": str(split),
        "role": "Post-fit, separate-source human-translated English SMS; never fitted.",
        "limitations": [
            "Human translation changes the original Chichewa language distribution.",
            "Publisher fraud labels cover financial scams beyond credential phishing.",
            "Publisher collection/annotation are not an independent ThreatLens label audit.",
            "Related campaigns and public encoder-pretraining contamination may remain.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def evaluate(root, model, output, suite, device="cpu"):
    root, output, suite = Path(root), Path(output), Path(suite)
    predictions = root / "predictions.json"
    if output.exists() or predictions.exists():
        raise ValueError("Preserve the first Malawi predictions")
    manifest = json.loads((root / "manifest.json").read_text())
    if model_identity(model) != manifest["frozen_model"]:
        raise ValueError("Model changed after Malawi cohort freeze")
    if (
        sha256(root / "source.xlsx") != SOURCE["sha256"]
        or sha256(root / "messages.csv") != manifest["messages_sha256"]
        or sha256(manifest["training_manifest_path"])
        != manifest["frozen_model"]["split_manifest_sha256"]
    ):
        raise ValueError("Frozen Malawi inputs changed")
    for path, expected in manifest["references"].items():
        if sha256(path) != expected:
            raise ValueError("Malawi prior observation reference changed")
    summary = json.loads(suite.read_text())
    if (
        summary["model_sha256"] != manifest["frozen_model"]["model_sha256"]
        or "malawi" in summary["checks"]
    ):
        raise ValueError("Malawi suite mismatch or result already included")
    fitted = MessageModel(model) if device == "cpu" else MessageModel(model, device=device)
    result = text_report(fitted, root / "messages.csv", predictions, output)
    from message.evaluate import metrics

    rows, scores = read_csv(root / "messages.csv"), json.loads(predictions.read_text())
    if [row["message_id"] for row in rows] != [row["message_id"] for row in scores]:
        raise ValueError("Malawi prediction order mismatch")
    populations = {}
    for source in ["malawi_human", "malawi_telco"]:
        selected = [i for i, row in enumerate(rows) if row["source"] == source]
        populations[source] = metrics(
            [int(rows[i]["label"]) for i in selected],
            [scores[i]["score"] for i in selected],
            fitted.manifest["threshold"],
        )
    result.update({key: manifest[key] for key in ["role", "record", "limitations", "class_counts"]})
    result["cohort_manifest_sha256"] = sha256(root / "manifest.json")
    result["populations"] = populations
    write_json(output, result)
    targets = json.loads(Path("message/acceptance.json").read_text())
    summary["checks"]["malawi"] = passes(result, targets)
    summary["checks"]["malawi_human"] = passes(populations["malawi_human"], targets)
    summary["checks"]["malawi_telco_false_positives"] = (
        populations["malawi_telco"]["false_positive_rate"] <= targets["false_positive_rate_maximum"]
    )
    summary["report_sha256"]["malawi"] = sha256(output)
    summary["numerical_targets_met"] = all(summary["checks"].values())
    summary["release_status"] = (
        "pending_independent_review"
        if summary["numerical_targets_met"]
        else "failed_numerical_targets"
    )
    summary["notes"].append(manifest["role"])
    write_json(suite, summary)
    return result


def regression_copy(from_root, root, model, training_data):
    source, root, training_data = Path(from_root), Path(root), Path(training_data)
    if root.exists():
        raise ValueError("Preserve the first Malawi regression predictions")
    original = json.loads((source / "manifest.json").read_text())
    frozen = model_identity(model)
    split = training_data / "splits/manifest.json"
    training = json.loads(split.read_text())
    if (
        sha256(split) != frozen["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != frozen["dataset_sha256"]
        or training["group_overlap"] != 0
    ):
        raise ValueError("Malawi regression training proof mismatch")
    protected = str(source / "messages.csv")
    if training["evaluation_references"].get(protected) != original["messages_sha256"]:
        raise ValueError("Original Malawi cohort was not explicitly protected")
    for path, expected in {**original["references"], **training["evaluation_references"]}.items():
        if sha256(path) != expected:
            raise ValueError("Malawi regression reference changed")
    if (
        sha256(source / "messages.csv") != original["messages_sha256"]
        or sha256(source / "source.xlsx") != SOURCE["sha256"]
    ):
        raise ValueError("Original Malawi source changed")
    root.mkdir(parents=True)
    for name in ["messages.csv", "source.xlsx"]:
        shutil.copy2(source / name, root / name)
    result = {
        **original,
        "frozen_model": frozen,
        "training_manifest_path": str(split),
        "original_manifest_sha256": sha256(source / "manifest.json"),
        "protected_reference_path": protected,
        "references": {
            **original["references"],
            str(split): sha256(split),
            str(training_data / "processed/messages.csv"): frozen["dataset_sha256"],
        },
        "role": "Observed separate-source Malawian human-translated regression; never fitted.",
    }
    write_json(root / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for option in ["root", "model", "training-data"]:
        prep.add_argument("--" + option, type=Path, required=True)
    score = commands.add_parser("evaluate")
    for option in ["root", "model", "output", "suite"]:
        score.add_argument("--" + option, type=Path, required=True)
    score.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    regression = commands.add_parser("regression")
    for option in ["from-root", "root", "model", "training-data"]:
        regression.add_argument("--" + option, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print(
        json.dumps(
            {"prepare": prepare, "evaluate": evaluate, "regression": regression_copy}[command](
                **args
            ),
            indent=2,
        )
    )
