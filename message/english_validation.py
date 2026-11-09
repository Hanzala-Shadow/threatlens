"""Reserve a publisher-labelled English source before fitting the next model."""

import argparse
import hashlib
import io
import json
import re
import shutil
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
    "record": "https://zenodo.org/records/15235123",
    "url": "https://zenodo.org/api/records/15235123/files/phishing_nlp_dataset.xlsx/content",
    "author": "Engineering Ingegneria Informatica Spa (2025)",
    "title": "Multiclass NLP Dataset for Phishing and Social Engineering Threat Detection",
    "licence": "CC-BY-4.0 (Zenodo metadata)",
    "bytes": 51291,
    "md5": "7213a3ee515a713f4eee2a6948f1756e",
    "sha256": "651fb58e1a3ff7808aad12eb5a24a44dc0ba95a4f4da356640d17a830dd8bd32",
    "rows": 624,
}
LABELS = {"phishing": 1, "not-malicious general class": 0}
OTHER_LABELS = {"malware", "scareware", "baiting", "pretexting"}
CATEGORY_COUNTS = {
    "phishing": 117,
    "not-malicious general class": 171,
    "scareware": 100,
    "malware": 78,
    "baiting": 80,
    "pretexting": 78,
}


def workbook_rows(raw):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(i.file_size for i in archive.infolist()) > 4 * 1024 * 1024:
            raise ValueError("English workbook exceeds expanded size limit")
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(t.text or "" for t in item.findall(".//s:t", ns))
                for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", ns)
            ]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        records = []
        for row in sheet.findall("s:sheetData/s:row", ns):
            cells = {}
            for cell in row.findall("s:c", ns):
                if cell.find("s:f", ns) is not None:
                    raise ValueError("Unexpected formula in English source")
                value = cell.find("s:v", ns)
                text = "" if value is None else value.text
                if cell.get("t") == "s":
                    text = strings[int(text)]
                elif cell.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                if text:
                    cells[re.sub(r"[0-9]", "", cell.get("r"))] = text
            if cells:
                records.append(cells)
    if not records or records[0] != {"A": "Corpus", "B": "Labels"}:
        raise ValueError("Unexpected English source schema")
    rows, counts, fragmented = [], Counter(), 0
    for value in records[1:]:
        if set(value) not in [{"A"}, {"A", "B"}]:
            raise ValueError("Unexpected English source cells")
        payload = value.get("B", value["A"]).rsplit("\t", 1)
        if len(payload) != 2:
            raise ValueError("Expected literal tab-delimited English text and label")
        text, label = payload[0], payload[1].strip().casefold()
        if label not in LABELS.keys() | OTHER_LABELS:
            raise ValueError("Unexpected English category")
        counts[label] += 1
        if "B" in value:
            fragmented += 1
            continue
        if label in LABELS:
            item = record(text, LABELS[label], "english_external")
            if item is None:
                raise ValueError("Empty or oversized English message")
            rows.append(item)
    return rows, dict(counts), fragmented


def prepare(root, base):
    root, base = Path(root), Path(base)
    if root.exists():
        raise ValueError("Preserve the English cohort snapshot")
    training = json.loads((base / "splits/manifest.json").read_text())
    references = dict(training["evaluation_references"])
    for path in [
        base / "processed/messages.csv",
        Path("data/processed/messages.csv"),
        Path("data/broader-0.4.0/processed/messages.csv"),
        Path("data/broader-0.6.0/processed/messages.csv"),
    ]:
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Prior English-cohort reference changed")
    with urllib.request.urlopen(SOURCE["url"], timeout=60) as response:
        raw = response.read(SOURCE["bytes"] + 1)
    digest = hashlib.md5(raw, usedforsecurity=False).hexdigest()
    if (
        len(raw) != SOURCE["bytes"]
        or digest != SOURCE["md5"]
        or hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]
    ):
        raise ValueError("English workbook checksum or size mismatch")
    candidates, counts, fragmented = workbook_rows(raw)
    if counts != CATEGORY_COUNTS or fragmented != 3:
        raise ValueError("English publisher counts changed")
    candidates, conflicts = deduplicate(candidates)
    retained, overlap = exclude_reference(
        [row for path in references for row in read_csv(path)],
        candidates,
        normalizer=financial_contact,
    )
    if {r["label"] for r in retained} != {"0", "1"}:
        raise ValueError("Both classes required in the reserved English cohort")
    root.mkdir(parents=True)
    (root / "source.xlsx").write_bytes(raw)
    write_csv(root / "messages.csv", retained)
    manifest = {
        **SOURCE,
        "source_sha256": sha256(root / "source.xlsx"),
        "publisher_category_counts": counts,
        "fragmented_rows_excluded_before_scoring": fragmented,
        "workbook_layout": (
            "Corpus/Labels header; tab-delimited payload in A; three A/B fragments excluded."
        ),
        "exact_conflicts": conflicts,
        "overlap": overlap,
        "label_policy": (
            "Phishing=1; NOT-Malicious=0; exclude four other categories before scoring."
        ),
        "retained_rows": len(retained),
        "class_counts": dict(Counter(r["label"] for r in retained)),
        "messages_sha256": sha256(root / "messages.csv"),
        "references": references,
        "role": "Reserved before fitting; separate-source publisher-labelled English evaluation.",
        "limitations": [
            "Collection/generation and independent annotation have not been audited.",
            "Mixed email/SMS-like text does not establish channel-specific device accuracy.",
            "Publisher labels are not independent ThreatLens human review.",
            "Encoder pretraining contamination and missed related templates remain possible.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def evaluate(root, model, training_data, output, suite, device="cpu"):
    root, output, suite = Path(root), Path(output), Path(suite)
    if output.exists() or (root / "predictions.json").exists():
        raise ValueError("Preserve the first English predictions")
    manifest = json.loads((root / "manifest.json").read_text())
    fitted = MessageModel(model) if device == "cpu" else MessageModel(model, device=device)
    if (
        manifest.get("frozen_model_sha256", fitted.manifest["model_sha256"])
        != fitted.manifest["model_sha256"]
    ):
        raise ValueError("English regression copy belongs to another model")
    training = Path(training_data) / "splits/manifest.json"
    if sha256(training) != fitted.manifest["split_manifest_sha256"]:
        raise ValueError("English evaluation training manifest mismatch")
    if sha256(root / "messages.csv") != manifest["messages_sha256"]:
        raise ValueError("Reserved English cohort changed")
    protection = json.loads(training.read_text())["evaluation_references"]
    protected_path = manifest.get("protected_reference_path", str(root / "messages.csv"))
    if protection.get(protected_path) != manifest["messages_sha256"]:
        raise ValueError("English cohort was not protected before fitting")
    for path, expected in manifest["references"].items():
        if sha256(path) != expected:
            raise ValueError("Prior English-cohort reference changed")
    summary = json.loads(suite.read_text())
    if summary["model_sha256"] != fitted.manifest["model_sha256"] or "english" in summary["checks"]:
        raise ValueError("English suite model mismatch or result already included")
    report = text_report(fitted, root / "messages.csv", root / "predictions.json", output)
    report.update({k: manifest[k] for k in ["role", "record", "class_counts", "limitations"]})
    report["cohort_manifest_sha256"] = sha256(root / "manifest.json")
    write_json(output, report)
    targets = json.loads(Path("message/acceptance.json").read_text())
    summary["checks"]["english"] = passes(report, targets)
    summary["report_sha256"]["english"] = sha256(output)
    summary["numerical_targets_met"] = all(summary["checks"].values())
    summary["release_status"] = (
        "pending_independent_review"
        if summary["numerical_targets_met"]
        else "failed_numerical_targets"
    )
    write_json(suite, summary)
    return report


def regression_copy(source, destination, model, training_data):
    source, destination = Path(source), Path(destination)
    model, training_data = Path(model), Path(training_data)
    if destination.exists():
        raise ValueError("Preserve the English regression's first predictions")
    original = json.loads((source / "manifest.json").read_text())
    fitted = json.loads((model / "manifest.json").read_text())
    if sha256(model / "pipeline.joblib") != fitted["model_sha256"]:
        raise ValueError("English regression model changed")
    split = training_data / "splits/manifest.json"
    training = json.loads(split.read_text())
    if (
        sha256(split) != fitted["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted["dataset_sha256"]
        or training["group_overlap"] != 0
    ):
        raise ValueError("English regression training proof mismatch")
    protected = str(source / "messages.csv")
    if training["evaluation_references"].get(protected) != original["messages_sha256"]:
        raise ValueError("Original English cohort was not explicitly protected")
    for path, expected in original["references"].items():
        if sha256(path) != expected:
            raise ValueError("Original English reference changed")
    for path, expected in training["evaluation_references"].items():
        if sha256(path) != expected:
            raise ValueError("Current English regression reference changed")
    for name, expected in [
        ("messages.csv", original["messages_sha256"]),
        ("source.xlsx", original["source_sha256"]),
    ]:
        if sha256(source / name) != expected:
            raise ValueError("Original English cohort changed")
    destination.mkdir(parents=True)
    for name in ["messages.csv", "source.xlsx"]:
        shutil.copy2(source / name, destination / name)
    result = {
        **original,
        "original_manifest_sha256": sha256(source / "manifest.json"),
        "protected_reference_path": protected,
        "frozen_model_sha256": fitted["model_sha256"],
        "role": "Observed separate-source English regression; unchanged and never fitted.",
        "references": {
            **original["references"],
            str(split): sha256(split),
            str(training_data / "processed/messages.csv"): fitted["dataset_sha256"],
        },
    }
    write_json(destination / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--root", type=Path, default=Path("data/english-external-0.12.0"))
    prep.add_argument("--base", type=Path, default=Path("data/paired-0.11.0"))
    score = commands.add_parser("evaluate")
    for option in ["root", "model", "training-data", "output", "suite"]:
        score.add_argument("--" + option, type=Path, required=True)
    score.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    regression = commands.add_parser("regression")
    for option in ["from-root", "root", "model", "training-data"]:
        regression.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.root, args.base)
    elif args.command == "regression":
        result = regression_copy(args.from_root, args.root, args.model, args.training_data)
    else:
        result = evaluate(
            args.root, args.model, args.training_data, args.output, args.suite, args.device
        )
    print(json.dumps(result, indent=2))
