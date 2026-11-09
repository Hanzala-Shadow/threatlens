"""Reserve a new publisher-labelled financial-message source before the retry."""

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import urllib.request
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
    "record": "https://data.mendeley.com/datasets/znsk27yk3h/2",
    "url": (
        "https://data.mendeley.com/public-files/datasets/znsk27yk3h/files/"
        "d8cdbed5-0c31-4010-82e7-ed432c4bc313/file_downloaded"
    ),
    "authors": "Al Rafi Ahmed and Gazi Faizul Islam (2025)",
    "title": "Financial scams detection dataset, version 2",
    "licence": "CC-BY-4.0 (publisher file metadata)",
    "bytes": 47442,
    "sha256": "58ec802e4de8768643e3be0badbaedb3ae5017a273e8f3898e72f6a29cbc96ad",
    "class_counts": {"scam": 310, "ham": 213},
}


def source_rows(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    values = list(reader)
    if reader.fieldnames != ["label", "message"] or any(
        set(row) != {"label", "message"} or row["message"] is None for row in values
    ):
        raise ValueError("Unexpected financial source schema")
    if Counter(row["label"] for row in values) != SOURCE["class_counts"]:
        raise ValueError("Financial source publisher labels changed")
    eligible = [
        row
        for row in values
        if sum(ch.isalpha() for ch in row["message"]) >= 5
        and all(ord(ch) < 128 for ch in row["message"] if ch.isalpha())
    ]
    candidates = [
        record(row["message"], int(row["label"] == "scam"), "bangladesh_latin") for row in eligible
    ]
    if any(row is None for row in candidates):
        raise ValueError("Empty or oversized financial source message")
    rows, conflicts = deduplicate(candidates)
    return rows, {
        "latin_rows": len(eligible),
        "exact_conflicts": conflicts,
        "unique_latin_rows": len(rows),
        "publisher_rows": len(values),
    }


def prepare(root, base):
    root, base = Path(root), Path(base)
    if root.exists():
        raise ValueError("Preserve the first financial cohort snapshot")
    previous = json.loads((base / "splits/manifest.json").read_text())
    references = dict(previous["evaluation_references"])
    for path in [
        base / "processed/messages.csv",
        Path("data/processed/messages.csv"),
        Path("data/broader-0.4.0/processed/messages.csv"),
        Path("data/broader-0.6.0/processed/messages.csv"),
        Path("data/roman-urdu-external/messages.csv"),
        Path("data/malawi-external-0.13.0/messages.csv"),
    ]:
        references[str(path)] = sha256(path)
    if references[str(base / "processed/messages.csv")] != previous["dataset_sha256"]:
        raise ValueError("Financial cohort base snapshot changed")
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Financial cohort prior reference changed")
    request = urllib.request.Request(
        SOURCE["url"], headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read(SOURCE["bytes"] + 1)
    if len(raw) != SOURCE["bytes"] or hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        raise ValueError("Financial publisher file checksum or size changed")
    candidates, source_counts = source_rows(raw)
    retained, _, exclusions, _ = regroup(
        [row for path in references for row in read_csv(path)], candidates, []
    )
    counts = dict(Counter(row["label"] for row in retained))
    groups = dict(
        Counter(label for _, label in sorted({(r["group_id"], r["label"]) for r in retained}))
    )
    if any(counts.get(label, 0) < 20 or groups.get(label, 0) < 10 for label in ["0", "1"]):
        raise ValueError("Insufficient unoverlapped financial source classes or groups")
    root.mkdir(parents=True)
    (root / "source.csv").write_bytes(raw)
    write_csv(root / "messages.csv", retained)
    manifest = {
        **SOURCE,
        "source_counts": source_counts,
        "exclusions": exclusions,
        "retained_rows": len(retained),
        "retained_class_counts": counts,
        "class_group_counts": groups,
        "messages_sha256": sha256(root / "messages.csv"),
        "references": references,
        "base_manifest_sha256": sha256(base / "splits/manifest.json"),
        "preparation_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "preprocessing_sha256": sha256(Path(__file__).with_name("intent_features.py")),
        "quarantine_code_sha256": sha256(Path(__file__).with_name("intent_data.py")),
        "role": (
            "Separate publisher Latin-script financial messages, "
            "reserved before 0.14.0 retry fitting."
        ),
        "label_policy": "scam=1; ham=0; Latin-script subset selected before any predictions.",
        "group_policy": (
            "Preserve mixed-label campaign groups; remove only exact projected conflicts "
            "and prior overlaps."
        ),
        "limitations": [
            "Latin script is not manual verification of English language.",
            (
                "Publisher describes consented, anonymized, manually labelled financial messages; "
                "collection and annotation are unaudited here."
            ),
            "Scam labels cover financial fraud beyond credential phishing.",
            "Encoder pretraining contamination and missed related campaigns remain possible.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def evaluate(root, model, training_data, output, suite, device="cpu"):
    root, training_data, output, suite = map(Path, [root, training_data, output, suite])
    if output.exists() or (root / "predictions.json").exists():
        raise ValueError("Preserve the first financial cohort predictions")
    cohort = json.loads((root / "manifest.json").read_text())
    fitted = MessageModel(model) if device == "cpu" else MessageModel(model, device=device)
    training = json.loads((training_data / "splits/manifest.json").read_text())
    if (
        sha256(training_data / "splits/manifest.json") != fitted.manifest["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted.manifest["dataset_sha256"]
        or training["evaluation_references"].get(
            cohort.get("protected_reference_path", str(root / "messages.csv"))
        )
        != cohort["messages_sha256"]
        or sha256(root / "messages.csv") != cohort["messages_sha256"]
        or sha256(root / "source.csv") != SOURCE["sha256"]
        or cohort["preprocessing_sha256"] != fitted.manifest.get("intent_preprocessing_sha256")
        or (
            cohort.get("frozen_model_sha256")
            and cohort["frozen_model_sha256"] != fitted.manifest["model_sha256"]
        )
    ):
        raise ValueError("Financial cohort or its pre-fit protection changed")
    for path, expected in cohort["references"].items():
        if sha256(path) != expected:
            raise ValueError("Financial cohort prior reference changed")
    summary = json.loads(suite.read_text())
    if (
        summary["model_sha256"] != fitted.manifest["model_sha256"]
        or "bangladesh" in summary["checks"]
    ):
        raise ValueError("Financial cohort suite mismatch or result already included")
    result = text_report(fitted, root / "messages.csv", root / "predictions.json", output)
    rows, predictions = (
        read_csv(root / "messages.csv"),
        json.loads((root / "predictions.json").read_text()),
    )
    representatives = {}
    for i, row in enumerate(rows):
        key = (row["group_id"], row["label"])
        if (
            key not in representatives
            or row["message_id"] < rows[representatives[key]]["message_id"]
        ):
            representatives[key] = i
    chosen = sorted(representatives.values(), key=lambda i: rows[i]["message_id"])
    grouped = metrics(
        [int(rows[i]["label"]) for i in chosen],
        [predictions[i]["score"] for i in chosen],
        fitted.manifest["threshold"],
    )
    result.update(
        {
            key: cohort[key]
            for key in [
                "role",
                "record",
                "limitations",
                "retained_class_counts",
                "class_group_counts",
            ]
        }
    )
    result["group_representatives"] = grouped
    result["representative_policy"] = (
        "First content hash per campaign and label, selected independently of scores."
    )
    result["cohort_manifest_sha256"] = sha256(root / "manifest.json")
    write_json(output, result)
    targets = json.loads(Path("message/acceptance.json").read_text())
    summary["checks"]["bangladesh"] = passes(result, targets)
    summary["checks"]["bangladesh_group_representatives"] = passes(grouped, targets)
    summary["report_sha256"]["bangladesh"] = sha256(output)
    summary["numerical_targets_met"] = all(summary["checks"].values())
    summary["release_status"] = (
        "pending_independent_review"
        if summary["numerical_targets_met"]
        else "failed_numerical_targets"
    )
    summary["notes"].append(cohort["role"])
    write_json(suite, summary)
    return result


def regression_copy(source, destination, model, training_data):
    source, destination, model, training_data = map(
        Path, [source, destination, model, training_data]
    )
    if destination.exists():
        raise ValueError("Preserve the financial regression's first predictions")
    original = json.loads((source / "manifest.json").read_text())
    fitted = json.loads((model / "manifest.json").read_text())
    training = json.loads((training_data / "splits/manifest.json").read_text())
    protected = str(source / "messages.csv")
    if (
        sha256(model / "pipeline.joblib") != fitted["model_sha256"]
        or sha256(training_data / "splits/manifest.json") != fitted["split_manifest_sha256"]
        or sha256(training_data / "processed/messages.csv") != fitted["dataset_sha256"]
        or training["evaluation_references"].get(protected) != original["messages_sha256"]
        or sha256(source / "messages.csv") != original["messages_sha256"]
        or sha256(source / "source.csv") != SOURCE["sha256"]
    ):
        raise ValueError("Financial regression snapshot or pre-fit protection changed")
    for path, expected in [
        *original["references"].items(),
        *training["evaluation_references"].items(),
    ]:
        if sha256(path) != expected:
            raise ValueError("Financial regression protected reference changed")
    destination.mkdir(parents=True)
    for name in ["messages.csv", "source.csv"]:
        shutil.copy2(source / name, destination / name)
    result = {
        **original,
        "original_manifest_sha256": sha256(source / "manifest.json"),
        "protected_reference_path": protected,
        "frozen_model_sha256": fitted["model_sha256"],
        "role": (
            "Observed separate-source Bangladesh financial regression; unchanged and never fitted."
        ),
        "references": {**original["references"], **training["evaluation_references"]},
    }
    write_json(destination / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for option in ["root", "base"]:
        prep.add_argument("--" + option, type=Path, required=True)
    score = commands.add_parser("evaluate")
    for option in ["root", "model", "training-data", "output", "suite"]:
        score.add_argument("--" + option, type=Path, required=True)
    score.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    regression = commands.add_parser("regression")
    for option in ["from-root", "root", "model", "training-data"]:
        regression.add_argument("--" + option, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "regression":
        args["source"], args["destination"] = args.pop("from_root"), args.pop("root")
    print(
        json.dumps(
            {"prepare": prepare, "evaluate": evaluate, "regression": regression_copy}[command](
                **args
            ),
            indent=2,
        )
    )
