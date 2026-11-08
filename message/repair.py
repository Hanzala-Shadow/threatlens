"""Prepare financial-message training coverage with separate frozen evaluations."""

import argparse
import csv
import io
import json
import shutil
import subprocess
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from message.broader import conversation_split, deduplicate, record
from message.data import read_csv, split_rows, write_csv, write_json
from message.external import REFERENCES, exclude_reference
from message.model import sha256
from message.validation import render_screenshots

REVISION = "e3e359d8e2fd31c95a5948d7559ffdc7310bc17c"
FINTECH = {
    "author": "Kaif Anwar",
    "record": "https://github.com/Kaif-Anwar/Fraud-Detection-System-Roman-Urdu",
    "revision": REVISION,
    "licence": "No explicit redistribution licence; private research only.",
    "labels": "Author labels: 0 safe notification, 1 scam/fraud.",
    "limitations": "University data; collection, generation, consent and annotation unverified.",
}
SOURCES = [
    {
        **FINTECH,
        "name": "pakistani_fintech_sms_30k_diverse.csv",
        "sha256": "c74dcca01ea3bb388e4567720e62cc3eba0b9de160794f793052081abc8bb1a8",
        "role": "training and development only",
        "text_column": "Message",
        "label_column": "Label",
        "counts": {"0": 25500, "1": 4500},
    },
    {
        **FINTECH,
        "name": "pakistani_fintech_sms_dataset.csv",
        "sha256": "b25e0fb5b8b923fb9329f01f9da77992010bbb36b7ba8c0f1ecdcdac790cb085",
        "role": "new evaluation only; never fitting or selection",
        "text_column": "text",
        "label_column": "label",
        "counts": {"0": 3061, "1": 1939},
    },
]
for source in SOURCES:
    source["url"] = (
        "https://raw.githubusercontent.com/Kaif-Anwar/Fraud-Detection-System-Roman-Urdu/"
        + REVISION
        + "/"
        + source["name"]
    )
EXAIS = {
    "record": "https://github.com/AbayomiAlli/SMS-Spam-Dataset",
    "authors": "Onashoga, Abayomi-Alli, Sodiya and Ojo (2015)",
    "url": "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip",
    "sha256": "5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222",
    "licence": "Public consented research corpus; no explicit redistribution licence.",
    "role": "HAM-only external false-positive check; SPAM is not a phishing label.",
}
BASE = Path("data/broader-0.6.0")
OLD_TESTS = [
    BASE / "splits/test.csv",
    Path("data/splits/test.csv"),
    Path("data/independent/messages.csv"),
    Path("data/independent/ordinary-spam.csv"),
    Path("data/pakistan/evaluation/messages.csv"),
    Path("data/pakistan/evaluation/ordinary-spam.csv"),
    Path("data/roman-urdu-external/messages.csv"),
]


def download(source):
    with urllib.request.urlopen(source["url"], timeout=90) as response:
        raw = response.read(8 * 1024 * 1024 + 1)
    import hashlib

    if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("Repair source checksum or size mismatch")
    return raw


def fintech_records(raw, source, training):
    values = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not values or set(values[0]) != {source["text_column"], source["label_column"]}:
        raise ValueError("Unexpected financial source schema")
    if Counter(row[source["label_column"]] for row in values) != source["counts"]:
        raise ValueError("Financial source class counts changed")
    rows = []
    for row in values:
        label = int(row[source["label_column"]])
        name = ("fintech_fraud" if label else "fintech_safe") if training else "fintech_external"
        item = record(row[source["text_column"]], label, name)
        if item is None:
            raise ValueError("Empty or oversized financial message")
        rows.append(item)
    return deduplicate(rows)


def exais_records(raw):
    """Discard contact/time metadata; first rows are data, not headers."""
    rows, counts, files = [], Counter(), 0
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(info.file_size for info in archive.infolist()) > 8 * 1024 * 1024:
            raise ValueError("ExAIS expanded archive exceeds size limit")
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".csv"):
                continue
            files += 1
            content = archive.read(name)
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1252")
            for row in csv.reader(io.StringIO(text)):
                if not row or not any(value.strip() for value in row):
                    continue
                if len(row) < 8 or row[6].strip().upper() not in {"HAM", "SPAM"}:
                    raise ValueError("Unexpected ExAIS label or schema")
                label = row[6].strip().upper()
                counts[label] += 1
                if label != "HAM":
                    continue
                body = list(row[7:])
                while body and not body[-1].strip():
                    body.pop()
                if len(body) > 1 and body[-1].strip().upper() in {"HAM", "SPAM"}:
                    body.pop()
                item = record(",".join(body), 0, "exais_legitimate")
                if item is None:
                    raise ValueError("Empty or oversized ExAIS body")
                rows.append(item)
    if files != 20 or counts != {"HAM": 2890, "SPAM": 2350}:
        raise ValueError("ExAIS counts differ from the publication")
    rows, conflicts = deduplicate(rows)
    return rows, {"published_counts": dict(counts), "exact_conflicts": conflicts}


def cap_groups(rows, maximum=10, prefixes=("fintech_",)):
    counts, retained = Counter(), []
    for row in sorted(rows, key=lambda r: r["message_id"]):
        if row["source"].startswith(prefixes):
            if counts[row["group_id"]] >= maximum:
                continue
            counts[row["group_id"]] += 1
        retained.append(row)
    return retained


def prepare(root):
    root = Path(root)
    if root.exists():
        raise ValueError("Use a new repair dataset directory to preserve frozen evidence")
    original = json.loads((BASE / "splits/manifest.json").read_text())
    if sha256(BASE / "processed/messages.csv") != original["dataset_sha256"]:
        raise ValueError("Original training corpus changed")
    for name, info in original["splits"].items():
        if sha256(BASE / f"splits/{name}.csv") != info["sha256"]:
            raise ValueError("Original training split changed")
    raw_training, raw_evaluation = [download(source) for source in SOURCES]
    training, train_conflicts = fintech_records(raw_training, SOURCES[0], True)
    external, eval_conflicts = fintech_records(raw_evaluation, SOURCES[1], False)
    negatives, negative_info = exais_records(download(EXAIS))
    previous_paths = [Path(p) for p in REFERENCES] + [Path("data/roman-urdu-external/messages.csv")]
    previous = [row for path in previous_paths for row in read_csv(path)]
    external, external_check = exclude_reference(previous, external + negatives)
    financial = [r for r in external if r["source"] == "fintech_external"]
    negative_test = [r for r in external if r["source"] == "exais_legitimate"]
    if {r["label"] for r in financial} != {"0", "1"} or not negative_test:
        raise ValueError("New evaluation cohorts lack required classes")
    print(
        json.dumps(
            {
                "frozen_financial_rows": len(financial),
                "exais_rows": len(negative_test),
                "overlap_check": external_check,
            }
        ),
        flush=True,
    )
    candidates = (
        read_csv(BASE / "splits/train.csv")
        + read_csv(BASE / "splits/validation.csv")
        + read_csv(BASE / "development-conversations.csv")
        + training
    )
    candidates, exact_conflicts = deduplicate(candidates)
    references = [r for path in OLD_TESTS for r in read_csv(path)] + external
    clean, training_check = exclude_reference(references, candidates)
    clean = cap_groups(clean)
    explicit = [r for r in clean if r["source"] != "nus_weak_negative"]
    explicit_groups = {r["group_id"] for r in explicit}
    weak = [
        r
        for r in clean
        if r["source"] == "nus_weak_negative" and r["group_id"] not in explicit_groups
    ]
    weak, diagnostic = conversation_split(weak)
    parts = split_rows(explicit)
    parts["train"] += weak
    rows = sorted(explicit + weak + diagnostic, key=lambda r: r["message_id"])
    root.mkdir(parents=True)
    for source, content in zip(SOURCES, [raw_training, raw_evaluation], strict=True):
        path = root / "raw" / source["name"]
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    # The ExAIS ZIP is not retained: it includes sender/contact metadata that is unnecessary here.
    write_csv(root / "processed/messages.csv", rows)
    for name, values in parts.items():
        write_csv(root / f"splits/{name}.csv", values)
    write_csv(root / "development-conversations.csv", diagnostic)
    evaluation = root / "evaluation"
    write_csv(evaluation / "messages.csv", financial)
    write_csv(evaluation / "ordinary-spam.csv", [])
    write_csv(root / "exais/messages.csv", negative_test)
    screenshots = render_screenshots(
        evaluation, financial, 30, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    refs = {str(path): sha256(path) for path in OLD_TESTS}
    refs.update(
        {
            str(evaluation / "messages.csv"): sha256(evaluation / "messages.csv"),
            str(evaluation / "ordinary-spam.csv"): sha256(evaluation / "ordinary-spam.csv"),
            str(root / "exais/messages.csv"): sha256(root / "exais/messages.csv"),
        }
    )
    manifest = {
        "seed": 42,
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "sources": [*SOURCES, EXAIS],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "base_manifest_sha256": sha256(BASE / "splits/manifest.json"),
        "new_source_exact_conflicts": {"training": train_conflicts, "external": eval_conflicts},
        "combined_exact_conflicts": exact_conflicts,
        "new_evaluation_overlap": external_check,
        "training_quarantine": training_check,
        "evaluation_references": refs,
        "group_overlap": 0,
        "grouping": "Shared-contact templates, supplied groups, MinHash128 5-word Jaccard >=0.85",
        "training_weight_policy": {"fintech_": 5.0, "nus_weak_negative": 0.5},
        "financial_group_cap": 10,
        "conversation_development": {
            "rows": len(diagnostic),
            "sha256": sha256(root / "development-conversations.csv"),
        },
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(r["label"] for r in values)),
                "source_class_counts": dict(
                    Counter(r["source"] + ":" + r["label"] for r in values)
                ),
                "groups": len({r["group_id"] for r in values}),
            }
            for name, values in parts.items()
        },
        "exais": {**negative_info, "retained_rows": len(negative_test)},
        "limitations": [
            "Financial source collection/generation, labels, and redistribution rights unverified.",
            "Financial evaluation is a separate author file, without a separate collection audit.",
            "Previous Roman Urdu, SMS, regional and email cohorts are observed regression sets.",
            "No old or new external evaluation messages are used for fitting or selection.",
            "ExAIS supplies a negative-only false-positive check, not phishing recall evidence.",
            "Approximate campaign grouping can miss related templates.",
        ],
    }
    write_json(root / "splits/manifest.json", manifest)
    write_json(
        evaluation / "manifest.json",
        {
            "dataset_id": "fintech_external_v1",
            "source": SOURCES[1],
            "reference_sha256": original["dataset_sha256"],
            "binary_class_counts": dict(Counter(r["label"] for r in financial)),
            "binary_groups": len({r["group_id"] for r in financial}),
            "messages_sha256": sha256(evaluation / "messages.csv"),
            "ordinary_spam_sha256": sha256(evaluation / "ordinary-spam.csv"),
            "screenshots_sha256": sha256(evaluation / "screenshots.json"),
            "screenshots": screenshots,
            "overlap_check": external_check,
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "label_review": "Publisher labels; no independent annotation audit claimed.",
            "benchmark_role": "new publisher-labelled financial source holdout",
            "frozen_for_model_version": "message-0.7.0",
            "limitations": manifest["limitations"]
            + ["Controlled paired renderings, not phone captures."],
            "use": "Frozen before fitting message-0.7.0; never fit or select on these messages.",
        },
    )
    return manifest


def prepare_observed(root, prepared):
    """Retire an observed benchmark into development while preserving new holdouts."""
    from message.external import SOURCE as ROMAN_SOURCE

    root, prepared = Path(root), Path(prepared)
    if root.exists():
        raise ValueError("Use a new dataset directory for the reclassified source")
    prior = json.loads((prepared / "splits/manifest.json").read_text())
    for name, info in prior["splits"].items():
        if sha256(prepared / f"splits/{name}.csv") != info["sha256"]:
            raise ValueError("Prior repair split changed")
    observed = Path("data/roman-urdu-external")
    observed_manifest = json.loads((observed / "manifest.json").read_text())
    if sha256(observed / "messages.csv") != observed_manifest["messages_sha256"]:
        raise ValueError("Observed Roman Urdu source changed")
    protected = {
        name: digest
        for name, digest in prior["evaluation_references"].items()
        if name != str(observed / "messages.csv")
    }
    protected[str(prepared / "splits/test.csv")] = sha256(prepared / "splits/test.csv")
    for name, digest in protected.items():
        if sha256(name) != digest:
            raise ValueError("Protected holdout changed")
    references = [r for name in protected for r in read_csv(name)]
    candidates = (
        read_csv(prepared / "splits/train.csv")
        + read_csv(prepared / "splits/validation.csv")
        + read_csv(prepared / "development-conversations.csv")
        + [dict(r, source="roman_training") for r in read_csv(observed / "messages.csv")]
    )
    candidates, conflicts = deduplicate(candidates)
    clean, accounting = exclude_reference(references, candidates)
    clean = cap_groups(clean, prefixes=("fintech_", "roman_training"))
    explicit = [r for r in clean if r["source"] != "nus_weak_negative"]
    explicit_groups = {r["group_id"] for r in explicit}
    weak = [
        r
        for r in clean
        if r["source"] == "nus_weak_negative" and r["group_id"] not in explicit_groups
    ]
    weak, diagnostic = conversation_split(weak)
    parts = split_rows(explicit)
    parts["train"] += weak
    rows = sorted(explicit + weak + diagnostic, key=lambda r: r["message_id"])
    root.mkdir(parents=True)
    write_csv(root / "processed/messages.csv", rows)
    for name, values in parts.items():
        write_csv(root / f"splits/{name}.csv", values)
    write_csv(root / "development-conversations.csv", diagnostic)
    shutil.copytree(prepared / "evaluation", root / "evaluation")
    shutil.copytree(prepared / "exais", root / "exais")
    for name in ["messages.csv", "ordinary-spam.csv"]:
        protected[str(root / "evaluation" / name)] = sha256(root / "evaluation" / name)
    protected[str(root / "exais/messages.csv")] = sha256(root / "exais/messages.csv")
    manifest = {
        **prior,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "base_manifest_sha256": sha256(prepared / "splits/manifest.json"),
        "sources": [*prior["sources"], ROMAN_SOURCE],
        "observed_source_reclassified": {
            "source": ROMAN_SOURCE,
            "original_manifest_sha256": sha256(observed / "manifest.json"),
            "original_messages_sha256": observed_manifest["messages_sha256"],
            "reason": "Prior benchmark was observed and failed; now training/development only.",
            "policy": "Never report whole-corpus fitting scores as independent acceptance.",
        },
        "combined_exact_conflicts": conflicts,
        "training_quarantine": accounting,
        "evaluation_references": protected,
        "training_weight_policy": {
            "fintech_": 5.0,
            "roman_training": 5.0,
            "nus_weak_negative": 0.5,
        },
        "roman_group_cap": 10,
        "conversation_development": {
            "rows": len(diagnostic),
            "sha256": sha256(root / "development-conversations.csv"),
        },
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(r["label"] for r in values)),
                "source_class_counts": dict(
                    Counter(r["source"] + ":" + r["label"] for r in values)
                ),
                "groups": len({r["group_id"] for r in values}),
            }
            for name, values in parts.items()
        },
        "limitations": [
            "Observed Roman Urdu corpus is reclassified training/development, not acceptance data.",
            "New financial and ExAIS holdout content and selection remain unchanged and unscored.",
            "Prior email/SMS/regional tests and both previous internal tests remain excluded.",
            "Author labels, source rights, and genuine-device image quality require review.",
            "Approximate campaign grouping can miss related templates.",
        ],
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "original_frozen_manifest_sha256": sha256(prepared / "evaluation/manifest.json"),
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "frozen_for_model_version": "message-0.8.0",
            "use": "Original holdout frozen before the first repair; never fitting or selection.",
            "limitations": manifest["limitations"]
            + [
                "Financial holdout is a separate file of the same author as added training.",
                "Controlled paired renderings are not genuine device captures.",
            ],
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/repair-0.7.0"))
    parser.add_argument("--from-repair", type=Path)
    args = parser.parse_args()
    result = (
        prepare_observed(args.root, args.from_repair) if args.from_repair else prepare(args.root)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
