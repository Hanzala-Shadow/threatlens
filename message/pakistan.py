"""Freeze reviewed regional SMS groups before broader training and evaluation."""

import argparse
import csv
import io
import json
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from message.broader import deduplicate, quarantine, record
from message.data import read_csv, write_csv, write_json
from message.model import sha256
from message.validation import render_screenshots

SOURCE = {
    "name": "pakistan-sms.csv",
    "dataset_id": "pakistan_reviewed_sms_v1",
    "url": "https://raw.githubusercontent.com/rafiyz/Spam-SMS/d3c4fda00b4b1a31d7ab9940a464189db28ba42e/sms.csv",
    "sha256": "4c830e5f522cf232c10123af000a4d0db6f89767cdac3b04c176fd5a2c960770",
    "record": "https://github.com/rafiyz/Spam-SMS",
    "publication": "https://doi.org/10.1155/acis/4685873",
    "authors": "Zaman et al. (2026)",
    "licence": "Public academic research data; no explicit redistribution licence in repository.",
    "annotation": "Paper reports two independent reviewers, adjudication, and Cohen kappa 0.91.",
    "collection_dates": "Not established by the published data description.",
}


def convert(raw):
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not records or set(records[0]) != {"Label", "Messages"}:
        raise ValueError("Unexpected reviewed SMS schema")
    counts = Counter(row["Label"] for row in records)
    if counts != {"Normal": 2999, "Promotional": 1499, "fraud": 1119}:
        raise ValueError("Reviewed SMS class counts do not match the publication")
    rows = [
        record(row["Messages"], int(row["Label"] == "fraud"), "pakistan_" + row["Label"].lower())
        for row in records
    ]
    rows.sort(key=lambda row: row["source"] if row else "")
    rows, conflicts = deduplicate(rows)
    return rows, {"published_class_counts": dict(counts), "exact_label_conflicts": conflicts}


def holdout(rows):
    labels = [int(row["label"]) for row in rows]
    groups = [row["group_id"] for row in rows]
    fitting, testing = next(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            np.zeros(len(rows)), labels, groups
        )
    )
    fitting, testing = [rows[i] for i in fitting], [rows[i] for i in testing]
    for key in ["group_id", "message_id"]:
        if {row[key] for row in fitting} & {row[key] for row in testing}:
            raise ValueError("Reviewed SMS holdout leakage")
    if any({int(row["label"]) for row in part} != {0, 1} for part in [fitting, testing]):
        raise ValueError("Reviewed SMS groups require both classes in fitting and holdout")
    return fitting, testing


def prepare(root, reference, model_version, per_class=30):
    root, reference = Path(root), Path(reference)
    if (root / "manifest.json").exists():
        raise ValueError("Use a new reviewed dataset directory to preserve the frozen cohort")
    raw = root / "raw" / SOURCE["name"]
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        with urllib.request.urlopen(SOURCE["url"], timeout=90) as response:
            content = response.read(4 * 1024 * 1024 + 1)
        if len(content) > 4 * 1024 * 1024:
            raise ValueError("Reviewed source exceeds size limit")
        raw.write_bytes(content)
    if sha256(raw) != SOURCE["sha256"]:
        raise ValueError("Reviewed source checksum mismatch")
    candidates, accounting = convert(raw.read_bytes())
    reference_paths = [
        reference,
        Path("data/independent/messages.csv"),
        Path("data/independent/ordinary-spam.csv"),
        Path("data/splits/test.csv"),
    ]
    references = [row for path in reference_paths for row in read_csv(path)]
    candidates, exclusions = quarantine(references, candidates)
    fitting, testing = holdout(candidates)
    evaluation = root / "evaluation"
    binary = [row for row in testing if row["source"] != "pakistan_promotional"]
    promotional = [
        dict(row, label="promotional") for row in testing if row["source"] == "pakistan_promotional"
    ]
    write_csv(root / "training.csv", fitting)
    write_csv(evaluation / "messages.csv", binary)
    write_csv(evaluation / "ordinary-spam.csv", promotional)
    screenshot_info = render_screenshots(
        evaluation, binary, per_class, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    evidence = {
        "source": SOURCE,
        "dataset_id": SOURCE["dataset_id"],
        "conversion": accounting,
        "reference_sha256": sha256(reference),
        "overlap_references": {str(path): sha256(path) for path in reference_paths},
        "excluded_reference_or_conflicting_rows": exclusions,
        "reference_group_overlap": 0,
        "training_holdout_group_overlap": 0,
        "split": "First of five stratified group folds; seed 42; frozen before new fitting.",
        "frozen_for_model_version": model_version,
        "label_review": SOURCE["annotation"] + " No new ThreatLens human reannotation claimed.",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "limitations": [
            "Approximate campaign grouping can miss duplicates.",
            "Publisher annotation and consent claims have not received a new independent audit.",
            "Collection dates and repository redistribution licence remain unresolved.",
            "Rendered screenshots are controlled Latin-script inputs, not genuine device captures.",
            "Paired renderings share a message and are not independent observations.",
            "The historical Mendeley benchmark remains unchanged with its original labels.",
        ],
    }
    write_json(
        evaluation / "manifest.json",
        {
            **evidence,
            "binary_class_counts": dict(Counter(row["label"] for row in binary)),
            "binary_groups": len({row["group_id"] for row in binary}),
            "ordinary_spam_rows": len(promotional),
            "messages_sha256": sha256(evaluation / "messages.csv"),
            "ordinary_spam_sha256": sha256(evaluation / "ordinary-spam.csv"),
            "screenshots_sha256": sha256(evaluation / "screenshots.json"),
            "screenshots": screenshot_info,
            "use": (
                "Frozen group holdout; never fit features, classifier, or threshold on these rows."
            ),
        },
    )
    manifest = {
        **evidence,
        "training_sha256": sha256(root / "training.csv"),
        "training_class_counts": dict(Counter(row["label"] for row in fitting)),
        "training_source_counts": dict(Counter(row["source"] for row in fitting)),
        "evaluation_manifest_sha256": sha256(evaluation / "manifest.json"),
        "evaluation_class_counts": dict(Counter(row["label"] for row in binary)),
        "evaluation_promotional_rows": len(promotional),
    }
    write_json(root / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/pakistan"))
    parser.add_argument(
        "--reference", type=Path, default=Path("data/broader-0.4.0/processed/messages.csv")
    )
    parser.add_argument("--model-version", default="message-0.6.0")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.reference, args.model_version), indent=2))
