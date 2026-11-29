"""Fail-closed checks for a private, DVC-restored message training snapshot.

This module emits counts and hashes only. It never prints or saves message bodies.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

FIELDS = ["message_id", "text", "label", "source", "group_id"]
PARTITIONS = ("train", "validation", "test")
WEAK_SOURCES = {"nus_weak_negative", "finee_weak_negative"}


def _allow_large_csv_fields():
    """Permit long message bodies after the frozen input hashes are checked."""
    limit = sys.maxsize
    while limit > 131072:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10
    raise RuntimeError("Unable to set a CSV field limit above Python's default")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty input: {path}")
    _allow_large_csv_fields()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected columns in {path}")
        for number, row in enumerate(reader, start=2):
            if None in row or any(not isinstance(row[key], str) or not row[key].strip() for key in FIELDS):
                raise ValueError(f"Missing or malformed field in {path} at row {number}")
            if row["label"] not in {"0", "1"}:
                raise ValueError(f"Invalid label in {path} at row {number}")
            yield row


def validate(root, expected_dataset=None, expected_split_manifest=None):
    root = Path(root)
    manifest_path = root / "splits/manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Missing split manifest")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_split_manifest and manifest_hash != expected_split_manifest:
        raise ValueError("Frozen split manifest changed")
    if manifest.get("group_overlap") != 0 or set(manifest.get("splits", {})) != set(PARTITIONS):
        raise ValueError("Invalid split manifest or nonzero group overlap")

    processed = root / "processed/messages.csv"
    dataset_hash = _sha(processed) if processed.is_file() else None
    if dataset_hash != manifest.get("dataset_sha256") or (
        expected_dataset and dataset_hash != expected_dataset
    ):
        raise ValueError("Processed dataset checksum mismatch")
    processed_rows = {}
    for row in _rows(processed):
        if row["message_id"] in processed_rows:
            raise ValueError("Duplicate processed message ID")
        processed_rows[row["message_id"]] = row

    all_ids, role_groups, result = set(), {}, {}
    for name in PARTITIONS:
        path = root / "splits" / f"{name}.csv"
        expected = manifest["splits"][name]
        if not path.is_file() or _sha(path) != expected.get("sha256"):
            raise ValueError(f"{name} split checksum mismatch")
        counts, sources, groups = Counter(), Counter(), set()
        for row in _rows(path):
            message_id = row["message_id"]
            if message_id in all_ids or message_id not in processed_rows:
                raise ValueError(f"Duplicate or unregistered {name} message ID")
            if row != processed_rows[message_id]:
                raise ValueError(f"{name} row differs from processed snapshot")
            all_ids.add(message_id)
            groups.add(row["group_id"])
            counts[row["label"]] += 1
            sources[f'{row["source"]}:{row["label"]}'] += 1
            if name != "train" and row["source"] in WEAK_SOURCES:
                raise ValueError("Weak-labelled source in gold validation or test")
        if set(counts) != {"0", "1"}:
            raise ValueError(f"{name} lacks both classes")
        if dict(counts) != expected.get("class_counts"):
            raise ValueError(f"{name} class counts changed")
        if expected.get("groups") != len(groups):
            raise ValueError(f"{name} group count changed")
        if "source_class_counts" in expected and dict(sources) != expected["source_class_counts"]:
            raise ValueError(f"{name} source membership changed")
        role_groups[name] = groups
        result[name] = {"rows": sum(counts.values()), "groups": len(groups), "class_counts": dict(counts)}

    for i, left in enumerate(PARTITIONS):
        for right in PARTITIONS[i + 1 :]:
            if role_groups[left] & role_groups[right]:
                raise ValueError(f"Group leakage between {left} and {right}")

    for reference, expected_hash in manifest.get("evaluation_references", {}).items():
        path = Path(reference)
        if not path.is_file() or _sha(path) != expected_hash:
            raise ValueError(f"Protected evaluation reference changed: {reference}")

    diagnostic = manifest.get("conversation_development", {})
    if diagnostic.get("rows"):
        path = root / "development-conversations.csv"
        if not path.is_file() or _sha(path) != diagnostic.get("sha256"):
            raise ValueError("Weak development checksum mismatch")
        diagnostic_groups, diagnostic_ids, diagnostic_sources = set(), set(), Counter()
        for row in _rows(path):
            if row["label"] != "0" or row["source"] not in WEAK_SOURCES:
                raise ValueError("Invalid weak development row")
            message_id = row["message_id"]
            if message_id in diagnostic_ids or message_id in all_ids:
                raise ValueError("Duplicate or split-overlapping weak development ID")
            if row != processed_rows.get(message_id):
                raise ValueError("Weak development row differs from processed snapshot")
            diagnostic_ids.add(message_id)
            diagnostic_groups.add(row["group_id"])
            diagnostic_sources[row["source"]] += 1
        if (len(diagnostic_ids) != diagnostic["rows"] or
            dict(diagnostic_sources) != diagnostic.get("source_counts") or any(
            diagnostic_groups & groups for groups in role_groups.values()
        )):
            raise ValueError("Weak development size or group leakage")
    else:
        diagnostic_ids = set()

    if all_ids | diagnostic_ids != set(processed_rows):
        raise ValueError("Unaccounted processed rows")

    return {
        "status": "passed",
        "dataset_sha256": dataset_hash,
        "split_manifest_sha256": manifest_hash,
        "partitions": result,
        "protected_reference_count": len(manifest.get("evaluation_references", {})),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--expected-dataset")
    parser.add_argument("--expected-split-manifest")
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.data, args.expected_dataset, args.expected_split_manifest),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
