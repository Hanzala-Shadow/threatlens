"""Checksum-verified corpus preparation and campaign-aware group splitting."""

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from datasketch import MinHash, MinHashLSH
from sklearn.model_selection import StratifiedGroupKFold

from message.extraction import TEXT_LIMIT, normalize
from message.model import sha256

SOURCES = [
    {
        "name": "Nazario.csv",
        "url": "https://zenodo.org/records/8339691/files/Nazario.csv",
        "md5": "4022d055bb7cf8602f30f768f652e91e",
        "keep_label": "1",
        "source": "nazario_phishing",
    },
    {
        "name": "Enron.csv",
        "url": "https://zenodo.org/records/8339691/files/Enron.csv",
        "md5": "10489e0fdcc8af6fe62135c689367d40",
        "keep_label": "0",
        "source": "enron_legitimate",
    },
]
FIELDS = ["message_id", "text", "label", "source", "group_id"]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def template(text):
    value = text.lower()
    value = re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+", " address ", value)
    value = re.sub(r"\d+", " number ", value)
    return " ".join(re.findall(r"\w+", value))


def shingles(text):
    words = template(text).split()
    return {" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))}


def group_rows(rows):
    """Transitive groups for normalized templates and verified MinHash candidates."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    lsh, templates, supplied, sets = MinHashLSH(threshold=0.75, num_perm=128), {}, {}, []
    for i, row in enumerate(rows):
        key = template(row["text"])
        duplicate = templates.get(key)
        if duplicate is not None:
            union(i, duplicate)
        else:
            templates[key] = i
        if row.get("group_id"):
            group = row["group_id"]
            if group in supplied:
                union(i, supplied[group])
            supplied[group] = i
        if duplicate is not None:
            # Equal templates have equal shingles; their first representative already links
            # every possible MinHash neighbour. Keep supplied-group unions above intact.
            sets.append(sets[duplicate])
            continue
        tokens = shingles(row["text"])
        sets.append(tokens)
        signature = MinHash(num_perm=128, seed=42)
        signature.update_batch([token.encode() for token in sorted(tokens)])
        for candidate in lsh.query(signature):
            j = int(candidate)
            if len(tokens & sets[j]) / max(1, len(tokens | sets[j])) >= 0.85:
                union(i, j)
        lsh.insert(str(i), signature)
    for i, row in enumerate(rows):
        row["group_id"] = "group-" + rows[root(i)]["message_id"][:20]
    return rows


def split_rows(rows):
    labels = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    folds = list(
        StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42).split(
            np.zeros(len(rows)), labels, groups
        )
    )
    test, validation = set(folds[0][1]), set(folds[1][1])
    result = {"train": [], "validation": [], "test": []}
    for i, row in enumerate(rows):
        result["test" if i in test else "validation" if i in validation else "train"].append(row)
    memberships = {name: {r["group_id"] for r in part} for name, part in result.items()}
    if any(
        memberships[a] & memberships[b]
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    ):
        raise ValueError("Group leakage")
    if any({int(r["label"]) for r in part} != {0, 1} for part in result.values()):
        raise ValueError("Both classes are required in every split; obtain more independent groups")
    return result


def read_csv(path):
    csv.field_size_limit(16 * 1024 * 1024)
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare(root):
    root = Path(root)
    rows, provenance, seen, conflicts = [], [], {}, set()
    for source in SOURCES:
        path = root / "raw" / source["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with (
                urllib.request.urlopen(source["url"], timeout=120) as response,
                path.open("wb") as out,
            ):
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > 64 * 1024 * 1024:
                        raise ValueError("Source exceeds expected size")
                    out.write(chunk)
        if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != source["md5"]:
            raise ValueError("Source checksum mismatch")
        provenance.append({**source, "sha256": sha256(path)})
        for row in read_csv(path):
            if row.get("label") != source["keep_label"]:
                continue
            text = normalize(
                "\n".join([row.get("subject", "") or "", row.get("body", "") or ""]).strip()
            )
            if not text.strip() or len(text.encode()) > TEXT_LIMIT:
                continue
            exact = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()
            if exact in seen:
                if seen[exact]["label"] != source["keep_label"]:
                    conflicts.add(exact)
                continue
            record = dict(
                message_id=exact,
                text=text,
                label=source["keep_label"],
                source=source["source"],
                group_id="",
            )
            seen[exact] = record
            rows.append(record)
    rows = sorted(
        [r for r in rows if r["message_id"] not in conflicts], key=lambda r: r["message_id"]
    )
    group_rows(rows)
    write_csv(root / "processed/messages.csv", rows)
    splits = split_rows(rows)
    for name, values in splits.items():
        write_csv(root / f"splits/{name}.csv", values)
    manifest = {
        "seed": 42,
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "grouping": "normalized templates; 5-word Jaccard >=0.85; MinHash 128 candidates",
        "group_overlap": 0,
        "conflicting_exact_duplicates_removed": len(conflicts),
        "sources": provenance,
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(r["label"] for r in part)),
                "groups": len({r["group_id"] for r in part}),
            }
            for name, part in splits.items()
        },
        "limitations": [
            "Historical English email; source and label are confounded.",
            "Campaign IDs are approximated; MinHash may miss near duplicates.",
            "Does not establish performance on modern messages, SMS, or OCR text.",
        ],
    }
    write_json(root / "splits/manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.root), indent=2))
