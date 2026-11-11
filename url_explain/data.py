"""Prepare PhiUSIIL for offline lexical modeling."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import tldextract
from sklearn.model_selection import StratifiedGroupKFold

from .urls import NORMALIZER_VERSION, normalize_url

SEED = 42
SOURCE = "uci-phiusiil-967"
LABELS = {"0": 1, "1": 0}
COLUMNS = ("url", "label", "source", "domain_group")
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
PSL_VERSION = f"tldextract-{version('tldextract')}-bundled-private"
EXTRACT = tldextract.TLDExtract(
    cache_dir=None, suffix_list_urls=(), include_psl_private_domains=True,
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def domain_group(url):
    host = urlsplit(url).hostname
    return EXTRACT(host).top_domain_under_public_suffix or host


def clean_rows(rows):
    labels = {}
    counts = Counter()
    for row in rows:
        if row.get("label") not in LABELS:
            raise ValueError("Unexpected source label")
        try:
            url = normalize_url(row.get("URL") or "")
        except ValueError:
            counts["invalid"] += 1
            continue
        label = LABELS[row["label"]]
        if url in labels:
            counts["duplicate"] += 1
            if labels[url] != label:
                labels[url] = None
        else:
            labels[url] = label
    counts["conflicting_urls"] = sum(label is None for label in labels.values())
    cleaned = [
        (url, label, SOURCE, domain_group(url))
        for url, label in sorted(labels.items()) if label is not None
    ]
    return cleaned, dict(counts)


def split_indices(rows):
    labels = [row[1] for row in rows]
    groups = [row[3] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [list(held) for _, held in splitter.split(labels, labels, groups)]
    partitions = {"train": sum(folds[:5], []), "validation": folds[5], "test": folds[6]}
    domains = set()
    for indices in partitions.values():
        subset = {groups[index] for index in indices}
        if domains & subset or {labels[index] for index in indices} != {0, 1}:
            raise ValueError("Split must contain both classes and have disjoint domain groups")
        domains.update(subset)
    return partitions


def prepare(source, output):
    if source.suffix.lower() == ".zip":
        import io

        with ZipFile(source) as archive, archive.open(CSV_NAME) as stream:
            rows, excluded = clean_rows(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    else:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows, excluded = clean_rows(csv.DictReader(stream))
    partitions = split_indices(rows)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": SOURCE, "source_sha256": sha256(source), "label_mapping": LABELS,
        "seed": SEED, "method": "StratifiedGroupKFold (5/1/1 of seven folds)",
        "normalizer_version": NORMALIZER_VERSION, "suffix_list_version": PSL_VERSION,
        "excluded": excluded, "domain_overlap": 0, "splits": {},
    }
    for name, indices in partitions.items():
        path = output / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows[index] for index in sorted(indices))
        manifest["splits"][name] = {
            "sha256": sha256(path),
            "class_counts": dict(Counter(rows[index][1] for index in indices)),
            "groups": len({rows[index][3] for index in indices}),
        }
    write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
