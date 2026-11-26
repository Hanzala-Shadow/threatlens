"""Score a frozen rebuild on dated phishing and curated benign URL cohorts."""

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .data import PSL_VERSION, domain_group, sha256, write_json
from .experiment_warn_only import scores_for
from .model import load_model
from .urls import normalize_url

API_LINK = re.compile(r"^\|\s*\[[^\]]+\]\((https?://.*?)\)\s*\|")
PHISH_SOURCE = "https://github.com/MinhLinhEdu/URLBlaclist_2025-07-01_to_2025-08-26/tree/8003ed8fd3ffa69296a72f586cc9c106d7d57c89"
BENIGN_SOURCE = "https://github.com/public-apis/public-apis/blob/d6dab92da95c003e82e5b32c623bd2ad9d6a017f/README.md"
PHISH_SHA = "61ab34b744c164368cef0b4c0b5df8b2e2389bc42f5d3df3d0fb195c720e2ede"
BENIGN_SHA = "dbbb7fbe3ffaa3566eca9aed0156bf1551ac623c10e868b38715304744f0c45a"


def read_phishing(path):
    timestamps = []
    urls = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["verified"] != "yes":
                raise ValueError("The pinned phishing source must contain only verified records")
            timestamps.append(datetime.fromisoformat(row["submission_time"]))
            urls.append(row["url"])
    return urls, [min(timestamps).isoformat(), max(timestamps).isoformat()]


def read_benign(path):
    return [
        match.group(1) for line in path.read_text(encoding="utf-8").splitlines()
        if (match := API_LINK.match(line))
    ]


def prepare(urls, reserved_domains):
    audit = Counter(source_rows=len(urls))
    eligible = {}
    seen = set()
    for raw in urls:
        try:
            url = normalize_url(raw)
        except ValueError:
            audit["invalid"] += 1
            continue
        if url in seen:
            audit["duplicate"] += 1
            continue
        seen.add(url)
        domain = domain_group(url)
        if domain in reserved_domains:
            audit["development_domain_overlap"] += 1
            continue
        eligible[url] = domain
    return eligible, audit


def summarize(rows, flagged):
    slices = {
        "all": np.ones(len(rows), dtype=bool),
        "deep_paths": np.array([urlsplit(url).path not in ("", "/") for url, _, _ in rows]),
    }
    slices["root_or_empty_paths"] = ~slices["deep_paths"]
    results = {}
    for name, mask in slices.items():
        total = int(mask.sum())
        warnings = int(flagged[mask].sum())
        results[name] = {
            "urls": total,
            "domains": len({row[2] for row, included in zip(rows, mask) if included}),
            "warnings": warnings,
            "warning_rate": warnings / total if total else None,
        }
    return results


def evaluate(candidate, phishing_path, benign_path):
    if sha256(phishing_path) != PHISH_SHA or sha256(benign_path) != BENIGN_SHA:
        raise ValueError("Benchmark inputs do not match the pinned source checksums")
    model = load_model(candidate)
    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    domains_file = candidate / "development-domains.txt"
    if manifest["suffix_list_version"] != PSL_VERSION or sha256(domains_file) != manifest["development_domains_sha256"]:
        raise ValueError("The candidate domain register or suffix list does not match its manifest")
    reserved = set(domains_file.read_text(encoding="utf-8").splitlines())
    phishing_urls, dates = read_phishing(phishing_path)
    positives, phish_audit = prepare(phishing_urls, reserved)
    negatives, benign_audit = prepare(read_benign(benign_path), reserved)
    conflicts = positives.keys() & negatives.keys()
    for url in conflicts:
        del positives[url]
        del negatives[url]
    phish = [(url, 1, domain) for url, domain in positives.items()]
    benign = [(url, 0, domain) for url, domain in negatives.items()]
    scores, labels = scores_for(model.pipeline, phish + benign)
    flagged = scores >= model.threshold
    return {
        "model_version": model.version,
        "model_sha256": manifest["model_sha256"],
        "development_domains_sha256": manifest["development_domains_sha256"],
        "threshold": model.threshold,
        "cross_label_url_conflicts": len(conflicts),
        "phishing_recall": {
            "source": PHISH_SOURCE, "sha256": PHISH_SHA, "submission_date_range": dates,
            "row_audit": phish_audit, "results": summarize(phish, flagged[labels == 1]),
        },
        "curated_benign_false_warning_rate": {
            "source": BENIGN_SOURCE, "sha256": BENIGN_SHA,
            "row_audit": benign_audit, "results": summarize(benign, flagged[labels == 0]),
        },
        "scope": "The phishing source is dated. Development-source dates are unverified. The curated negative cohort measures public API links.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("phishing_csv", type=Path)
    parser.add_argument("public_apis_readme", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    write_json(args.report, evaluate(args.candidate, args.phishing_csv, args.public_apis_readme))
