"""Reconstruct the retained LegitPhish cohort and audit unresolved labels locally."""
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from .compare_architectures import benign_deep_links
from .data import domain_group
from .phase_a_dataset_audit import equivalent, metadata, read_json
from .validate_training_data import prepare_legitphish


def conflict_summary(records):
    conflicts = {key: rows for key, rows in records.items() if len({row[0] for row in rows}) > 1}
    signatures = Counter(" | ".join(sorted({f"{source}:{label}" for label, source in rows}))
                         for rows in conflicts.values())
    return {
        "keys": len(conflicts),
        "source_label_signatures": signatures,
        "quarantine_sha256": sorted(sha256(json.dumps(key).encode()).hexdigest() for key in conflicts),
        "key_serialization": "Python json.dumps(key) with default arguments, UTF-8",
    }


def main():
    base = Path("url_explain")
    artifacts = Path("artifacts")
    register = artifacts / "url-rebuild-dev-2/development-domains.txt"
    provenance = metadata(register)
    if provenance["sha256"] != read_json(register.with_name("manifest.json"))["development_domains_sha256"]:
        raise ValueError("Historical development register hash mismatch")
    reserved = set(register.read_text().splitlines())
    links, _ = benign_deep_links(artifacts / "benign-deep-links/luda-benign-deep-links.csv",
                                 base / "reports/benign-deep-link-audit.json", reserved)
    reserved.update(domain_group(url) for url in links)
    archive = Path("../LegitPhish Dataset.zip")
    retained, intake = prepare_legitphish(archive, reserved)
    actual = {"rows": len(retained), "domains": len({row[2] for row in retained})}
    historical = read_json(artifacts / "architecture-validation/data-audit.json")["cohorts"]["legitphish"]
    if any(actual[key] != historical[key] for key in actual):
        raise ValueError("Reconstructed cohort differs from the recorded population")
    exact = {url: label for url, label, _, _ in retained}
    equivalent_labels = defaultdict(set)
    for url, label, _, _ in retained:
        equivalent_labels[equivalent(url)].add(label)
    retained_domains = {row[2] for row in retained}
    split_overlap, phi = {}, defaultdict(set)
    for name in ("train", "validation", "test"):
        with (base / f"partitions/{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = {row["url"]: int(row["label"]) for row in rows}
        same = labels.keys() & exact.keys()
        equivalent_pairs = {(equivalent(url), label) for url, label in labels.items()
                            if equivalent(url) in equivalent_labels}
        domains = retained_domains & {row["domain_group"] for row in rows}
        split_overlap[name] = {
            "shared_exact_urls": len(same),
            "exact_agree": sum(labels[url] == exact[url] for url in same),
            "exact_disagree": sum(labels[url] != exact[url] for url in same),
            "shared_equivalent_keys": len({key for key, _ in equivalent_pairs}),
            "equivalent_label_pairs": Counter(
                "agree_only" if equivalent_labels[key] == {label} else
                "mixed" if label in equivalent_labels[key] else "disagree_only"
                for key, label in equivalent_pairs),
            "shared_domains": len(domains),
        }
        for url, label in labels.items():
            phi[equivalent(url)].add((label, name))
    pool = defaultdict(set)
    parquet = pq.ParquetFile(artifacts / "threatlens-url-corpus.parquet")
    columns = ["url_key", "source", "source_label", "reported_label", "url_status"]
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            if (row["url_status"] == "observed_http_scheme" and row["url_key"]
                    and row["reported_label"] in {"benign", "phishing"}):
                pool[row["url_key"]].add((row["reported_label"], f"{row['source']}[{row['source_label']}]"))
    print(json.dumps({
        "legitphish": {"archive": metadata(archive), "development_register": provenance,
                       "reserved_domains": len(reserved), "population": actual, "intake": intake,
                       "overlap_with_phiusiil_splits": split_overlap},
        "phiusiil_equivalent_conflicts": conflict_summary(phi),
        "pooled_exact_conflicts": conflict_summary(pool),
        "policy": "Exclude unresolved keys from future development and evaluation. Existing splits and model are preserved.",
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
