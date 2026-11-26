"""Verify PhiUSIIL partition integrity and construct a stricter development cohort."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .phase_a2_dataset_integrity import benign_deep_links, prepare_legitphish
from .phase_a_dataset_audit import equivalent, metadata, read_json, split_audit
from .data import PSL_VERSION, domain_group
from .urls import NORMALIZER_VERSION, normalize_url


def fingerprint(key):
    return sha256(json.dumps(key).encode()).hexdigest()


def build_cohort(base, artifacts, archive):
    partitions = base / "partitions"
    manifest = read_json(partitions / "manifest.json")
    integrity = split_audit(partitions, manifest)
    for split in integrity["splits"].values():
        if not split["manifest_matches"] or any(
            split["quality"][key] for key in ("invalid", "normalization_mismatch", "domain_mismatch")
        ):
            raise ValueError("PhiUSIIL split failed integrity validation")
    if any(value for pair in integrity["overlap"].values() for value in pair.values()):
        raise ValueError("PhiUSIIL splits overlap")

    phi_domains, phi_urls, phi_equivalent = set(), set(), set()
    for name in manifest["splits"]:
        with (partitions / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                url = normalize_url(row["url"])
                phi_domains.add(domain_group(url))
                phi_urls.add(url)
                phi_equivalent.add(equivalent(url))
    register = artifacts / "url-rebuild-dev-2/development-domains.txt"
    register_metadata = metadata(register)
    if register_metadata["sha256"] != read_json(register.with_name("manifest.json"))["development_domains_sha256"]:
        raise ValueError("Historical development register hash mismatch")
    reserved = set(register.read_text().splitlines())
    luda = artifacts / "benign-deep-links/luda-benign-deep-links.csv"
    links, _ = benign_deep_links(luda, base / "reports/benign-deep-link-audit.json", reserved)
    reserved.update(domain_group(url) for url in links)
    historical, intake = prepare_legitphish(archive, reserved)
    past = read_json(artifacts / "architecture-validation/data-audit.json")["cohorts"]["legitphish"]
    if len(historical) != past["rows"] or len({row[2] for row in historical}) != past["domains"]:
        raise ValueError("Historical cohort population mismatch")
    quarantine_path = base / "reports/dataset-integrity-a2.json"
    quarantine = read_json(quarantine_path)
    exact_q = set(quarantine["pooled_exact_conflicts"]["quarantine_sha256"])
    equivalent_q = set(quarantine["phiusiil_equivalent_conflicts"]["quarantine_sha256"])
    counts = Counter()
    retained = []
    for row in historical:
        url, label, domain, source = row
        if domain in phi_domains or url in phi_urls or equivalent(url) in phi_equivalent:
            counts["phiusiil_overlap", label] += 1
        elif fingerprint(url) in exact_q or fingerprint(equivalent(url)) in equivalent_q:
            counts["quarantine", label] += 1
        else:
            retained.append(row)
            counts["retained", label] += 1
    if len(historical) != sum(counts.values()):
        raise ValueError("Cohort counts do not reconcile")
    if any(domain in reserved or domain in phi_domains or url in phi_urls or equivalent(url) in phi_equivalent
           for url, _, domain, _ in retained):
        raise ValueError("Corrected cohort still intersects a reserved dataset")
    return retained, {
        "phiusiil_integrity": integrity,
        "normalizer": NORMALIZER_VERSION,
        "domain_grouping": PSL_VERSION,
        "inputs": [metadata(archive), metadata(partitions / "manifest.json"), register_metadata,
                   metadata(luda), metadata(quarantine_path)],
        "historical_intake": intake,
        "disposition_by_reported_label": {
            reason: {"reported_benign": counts[reason, 0], "reported_phishing_unresolved_provenance": counts[reason, 1]}
            for reason in ("phiusiil_overlap", "quarantine", "retained")
        },
    }


def main():
    retained, audit = build_cohort(Path("url_explain"), Path("artifacts"), Path("../LegitPhish Dataset.zip"))
    audit.update({
        "version": "legitphish-domain-excluded-dev-v1",
        "rows": len(retained),
        "domain_groups": len({row[2] for row in retained}),
        "cohort_sha256": fingerprint(sorted(retained)),
        "cohort_hash_rule": "SHA-256 of UTF-8 json.dumps(sorted(retained_rows)) with default options",
        "eligibility": "Development diagnostics using source labels. No malware-only or independently verified phishing labels inferred.",
    })
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
