"""Build and verify Phase C.1 row assignments without fitting models."""
import csv
import io
import json
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile

from .compare_architectures import benign_deep_links
from .data import PSL_VERSION, domain_group
from .phase_a3_split_integrity import build_cohort, fingerprint
from .phase_a_dataset_audit import equivalent, metadata, read_json
from .urls import NORMALIZER_VERSION, normalize_url


def main():
    base, artifacts = Path("url_explain"), Path("artifacts")
    reports = base / "reports"
    prior = read_json(reports / "dataset-audit.json")
    verified = {}
    candidates = defaultdict(list)
    rejects = defaultdict(Counter)
    project_domain = lru_cache(maxsize=200_000)(domain_group)

    def verify(path, expected):
        observed = metadata(path)
        if observed["sha256"] != expected:
            raise ValueError(f"Hash mismatch: {path}")
        verified[path.as_posix()] = observed

    def add(source, index, raw, label, role):
        try:
            url = normalize_url(raw)
        except ValueError:
            rejects[source][f"invalid:{label}"] += 1
            return
        candidates[role].append((source, index, url, label, project_domain(url), equivalent(url)))

    inventory = prior["observation_corpus"]["sources"]
    excluded = {}
    for source in ("phiusiil", "hannousse_yahiouche", "ebbu2017", "phishstorm",
                   "phishtank_common_crawl", "legitphish_v2", "akamai_luda"):
        item = inventory[source]["input_provenance"]
        verify(Path(item["path"]), item["reported_sha256"])
        if source in {"ebbu2017", "phishstorm", "phishtank_common_crawl"}:
            excluded[source] = "Research-use terms for the exact archived dataset were not verified"
            for mapping, count in inventory[source]["native_to_reported_labels"].items():
                label = mapping.split(" -> ")[-1]
                rejects[source][f"provenance:{int(label == 'phishing')}"] += count

    spec = reports / "phase-c0-experiment-spec-v1.md"
    verify(spec, "657a02cc762c9000f891b751299e4e6d7000c90a972bb3c7c1bc59aeda6c1720")
    parts = base / "partitions"
    verify(parts / "manifest.json", prior["partition_manifest"]["sha256"])
    part_manifest = read_json(parts / "manifest.json")
    for split, role in (("train", "fit_pool"), ("validation", "calibration"), ("test", "internal_test")):
        path = parts / f"{split}.csv"
        verify(path, part_manifest["splits"][split]["sha256"])
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream), 1):
                add(f"phiusiil_{split}", index, row["url"], int(row["label"]), role)
    archive = Path("../URL-Phish A Feature-Engineered Dataset for Phishin.zip")
    verify(archive, prior["urlphish_v2"]["sha256"])
    with ZipFile(archive) as zipped:
        member, = (name for name in zipped.namelist() if name.endswith("/Dataset.csv"))
        with zipped.open(member) as stream:
            for index, row in enumerate(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")), 1):
                add("urlphish_v2", index, row["url"], {"0": 0, "1": 1}[row["label"]], "urlphish_v2")
    hannousse = Path(inventory["hannousse_yahiouche"]["input_provenance"]["path"])
    with hannousse.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            add("hannousse_v3", index, row["url"], {"legitimate": 0, "phishing": 1}[row["status"]], "hannousse_v3")

    legit, _ = build_cohort(base, artifacts, Path("../LegitPhish Dataset.zip"))
    expected_legit = read_json(reports / "legitphish-domain-excluded-dev-v1.json")
    if fingerprint(sorted(legit)) != expected_legit["cohort_sha256"]:
        raise ValueError("Corrected LegitPhish fingerprint mismatch")
    register = artifacts / "url-rebuild-dev-2/development-domains.txt"
    verify(register, read_json(register.with_name("manifest.json"))["development_domains_sha256"])
    hybrid_domains = set(register.read_text().splitlines())
    luda = artifacts / "benign-deep-links/luda-benign-deep-links.csv"
    luda_audit = reports / "benign-deep-link-audit.json"
    verify(luda, read_json(luda_audit)["filtered_csv_sha256"])
    links, _ = benign_deep_links(luda, luda_audit, hybrid_domains)
    hybrid_domains.update(project_domain(url) for url in links)
    quarantine_path = reports / "dataset-integrity-a2.json"
    verified[quarantine_path.as_posix()] = metadata(quarantine_path)
    quarantine = read_json(quarantine_path)
    exact_q = set(quarantine["pooled_exact_conflicts"]["quarantine_sha256"])
    equiv_q = set(quarantine["phiusiil_equivalent_conflicts"]["quarantine_sha256"])

    equivalence_labels = defaultdict(set)
    for rows in candidates.values():
        for _, _, _, label, _, key in rows:
            equivalence_labels[key].add(label)
    for url, label, *_ in legit:
        equivalence_labels[equivalent(url)].add(label)

    fields = (4, 2, 5)
    names = ("domain", "normalized", "equivalent")
    def keys(rows):
        return tuple({row[index] for row in rows} for index in fields)

    reserved = ({row[2] for row in legit}, {row[0] for row in legit}, {equivalent(row[0]) for row in legit})
    # Preserve official test and validation priority even for rows excluded by hybrid overlap.
    official = keys(candidates["internal_test"] + candidates["calibration"])
    held = {name: set() for name in names}
    retained, memberships = defaultdict(list), defaultdict(set)
    for role in ("internal_test", "calibration", "urlphish_v2", "hannousse_v3", "fit_pool"):
        for row in sorted(candidates[role], key=lambda row: (row[0], row[2], row[1])):
            source, _, url, label, domain, key = row
            identifiers = (domain, url, key)
            reason = None
            if len(equivalence_labels[key]) > 1 or fingerprint(url) in exact_q or fingerprint(key) in equiv_q:
                reason = "label_conflict"
            elif any(value in pool for value, pool in zip(identifiers, reserved)):
                reason = "legitphish_reservation"
            elif role != "fit_pool" and domain in hybrid_domains:
                reason = "historical_hybrid_domain"
            elif role not in {"internal_test", "calibration"} and any(
                value in pool for value, pool in zip(identifiers, official)
            ):
                reason = "official_phiusiil_reservation"
            elif any(value in held[name] for name, value in zip(names, identifiers)):
                reason = "higher_priority_role_overlap"
            elif key in memberships[role]:
                reason = "equivalent_duplicate"
            if reason:
                rejects[source][f"{reason}:{label}"] += 1
                continue
            memberships[role].add(key)
            retained[role].append(row)
        for name, values in zip(names, keys(retained[role])):
            held[name].update(values)

    for row in retained.pop("fit_pool"):
        split = "development" if int(sha256(row[4].encode()).hexdigest()[:8], 16) % 10 == 0 else "fit"
        retained[split].append(row)
    intersections = {}
    for left, right in combinations(sorted(retained), 2):
        intersections[f"{left}/{right}"] = {name: len(a & b) for name, a, b in
                                           zip(names, keys(retained[left]), keys(retained[right]))}
    if any(count for result in intersections.values() for count in result.values()):
        raise ValueError("Phase C row assignments overlap")
    hybrid_checks = {role: len(keys(rows)[0] & hybrid_domains) for role, rows in retained.items()
                     if role not in {"fit", "development"}}
    if any(hybrid_checks.values()):
        raise ValueError("Historical hybrid domains survived")
    out = artifacts / "phase-c1"
    out.mkdir(exist_ok=True)
    manifest = out / "rows-v1.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("role", "source", "source_data_row_1based", "label", "normalized_url_sha256", "domain_group_sha256"))
        for role, rows in sorted(retained.items()):
            for source, index, url, label, domain, _ in sorted(rows):
                writer.writerow((role, source, index, label, sha256(url.encode()).hexdigest(), sha256(domain.encode()).hexdigest()))
    neg = sum(row[3] == 0 for row in retained["calibration"])
    ext = {role: Counter(row[3] for row in retained[role]) for role in ("urlphish_v2", "hannousse_v3")}
    budgets = {key: {"allowance": neg // divisor, "selection_feasibility": {
        role: "evaluable" if counts[0] >= divisor and counts[1] else "unresolved"
        for role, counts in ext.items()}}
        for key, divisor in (("0.1%", 1000), ("0.01%", 10000))}
    ready = neg >= 10000 and all(budgets["0.1%"]["selection_feasibility"][role] == "evaluable" for role in ext)
    if any(set(row[3] for row in retained[role]) != {0, 1} for role in ("fit", "development", "internal_test")):
        ready = False
    print(json.dumps({
        "readiness": "PASS" if ready else "BLOCKED",
        "strict_budget_status": "PASS" if all(value == "evaluable" for value in budgets["0.01%"]["selection_feasibility"].values()) else "INCONCLUSIVE",
        "verified_inputs": verified, "row_manifest": metadata(manifest), "builder": metadata(Path(__file__)),
        "code_revision": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "normalizer": NORMALIZER_VERSION, "domain_grouping": PSL_VERSION,
        "excluded_sources": excluded, "excluded_rows": rejects,
        "retained": {role: {"rows": len(rows), "domains": len(keys(rows)[0]),
                            "source_label_counts": Counter(f"{row[0]}:{row[3]}" for row in rows)}
                     for role, rows in retained.items()},
        "intersections": intersections, "hybrid_overlap_after_filtering": hybrid_checks,
        "historical_hybrid_reserved_domains": len(hybrid_domains), "legitphish_sensitivity_rows": len(legit),
        "calibration_benign": neg, "budgets": budgets,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
