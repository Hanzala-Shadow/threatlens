"""Audit the official PhreshPhish train projection against historical development sources."""
import csv
import io
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow.parquet as pq

from .data import PSL_VERSION, domain_group
from .phase_a_dataset_audit import equivalent, metadata, read_json
from .phase_c7_project import REVISION, ROOT
from .urls import NORMALIZER_VERSION, normalize_url


def main():
    reports = Path("url_explain/reports")
    inventory_path = ROOT / "release-train-inventory.json"
    inventory = read_json(inventory_path)
    pool = Path("artifacts/threatlens-url-corpus.parquet")
    audited = read_json(reports / "dataset-audit.json")
    if metadata(pool)["sha256"] != audited["observation_corpus"]["sha256"]:
        raise ValueError("Historical corpus checksum mismatch")
    archive = Path("../URL-Phish A Feature-Engineered Dataset for Phishin.zip")
    if metadata(archive)["sha256"] != audited["urlphish_v2"]["sha256"]:
        raise ValueError("Historical URL-Phish checksum mismatch")
    domain = lru_cache(maxsize=200000)(domain_group)
    known_urls, known_domains = defaultdict(set), defaultdict(set)
    historical = pq.ParquetFile(pool)
    for batch in historical.iter_batches(columns=["source", "url_key", "domain_group", "url_status"]):
        for row in batch.to_pylist():
            if row["domain_group"]:
                known_domains[row["source"]].add(row["domain_group"])
            if row["url_status"] == "observed_http_scheme" and row["url_key"]:
                known_urls[row["source"]].add(row["url_key"])
    with ZipFile(archive) as zipped:
        member, = [name for name in zipped.namelist() if name.endswith("/Dataset.csv")]
        with zipped.open(member) as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")):
                try:
                    url = normalize_url(row["url"])
                except ValueError:
                    continue
                known_urls["urlphish_v2"].add(url)
                known_domains["urlphish_v2"].add(domain(url))
    register = Path("artifacts/url-rebuild-dev-2/development-domains.txt")
    if metadata(register)["sha256"] != read_json(register.with_name("manifest.json"))["development_domains_sha256"]:
        raise ValueError("Hybrid domain register checksum mismatch")
    known_domains["historical_hybrid_register"].update(register.read_text().splitlines())
    url_union = set().union(*known_urls.values())
    domain_union = set().union(*known_domains.values())
    known_eq = {equivalent(url) for url in url_union}
    candidates = []
    shard_records, unavailable = [], []
    native, dates, exclusions = Counter(), defaultdict(Counter), defaultdict(Counter)
    for item in inventory:
        name = Path(item["path"]).name
        projection = ROOT / "projection" / name
        if not projection.exists():
            unavailable.append(name)
            continue
        file = pq.ParquetFile(projection)
        shard_records.append({**metadata(projection), "publisher_sha256": item["lfs"]["oid"],
                              "rows": file.metadata.num_rows})
        for i, row in enumerate(file.read().to_pylist(), 1):
            label = row["label"]
            native[str(label)] += 1
            if label not in {"benign", "phish"}:
                exclusions["unsupported_label"][str(label)] += 1
                continue
            try:
                url = normalize_url(row["url"] or "")
            except ValueError:
                exclusions["invalid_url"][label] += 1
                continue
            if not row["sha256"] or row["date"] is None:
                exclusions["missing_id_or_collection_date"][label] += 1
                continue
            dates[label][row["date"].isoformat()] += 1
            candidates.append((name, i, row["sha256"], url, label, row["date"].isoformat(), domain(url), equivalent(url)))
    candidate_urls = {row[3] for row in candidates}
    candidate_domains = {row[6] for row in candidates}
    overlaps = {key: {"exact_normalized_urls": len(candidate_urls & known_urls[key]),
                      "domains": len(candidate_domains & known_domains[key]),
                      "scheme_root_equivalent": len({row[7] for row in candidates} &
                                                    {equivalent(url) for url in known_urls[key]})}
                for key in sorted(known_domains)}
    labels_by_key, labels_by_id = defaultdict(set), defaultdict(set)
    for _, _, sample, _, label, _, _, key in candidates:
        labels_by_key[key].add(label)
        labels_by_id[sample].add(label)
    retained, seen_ids, seen_keys = [], set(), set()
    for row in sorted(candidates, key=lambda r: (r[5], r[0], r[1])):
        _, _, sample, url, label, _, group, key = row
        if len(labels_by_key[key]) > 1 or len(labels_by_id[sample]) > 1:
            exclusions["conflicting_label"][label] += 1
        elif url in url_union:
            exclusions["historical_exact_url"][label] += 1
        elif key in known_eq:
            exclusions["historical_equivalent_url"][label] += 1
        elif group in domain_union:
            exclusions["historical_domain"][label] += 1
        elif sample in seen_ids or key in seen_keys:
            exclusions["within_train_duplicate"][label] += 1
        else:
            seen_ids.add(sample)
            seen_keys.add(key)
            retained.append(row)
    coverage, groups, retained_dates = defaultdict(Counter), defaultdict(set), defaultdict(Counter)
    output = ROOT / "retained-train-rows-v1.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("shard", "row_1based", "publisher_sample_sha256", "label", "collection_date"))
        for name, i, sample, url, label, date, group, _ in retained:
            parsed = urlsplit(url)
            route = "root" if parsed.path in ("", "/") else "deep"
            coverage[label][f"{route}/{parsed.scheme}/{'query' if parsed.query else 'no_query'}"] += 1
            groups[label].add(group)
            retained_dates[label][date] += 1
            writer.writerow((name, i, sample, label, date))
    counts = Counter(row[4] for row in retained)
    if sum(counts.values()) + sum(sum(x.values()) for x in exclusions.values()) != sum(native.values()):
        raise ValueError("Intake counts did not reconcile")
    report = {"decision": "INCONCLUSIVE", "revision": REVISION, "inventory": metadata(inventory_path),
              "audited_shards": shard_records, "unavailable_shards": unavailable,
              "normalizer": NORMALIZER_VERSION, "domain_grouping": PSL_VERSION,
              "publisher_cohorts": 1, "row_level_upstream_channel_available": False,
              "label_mapping": {"benign": 0, "phish": 1}, "date_resolution": "calendar day",
              "native_counts": native, "retained_counts": counts, "exclusions": exclusions,
              "retained_domains_by_class": {k: len(v) for k, v in groups.items()},
              "retained_domain_intersection_between_classes": len(groups["benign"] & groups["phish"]),
              "retained_dates": retained_dates, "pre_filter_dates": dates, "retained_coverage": coverage,
              "historical_overlap_before_filtering": overlaps,
              "historical_overlap_after_filtering": {
                  "exact_urls": len({r[3] for r in retained} & url_union),
                  "domains": len({r[6] for r in retained} & domain_union),
                  "equivalent_urls": len({r[7] for r in retained} & known_eq)},
              "historical_inputs": [metadata(path) for path in (pool, archive, register)],
              "projector_code": metadata(Path("url_explain/phase_c7_project.py")),
              "audit_code": metadata(Path(__file__)), "row_manifest": metadata(output)}
    (reports / "phase-c7-phreshphish-intake-v1.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
