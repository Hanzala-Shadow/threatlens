"""Build an observation-level URL corpus and audit its normalized population."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from .compare_fresh_models import MARKDOWN_LINK
from .compare_host_path import literal_ip
from .data import CSV_NAME, PSL_VERSION, domain_group, sha256, write_json
from .evaluate_hannousse_holdout import LABELS as HANNOUSSE_LABELS
from .evaluate_rebuild import API_LINK
from .urls import NORMALIZER_VERSION, normalize_url
from .validate_training_data import LEGITPHISH_MEMBER

BINARY = {"0": "benign", "1": "phishing"}
REVERSED = {"0": "phishing", "1": "benign"}


def csv_observations(path, url_column, label_column, labels, *, member=None, date_column=None):
    def observations(stream):
        for row in csv.DictReader(stream):
            native_label = row[label_column] if label_column else "curated"
            yield row[url_column] or "", labels[native_label], native_label, row.get(date_column)

    if member:
        with ZipFile(path) as archive, archive.open(member) as stream:
            yield from observations(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from observations(stream)


def catalog_observations(path, kind, label):
    text = path.read_text(encoding="utf-8-sig")
    if kind == "api":
        links = [match.group(1) for line in text.splitlines() if (match := API_LINK.match(line))]
    else:
        links = MARKDOWN_LINK.findall("\n".join(line for line in text.splitlines() if line.startswith("- [")))
    for url in links:
        yield url, label, "curated" if label == "benign" else None, None


def sources(root, downloads):
    cache = root / ".venv"
    return {
        "phiusiil": (root / "url_explain/phiusiil.zip", csv_observations,
                    ("URL", "label", REVERSED), {"member": CSV_NAME}),
        "legitphish_v2": (downloads / "LegitPhish Dataset.zip", csv_observations,
                          ("URL", "ClassLabel", {**REVERSED, "": "unlabeled"}), {"member": LEGITPHISH_MEMBER}),
        "hannousse_yahiouche": (downloads / "dataset_B_05_2020.csv", csv_observations,
                                ("url", "status", {key: BINARY[str(value)] for key, value in HANNOUSSE_LABELS.items()}), {}),
        "ebbu2017": (cache / "warn_ebbu2017.csv", csv_observations, ("url", "phishing", BINARY), {}),
        "phishtank_common_crawl": (cache / "external_benchmark.csv", csv_observations, ("url", "phishing", BINARY), {}),
        "phishstorm": (cache / "warn_phishstorm.csv", csv_observations, ("url", "phishing", BINARY), {}),
        "dated_phishtank": (cache / "fresh-phish.txt", csv_observations,
                            ("url", "verified", {"yes": "phishing"}), {"date_column": "submission_time"}),
        "akamai_luda": (cache / "akdata.csv", csv_observations,
                        ("url", "label", {"benign": "benign", "malicious": "malicious_unspecified"}), {}),
        "whois_cache": (cache / "whdata.csv", csv_observations,
                        ("url", "label", {"0": "unverified_benign_proxy"}), {}),
        "dmoz_directory": (cache / "fresh-model-dmoz.csv", csv_observations, ("URL", "Lable", {"0": "benign"}), {}),
        "awesome_selfhosted": (cache / "fresh-model-selfhosted.md", catalog_observations, ("markdown", "benign"), {}),
        "public_apis": (cache / "fresh-reference.txt", catalog_observations, ("api", "benign"), {}),
        "awesome_index": (cache / "fresh-model-awesome.md", catalog_observations, ("markdown", "unlabeled"), {}),
    }


cached_domain = lru_cache(maxsize=100_000)(domain_group)


def url_fields(raw, allow_schemeless):
    status = "observed_http_scheme"
    url = None
    try:
        url = normalize_url(raw)
    except ValueError:
        candidate = raw.strip()
        status = "invalid_or_unsupported"
        if allow_schemeless and candidate and not candidate.startswith("/") and "://" not in candidate:
            try:
                # A parsing surrogate. The URL and its transport remain distinct from explicit URLs.
                url = normalize_url(f"https://{candidate}")
            except ValueError:
                pass
            else:
                status = "scheme_missing"
    if url is None:
        return None, None, None, status, None, None, None, None, None
    parsed = urlsplit(url)
    key = url if status == "observed_http_scheme" else url.removeprefix("https://")
    return (
        key, parsed.hostname, cached_domain(url), status,
        parsed.scheme if status == "observed_http_scheme" else None,
        parsed.path not in ("", "/"), bool(parsed.query), literal_ip(parsed.hostname), len(key),
    )


SCHEMA = pa.schema([
    ("source", pa.string()), ("source_row", pa.int32()), ("raw_url", pa.string()),
    ("reported_label", pa.string()), ("source_label", pa.string()), ("observed_at", pa.string()),
    ("url_key", pa.string()), ("hostname", pa.string()), ("domain_group", pa.string()),
    ("url_status", pa.string()), ("scheme", pa.string()), ("deep_path", pa.bool_()),
    ("has_query", pa.bool_()), ("literal_ip", pa.bool_()), ("url_key_length", pa.int32()),
])


def describe_urls(known):
    totals = Counter()
    domains = {label: Counter() for label in BINARY.values()}
    depths = {label: Counter() for label in BINARY.values()}
    conflicts = 0
    for (_, label_set, group, deep, query, ip) in known:
        if len(label_set) > 1:
            conflicts += 1
            continue
        label = next(iter(label_set))
        totals[label] += 1
        totals[f"{label}_deep"] += deep
        totals[f"{label}_query"] += query
        totals[f"{label}_literal_ip"] += ip
        domains[label][group] += 1
        depths[label][group] += deep
    return {
        "counts": totals, "conflicting_urls": conflicts,
        "distinct_domains_by_label": {label: len(values) for label, values in domains.items()},
        "mixed_label_domains": len(domains["benign"].keys() & domains["phishing"].keys()),
        "top_10_domain_url_counts": {label: sum(n for _, n in values.most_common(10)) for label, values in domains.items()},
        "equal_domain_deep_rate": {
            label: sum(depths[label][domain] / size for domain, size in values.items()) / len(values)
            for label, values in domains.items() if values
        },
    }


def build(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_audit = {}
    pooled = {}
    uncertain = set()
    binary_rows = 0
    source_keys = {}
    source_domains = {}
    with pq.ParquetWriter(args.output, SCHEMA, compression="zstd") as writer:
        for source, (path, reader, positional, keywords) in sources(args.root, args.downloads).items():
            source_counts = Counter()
            strata = defaultdict(Counter)
            source_binary = {}
            batch = []
            for index, (raw, label, native, date) in enumerate(reader(path, *positional, **keywords), 1):
                fields = url_fields(raw, source in {"phishstorm", "whois_cache"})
                key, _, domain, status, _, deep, query, ip, _ = fields
                batch.append(dict(zip(SCHEMA.names, (source, index, raw, label, native, date, *fields))))
                source_counts[status] += 1
                strata[label][status] += 1
                if status == "scheme_missing":
                    uncertain.add(key)
                if status == "observed_http_scheme" and label in BINARY.values():
                    binary_rows += 1
                    source_binary.setdefault(key, [set(), domain, deep, query, ip])[0].add(label)
                    pooled.setdefault(key, [set(), domain, deep, query, ip])[0].add(label)
                if len(batch) == 20_000:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            source_keys[source] = set(source_binary)
            source_domains[source] = {value[1] for value in source_binary.values()}
            source_audit[source] = {
                "input": path.name, "sha256": sha256(path), "rows": sum(source_counts.values()),
                "by_status": source_counts, "by_label_and_status": dict(strata),
                "strict_unique_binary": describe_urls((key, *row) for key, row in source_binary.items()),
            }
            print(f"{source}: {sum(source_counts.values()):,} observations", flush=True)
    metadata = pq.ParquetFile(args.output).metadata
    if metadata.num_rows != sum(record["rows"] for record in source_audit.values()):
        raise ValueError("Parquet row total does not match input observations")
    return {
        "scope": "Archival URL observations from all locally available collected sources. Source-specific derived feature columns and duplicate file copies are omitted.",
        "normalizer": NORMALIZER_VERSION, "domain_grouping": PSL_VERSION,
        "parquet_sha256": sha256(args.output), "observation_rows": metadata.num_rows,
        "observed_scheme_binary_rows": binary_rows, "unique_observed_scheme_binary_urls": len(pooled),
        "extra_binary_observations_over_unique_urls": binary_rows - len(pooled),
        "unique_scheme_missing_keys": len(uncertain),
        "strict_unique_binary_analysis": describe_urls((key, *row) for key, row in pooled.items()),
        "pairwise_overlap": {
            f"{left} / {right}": {"urls": len(source_keys[left] & source_keys[right]),
                                 "domains": len(source_domains[left] & source_domains[right])}
            for left, right in combinations(source_keys, 2)
        },
        "sources": source_audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "downloads", "output", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.report, build(args))
