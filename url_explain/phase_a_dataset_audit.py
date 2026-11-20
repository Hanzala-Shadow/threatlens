"""Audit locally available ThreatLens URL datasets. Run from the repository root."""
import csv
import io
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from ipaddress import ip_address
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow.parquet as pq

from .data import CSV_NAME, PSL_VERSION, clean_rows, domain_group
from .urls import NORMALIZER_VERSION, normalize_url


def digest(path, algorithm="sha256"):
    with path.open("rb") as file:
        return file_digest(file, algorithm).hexdigest()


def metadata(path):
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def equivalent(url):
    parts = urlsplit(url)
    return parts.netloc, parts.path or "/", parts.query


def shape(stats, url, host):
    parts = urlsplit(url)
    stats["rows"] += 1
    stats["root"] += parts.path in ("", "/")
    stats["deep"] += parts.path not in ("", "/")
    stats["nonempty_query"] += bool(parts.query)
    stats["query_delimiter"] += "?" in url
    stats["https"] += parts.scheme == "https"
    stats["punycode_host"] += any(label.startswith("xn--") for label in host.split("."))
    stats["ipv4"] += False
    stats["ipv6"] += False
    if ":" in host or host.rsplit(".", 1)[-1].isdigit():
        try:
            stats[f"ipv{ip_address(host).version}"] += 1
        except ValueError:
            pass
    stats["length_at_least_80"] += len(url) >= 80
    stats["total_url_characters"] += len(url)


def summary(stats):
    return {**stats, "mean_url_length": stats["total_url_characters"] / stats["rows"]}


def split_audit(base, manifest):
    details, keys = {}, {}
    for name, expected in manifest["splits"].items():
        path = base / f"{name}.csv"
        info = metadata(path)
        groups, urls, equivalents = set(), set(), defaultdict(set)
        labels, issues = Counter(), Counter()
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                label = row["label"]
                labels[label] += 1
                try:
                    url = normalize_url(row["url"])
                except ValueError:
                    issues["invalid"] += 1
                    continue
                domain = domain_group(url)
                issues["normalization_mismatch"] += url != row["url"]
                issues["domain_mismatch"] += domain != row["domain_group"]
                issues["normalized_repeat_rows"] += url in urls
                urls.add(url)
                groups.add(domain)
                equivalents[equivalent(url)].add(label)
        issues["scheme_root_equivalent_repeat_rows"] = sum(labels.values()) - issues["invalid"] - len(equivalents)
        issues["conflicting_equivalent_keys"] = sum(len(values) > 1 for values in equivalents.values())
        details[name] = {
            **info, "class_counts": labels, "groups": len(groups), "quality": issues,
            "manifest_matches": info["sha256"] == expected["sha256"]
            and labels == expected["class_counts"] and len(groups) == expected["groups"],
        }
        keys[name] = (urls, groups, equivalents.keys())
    overlaps = {
        f"{a} / {b}": dict(zip(("normalized_urls", "domain_groups", "equivalent_urls"),
                             (len(left & right) for left, right in zip(keys[a], keys[b]))))
        for a, b in combinations(keys, 2)
    }
    return {"splits": details, "overlap": overlaps}


def corpus_audit(path, previous):
    stats = defaultdict(Counter)
    shapes = defaultdict(lambda: defaultdict(Counter))
    mappings = defaultdict(Counter)
    dates = defaultdict(Counter)
    keys = defaultdict(set)
    domains = defaultdict(set)
    labels_by_key = defaultdict(set)
    parquet = pq.ParquetFile(path)
    columns = ["source", "reported_label", "source_label", "observed_at", "url_key",
               "hostname", "domain_group", "url_status"]
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            source, label = row["source"], row["reported_label"]
            stats[source][row["url_status"]] += 1
            mappings[source][f"{row['source_label']} -> {label}"] += 1
            if row["observed_at"]:
                year = row["observed_at"][:4]
                dates[source][year if year.isdecimal() else "other"] += 1
            url = row["url_key"]
            if row["url_status"] != "observed_http_scheme" or not url:
                continue
            shape(shapes[source][label], url, row["hostname"])
            if label in {"benign", "phishing"}:
                keys[source].add(url)
                domains[source].add(row["domain_group"])
                labels_by_key[url].add(label)
    info = metadata(path)
    original_inputs = {}
    for source, provenance in previous["sources"].items():
        name = provenance["input"]
        candidates = (Path("url_explain") / name, Path(".venv") / name, Path("..") / name)
        original = next((candidate for candidate in candidates if candidate.is_file()), None)
        original_inputs[source] = {"reported_name": name, "reported_sha256": provenance["sha256"]}
        if original is not None:
            actual = metadata(original)
            original_inputs[source].update(actual, matches_report=actual["sha256"] == provenance["sha256"])
    return {
        **info, "matches_previous_sha256": info["sha256"] == previous["parquet_sha256"],
        "rows": parquet.metadata.num_rows,
        "strict_binary_unique_urls": len(labels_by_key),
        "strict_binary_conflicting_urls": sum(len(labels) > 1 for labels in labels_by_key.values()),
        "sources": {
            source: {"url_status": stats[source], "native_to_reported_labels": mappings[source],
                     "observed_at_by_year": dates[source],
                     "url_shape_by_reported_label": {label: summary(counts) for label, counts in shapes[source].items()},
                     "input_provenance": original_inputs[source],
                     "license_and_collection_date_verified": False}
            for source in sorted(stats)
        },
        "strict_binary_source_overlap": {
            f"{a} / {b}": {"normalized_urls": len(keys[a] & keys[b]), "domain_groups": len(domains[a] & domains[b])}
            for a, b in combinations(sorted(keys), 2)
        },
    }


def main():
    base = Path("url_explain")
    artifacts = Path("artifacts")
    manifest_path = base / "partitions/manifest.json"
    manifest = read_json(manifest_path)
    archive = base / "phiusiil.zip"
    with ZipFile(archive) as zipped, zipped.open(CSV_NAME) as stream:
        reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
        native = Counter()

        def observed_rows():
            for row in reader:
                native[row["label"]] += 1
                yield row

        retained, exclusions = clean_rows(observed_rows())
    reports = base / "reports"
    historical_path = artifacts / "architecture-validation/data-audit.json"
    historical = read_json(historical_path)
    urlphish = Path("../URL-Phish A Feature-Engineered Dataset for Phishin.zip")
    urlphish_info = {"historical_retention": historical["urlphish_input"], "version": "v2 as documented",
                     "source_record": "https://data.mendeley.com/datasets/65z9twcx3r/2",
                     "license_and_collection_date_verified": False}
    if urlphish.is_file():
        with ZipFile(urlphish) as zipped:
            member, = (name for name in zipped.namelist() if name.endswith("/Dataset.csv"))
            with zipped.open(member) as stream:
                counts = Counter(row["label"] for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        urlphish_info.update(metadata(urlphish), member=member, native_labels=counts)
    dedup = artifacts / "deduplicated/threatlens-url-corpus.parquet"
    dedup_info = metadata(dedup)
    dedup_prior = read_json(reports / "deduplicated-corpus-audit.json")
    luda = artifacts / "benign-deep-links/luda-benign-deep-links.csv"
    with luda.open(encoding="utf-8-sig", newline="") as file:
        luda_labels = Counter(row["label"] for row in csv.DictReader(file))
    result = {
        "scope": "Local URL research datasets and their prior audit evidence. No network or model fitting.",
        "runtime": {"normalizer": NORMALIZER_VERSION, "domain_grouping": PSL_VERSION},
        "phiusiil": {
            **metadata(archive), "md5": digest(archive, "md5"), "member": CSV_NAME,
            "matches_manifest": digest(archive) == manifest["source_sha256"],
            "source": "UCI record 967; Prasad and Chandra (2024), repository attribution",
            "license_as_documented": "CC BY 4.0", "collection_dates": None,
            "native_labels": native, "label_mapping": manifest["label_mapping"],
            "retained": len(retained), "exclusions": exclusions,
        },
        "partition_manifest": {**metadata(manifest_path), "declared": manifest,
                               **split_audit(manifest_path.parent, manifest)},
        "observation_corpus": corpus_audit(artifacts / "threatlens-url-corpus.parquet",
                                          read_json(reports / "consolidated-corpus-audit.json")),
        "deduplicated_corpus": {
            **dedup_info, "rows": pq.ParquetFile(dedup).metadata.num_rows,
            "matches_previous_sha256": dedup_info["sha256"] == dedup_prior["parquet_sha256"],
            "previous_retention_audit": dedup_prior,
        },
        "luda_deep_links": {**metadata(luda), "reported_labels": luda_labels,
                            "role": "Prior development augmentation; benign source labels"},
        "urlphish_v2": urlphish_info,
        "prior_benchmark": {**metadata(historical_path), "cohorts": historical["cohorts"],
                            "overlap": historical["overlap"],
                            "evidence": "Historical retained-cohort audit; not reconstructed by this command"},
        "eligibility": {
            "phiusiil": "Existing training and internal diagnostics",
            "corpus_and_luda": "Development candidates subject to verified provenance and label screening",
            "previous_six_cohorts": "Development diagnostics only",
            "untouched_final_evaluation": "No qualifying batch established",
            "channel_coverage": "Corpus cannot establish pasted/email/message/QR input coverage without channel metadata",
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
