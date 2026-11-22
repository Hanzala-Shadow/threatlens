"""Audit the research cohorts offline, using the same rows the models see."""

import argparse
from collections import Counter, defaultdict
from ipaddress import ip_address
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links
from .data import domain_group, write_json
from .validate_training_data import prepare_legitphish


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def describe(rows):
    strata = defaultdict(list)
    labels_by_url = defaultdict(set)
    for url, label, domain, source in rows:
        strata[source, label].append((url, domain))
        labels_by_url[url].add(label)

    sources = defaultdict(dict)
    for (source, label), entries in sorted(strata.items()):
        domains = Counter(domain for _, domain in entries)
        parsed = [urlsplit(url) for url, _ in entries]
        lengths = [len(url) for url, _ in entries]
        sources[source][label] = {
            "rows": len(entries),
            "domains": len(domains),
            "deep_paths": sum(url.path not in ("", "/") for url in parsed),
            "with_query": sum(bool(url.query) for url in parsed),
            "https": sum(url.scheme == "https" for url in parsed),
            "median_url_length": float(np.median(lengths)),
            "p95_url_length": float(np.percentile(lengths, 95)),
            "rows_in_top_10_domains": sum(count for _, count in domains.most_common(10)),
        }

    return {
        "rows": len(rows),
        "domains": len({row[2] for row in rows}),
        "exact_duplicate_rows": len(rows) - len(labels_by_url),
        "conflicting_exact_urls": sum(len(labels) > 1 for labels in labels_by_url.values()),
        "by_source_and_label": dict(sources),
    }


def shortcut_metrics(rows, predict):
    counts = Counter((label, predict(url, source)) for url, label, _, source in rows)
    benign = counts[0, False] + counts[0, True]
    phishing = counts[1, False] + counts[1, True]
    fpr = rate(counts[0, True], benign)
    recall = rate(counts[1, True], phishing)
    return {
        "benign": benign,
        "phishing": phishing,
        "false_positives": counts[0, True],
        "true_positives": counts[1, True],
        "accuracy": rate(counts[0, False] + counts[1, True], len(rows)),
        "balanced_accuracy": (recall + 1 - fpr) / 2 if benign and phishing else None,
        "recall": recall,
        "false_positive_rate": fpr,
    }


def has_deep_path(url, _source):
    return urlsplit(url).path not in ("", "/")


def shortcut_results(cohorts, train):
    source_counts = Counter((source, label) for _, label, _, source in train)
    development = cohorts["development_test"]
    by_source = defaultdict(list)
    for row in development:
        by_source[row[3]].append(row)
    return {
        "non_root_path": {
            **{name: shortcut_metrics(rows, has_deep_path) for name, rows in cohorts.items()},
            "development_test_by_source": {
                source: shortcut_metrics(rows, has_deep_path)
                for source, rows in sorted(by_source.items())
            },
        },
        "development_test_training_source_majority": shortcut_metrics(
            development, lambda _, source: source_counts[source, 1] > source_counts[source, 0]
        ),
    }


def partition_overlap(cohorts):
    keys = {}
    for name, rows in cohorts.items():
        payloads = set()
        for url, _, _, _ in rows:
            parsed = urlsplit(url)
            if len(parsed.path) >= 12:
                payloads.add((parsed.path, parsed.query))
        keys[name] = ({row[0] for row in rows}, {row[2] for row in rows}, payloads)
    return {
        f"{left} / {right}": {
            "exact_urls": len(keys[left][0] & keys[right][0]),
            "domains": len(keys[left][1] & keys[right][1]),
            "shared_long_path_and_query_patterns": len(keys[left][2] & keys[right][2]),
        }
        for left, right in combinations(cohorts, 2)
    }


def lexical_indicators(url, domain):
    parsed = urlsplit(url)
    host = parsed.hostname
    path = parsed.path
    try:
        ip_address(host)
    except ValueError:
        literal_ip = False
    else:
        literal_ip = True
    return {
        "https": parsed.scheme == "https",
        "deep_path": path not in ("", "/"),
        "host_digit": any(char.isascii() and char.isdigit() for char in host),
        "host_hyphen": "-" in host,
        "subdomain_other_than_www": host not in (domain, f"www.{domain}"),
        "literal_ip": literal_ip,
        "path_digit": any(char.isascii() and char.isdigit() for char in path),
        "path_at_least_three_segments": sum(bool(segment) for segment in path.split("/")) >= 3,
        "percent_escape_in_path_or_query": "%" in path or "%" in parsed.query,
        "nonempty_query": bool(parsed.query),
        "length_at_least_80": len(url) >= 80,
    }


def lexical_patterns(rows):
    # Compute equal-domain rates within each class, source and URL-depth slice.
    totals = Counter()
    domain_hits = defaultdict(Counter)
    for url, label, domain, source in rows:
        indicators = lexical_indicators(url, domain)
        depth = "deep" if indicators["deep_path"] else "root"
        for segment in ("all", depth):
            key = (source, segment, label, domain)
            totals[key] += 1
            domain_hits[key].update(indicators)

    domain_counts = Counter()
    row_counts = Counter()
    row_hits = defaultdict(Counter)
    domain_rates = defaultdict(Counter)
    for key, count in totals.items():
        group = key[:3]
        domain_counts[group] += 1
        row_counts[group] += count
        row_hits[group].update(domain_hits[key])
        domain_rates[group].update({name: hits / count for name, hits in domain_hits[key].items()})

    results = defaultdict(lambda: defaultdict(dict))
    for (source, segment, label), count in row_counts.items():
        group = (source, segment, label)
        results[source][segment][label] = {
            "rows": count,
            "domains": domain_counts[group],
            "url_weighted_rate": {name: hits / count for name, hits in row_hits[group].items()},
            "domain_weighted_rate": {
                name: value / domain_counts[group] for name, value in domain_rates[group].items()
            },
        }
    return {source: dict(slices) for source, slices in results.items()}


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    development_rows = [row for rows in parts.values() for row in rows]
    legitphish, legitphish_intake = prepare_legitphish(args.legitphish, reserved)
    catalog_rows = {}
    catalog_intake = {}
    for name in CATALOGS:
        urls, catalog_intake[name] = catalog_deep_links(getattr(args, name), name, reserved)
        catalog_rows[name] = [(url, 0, domain_group(url), name) for url in urls]
    cohorts = {**parts, "legitphish": legitphish, **catalog_rows}

    write_json(args.report, {
        "scope": "Rows eligible under the existing research cohort preparation functions",
        "labels": {"0": "benign", "1": "phishing"},
        "development_intake": sources,
        "legitphish_intake": legitphish_intake,
        "catalog_intake": catalog_intake,
        "development_pooled": describe(development_rows),
        "cohorts": {name: describe(rows) for name, rows in cohorts.items()},
        "partition_overlap": partition_overlap(cohorts),
        "long_path_overlap_definition": "Exact path and query equality for paths at least 12 characters long, ignoring scheme and hostname. A shared pattern does not by itself identify a campaign.",
        "shortcut_diagnostics": shortcut_results(cohorts, parts["train"]),
        "lexical_patterns": {
            "method": "Compare within each source, class and depth slice. Domain-weighted rates average the URL-level fractions per registrable domain.",
            "development_pooled": lexical_patterns(development_rows),
            "development_test": lexical_patterns(parts["development_test"]),
            "reused_legitphish": lexical_patterns(legitphish),
            "benign_catalogs": lexical_patterns([row for rows in catalog_rows.values() for row in rows]),
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "legitphish", *CATALOGS, "report"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    run(parser.parse_args())
