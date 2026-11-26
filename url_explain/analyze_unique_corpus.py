"""Measure descriptive feature effects in the deduplicated corpus."""

import argparse
import json
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


def url_features(key):
    p = urlsplit(f"//{key}")
    host = p.hostname
    path = p.path
    try:
        ip_address(host)
    except ValueError:
        ip = False
    else:
        ip = True
    return (
        ip, path != "/", bool(p.query), len(key) >= 80, len(host) >= 30,
        any(c.isdigit() for c in host), "-" in host, any(c.isdigit() for c in path),
        sum(bool(s) for s in path.split("/")) >= 3, len(path) >= 25,
        "%" in path or "%" in p.query, p.port is not None,
        len(p.query.split("&")) >= 3, host.count(".") >= 3,
    )


FEATURES = [
    "literal_ip", "deep", "query", "key_length_80", "hostname_length_30",
    "hostname_digit", "hostname_hyphen", "path_digit", "path_segments_3",
    "path_length_25", "percent_encoded", "explicit_port", "query_fields_3",
    "hostname_dots_3",
]


def summarize(frame):
    by_label = frame.groupby("label", observed=True)
    domain_rates = frame.groupby(["label", "domain_group"], observed=True)[FEATURES].mean()
    return {
        "urls": by_label.size().to_dict(),
        "domains": by_label.domain_group.nunique().to_dict(),
        "url_weighted": by_label[FEATURES].mean().to_dict(),
        "domain_weighted": domain_rates.groupby(level="label").mean().to_dict(),
    }


def analyze(path):
    corpus = pd.read_parquet(path)
    if corpus.url_key.duplicated().any():
        raise ValueError("Input contains repeated URL keys")
    frame = corpus.loc[corpus.label.isin(["benign", "phishing"])].reset_index(drop=True)
    frame[FEATURES] = pd.DataFrame.from_records(map(url_features, frame.url_key), columns=FEATURES)
    sources = frame.explode("sources")
    named = frame.loc[~frame.literal_ip]
    mixed = frame.groupby("domain_group").label.nunique()
    mixed_frame = frame.loc[frame.domain_group.isin(mixed[mixed == 2].index)]
    source_summary = {}
    for source, rows in sources.groupby("sources"):
        deep_named = rows.loc[rows.deep & ~rows.literal_ip]
        source_summary[source] = {"all": summarize(rows), "deep_named": summarize(deep_named)}
    return {
        "label_counts": corpus.label.value_counts().to_dict(),
        "source_counts_note": "Source profiles use pooled labels. A URL can contribute to multiple profiles, including sources that did not provide its binary label.",
        "mixed_label_domain_count": int((mixed == 2).sum()),
        "scheme_missing_by_label": frame.loc[frame.observed_schemes.str.len().eq(0)].label.value_counts().to_dict(),
        "multiple_sources_by_label": frame.loc[frame.sources.str.len().gt(1)].label.value_counts().to_dict(),
        "all": summarize(frame),
        "named": summarize(named),
        "deep_named": summarize(named.loc[named.deep]),
        "root_named": summarize(named.loc[~named.deep]),
        "mixed_label_domains": summarize(mixed_frame),
        "sources": source_summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(analyze(args.corpus), indent=2, sort_keys=True) + "\n", encoding="utf-8")
