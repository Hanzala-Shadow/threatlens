"""Measure frozen URLBERT policies on the URL-Phish v2 source-transfer cohort."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits

from .benchmark_urlbert_architectures import load_report, score_cohort
from .compare_deep_link_refits import prepare_deep_link_splits
from .compare_urlbert import MODEL_FILES, FrozenEncoder, fit_head
from .data import domain_group, sha256, write_json
from .urls import normalize_url


def load_cohort(archive, excluded_domains):
    audit = {"0": Counter(), "1": Counter()}
    groups = {}
    domain_cache = {}
    with ZipFile(archive) as zipped:
        member, = [name for name in zipped.namelist() if name.endswith("/Dataset.csv")]
        with zipped.open(member) as stream:
            for entry in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")):
                code = entry["label"]
                audit[code]["input"] += 1
                try:
                    url = normalize_url(entry["url"])
                except ValueError:
                    audit[code]["invalid"] += 1
                    continue
                parsed = urlsplit(url)
                key = parsed.netloc + (parsed.path or "/")
                if parsed.query:
                    key += "?" + parsed.query
                by_label = groups.setdefault(key, {})
                by_label.setdefault(code, []).append(url)
    rows = []
    for labels in groups.values():
        if len(labels) > 1:
            for code, links in labels.items():
                audit[code]["conflicting"] += len(links)
            continue
        code, links = next(iter(labels.items()))
        audit[code]["duplicates"] += len(links) - 1
        url = links[0]
        host = urlsplit(url).hostname
        if host not in domain_cache:
            domain_cache[host] = domain_group(url)
        domain = domain_cache[host]
        if domain in excluded_domains:
            audit[code]["previous_domain"] += 1
            continue
        audit[code]["eligible"] += 1
        if urlsplit(url).path not in ("", "/"):
            audit[code]["eligible_deep"] += 1
        rows.append((url, int(code), domain, "url_phish_v2"))
    return rows, audit


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    previous = load_report(args.reports, "urlbert-comparison")
    checkpoint = {name: sha256(args.checkpoint / name) for name in MODEL_FILES}
    if sources != previous["sources"] or checkpoint != previous["checkpoint_sha256"]:
        raise ValueError("The original training inputs or encoder could not be verified")
    corpus = pq.read_table(args.corpus, columns=["domain_group"])
    reserved.update(value for value in corpus["domain_group"].unique().to_pylist() if value)
    rows, audit = load_cohort(args.archive, reserved)
    if {row[1] for row in rows} != {0, 1}:
        raise ValueError("Both classes must remain after overlap filtering")
    print(f"Eligible cohort: {audit}", flush=True)
    hybrid_file = args.models / "urlbert_channels.joblib"
    routed_file = args.models / "urlbert_routed.joblib"
    for path, name in ((hybrid_file, "urlbert-channel-comparison"), (routed_file, "urlbert-routed-comparison")):
        if sha256(path) != load_report(args.reports, name)["model_sha256"]:
            raise ValueError(f"Unexpected candidate artifact: {path.name}")
    hybrid, routed = joblib.load(hybrid_file), joblib.load(routed_file)
    thresholds = load_report(args.reports, "urlbert-architecture-benchmark")["thresholds"]
    if any(thresholds[name] != dict.fromkeys(("root", "deep"), artifact["threshold"])
           for name, artifact in (("original", previous["urlbert"]), ("hybrid", hybrid), ("routed", routed))):
        raise ValueError("Primary thresholds do not match the frozen artifacts")
    encoder = FrozenEncoder(args.checkpoint, batch_size=64)
    original = fit_head(encoder, parts["train"])
    print(f"Scoring {len(rows):,} eligible URLs at frozen thresholds", flush=True)
    result = score_cohort(rows, encoder, original, hybrid, routed, thresholds)
    write_json(args.output, {
        "source": "https://data.mendeley.com/datasets/65z9twcx3r/2",
        "archive_sha256": sha256(args.archive), "excluded_domains": len(reserved),
        "scope": "Source-transfer benchmark. Collection dates are reported for the positive source as a period, not verified for individual rows. Curated benign URLs are not sampled from live traffic.",
        "audit": audit, "thresholds": thresholds, "result": result,
        "domains_by_label": {str(label): len({row[2] for row in rows if row[1] == label}) for label in (0, 1)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
                 "deep_link_audit", "archive", "corpus", "reports", "models", "checkpoint", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run(parser.parse_args())
