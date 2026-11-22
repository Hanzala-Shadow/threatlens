"""Export one row per scheme-independent URL key from the observation archive."""

import argparse
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from .data import sha256, write_json

SCHEMA = pa.schema([
    ("url_key", pa.string()), ("domain_group", pa.string()), ("label", pa.string()),
    ("sources", pa.list_(pa.string())), ("reported_labels", pa.list_(pa.string())),
    ("observed_schemes", pa.list_(pa.string())), ("observation_count", pa.int32()),
    ("first_reported_timestamp", pa.string()), ("last_reported_timestamp", pa.string()),
])


def deduplicate(source, output):
    columns = ["url_key", "domain_group", "source", "reported_label", "scheme", "observed_at"]
    archive = pq.ParquetFile(source)
    groups = {}
    invalid = 0
    for batch in archive.iter_batches(columns=columns):
        for raw, domain, origin, label, scheme, timestamp in zip(*(c.to_pylist() for c in batch.columns)):
            if raw is None:
                invalid += 1
                continue
            parsed = urlsplit(raw if scheme else f"//{raw}")
            key = parsed.netloc + (parsed.path or "/")
            if parsed.query:
                key += "?" + parsed.query
            if key not in groups:
                groups[key] = [domain, set(), set(), set(), 0, None, None]
            record = groups[key]
            record[1].add(origin)
            record[2].add(label)
            if scheme:
                record[3].add(scheme)
            record[4] += 1
            if timestamp:
                record[5] = min(record[5] or timestamp, timestamp)
                record[6] = max(record[6] or timestamp, timestamp)
    row_counts = Counter()
    binary = {"benign", "phishing"}
    excluded_conflicts = 0
    conflict_observations = 0
    emitted_observations = 0
    overlap_keys = 0
    pending = []
    with pq.ParquetWriter(output, SCHEMA, compression="zstd") as writer:
        for key, (domain, origins, labels, schemes, count, first, last) in groups.items():
            if binary <= labels or {"benign", "malicious_unspecified"} <= labels:
                excluded_conflicts += 1
                conflict_observations += count
                continue
            label = next(iter(labels & binary), None)
            if label is None:
                label = "malicious_unspecified" if "malicious_unspecified" in labels else "unverified"
            row_counts[label] += 1
            emitted_observations += count
            overlap_keys += len(origins) > 1
            pending.append(dict(zip(SCHEMA.names, (
                key, domain, label, sorted(origins), sorted(labels), sorted(schemes), count, first, last,
            ))))
            if len(pending) == 20_000:
                writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                pending.clear()
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
    if invalid + conflict_observations + emitted_observations != archive.metadata.num_rows:
        raise ValueError("Observation totals did not reconcile")
    return {
        "input_observations": archive.metadata.num_rows,
        "invalid_observations_excluded": invalid,
        "conflicting_keys_excluded": excluded_conflicts,
        "conflicting_observations_excluded": conflict_observations,
        "rows_by_label": row_counts,
        "output_rows": sum(row_counts.values()),
        "duplicate_observations_collapsed": emitted_observations - sum(row_counts.values()),
        "keys_with_multiple_sources": overlap_keys,
        "parquet_sha256": sha256(output),
        "key_policy": "Normalized authority, path and query. HTTP, HTTPS and missing scheme collapse; empty root and slash collapse. Ports and nonempty queries are preserved.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    write_json(args.report, deduplicate(args.source, args.output))
