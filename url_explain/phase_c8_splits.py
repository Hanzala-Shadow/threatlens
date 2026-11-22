"""Freeze the historical Phase C.8 two-publisher split and audit its separation."""
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from .data import PSL_VERSION, domain_group
from .phase_a_dataset_audit import equivalent, metadata, read_json
from .phase_c3_comparison import verified_rows
from .phase_c7_project import ROOT
from .urls import NORMALIZER_VERSION, normalize_url

REPORTS = Path("url_explain/reports")
OUT = Path("artifacts/phase-c8")
LOCK = "bc81c0a3ef4df0132d199f4d954457fc62e5131dc786b1c10a3fc3f34059491d"


def digest(text):
    return sha256(text.encode()).hexdigest()


def draw(rows, label, n):
    eligible = sorted((row for row in rows if row[1] == label),
                      key=lambda row: (digest("phase-c8:42:row:" + row[0]), row[3], row[4]))
    if len(eligible) < n:
        raise ValueError(f"Insufficient rows for label {label}: {len(eligible)} < {n}")
    return eligible[:n]


def describe(rows):
    counts, coverage, dates = Counter(), Counter(), defaultdict(list)
    for url, label, group, source, index, date in rows:
        key = f"{source.split('/')[0]}:{label}"
        parts = urlsplit(url)
        route = "root" if parts.path in ("", "/") else "deep"
        counts[key] += 1
        coverage[f"{key}:{route}:{parts.scheme}:{'query' if parts.query else 'no_query'}"] += 1
        if date:
            dates[key].append(date)
    return {"rows": len(rows), "domains": len({row[2] for row in rows}), "class_counts": counts,
            "structure": coverage, "date_spans": {key: [min(v), max(v)] for key, v in dates.items()}}


def main(output_root=OUT, report_root=REPORTS):
    spec = metadata(REPORTS / "phase-c8-preregistration-v1.md")
    if spec["sha256"] != LOCK:
        raise ValueError("Preregistration changed")
    c1 = read_json(REPORTS / "phase-c1-verification-v1.json")
    c7 = read_json(REPORTS / "phase-c7-phreshphish-intake-v1.json")
    if metadata(Path(c1["row_manifest"]["path"])) != c1["row_manifest"]:
        raise ValueError("Phase C.1 manifest changed")
    if c7["unavailable_shards"] or any(c7["historical_overlap_after_filtering"].values()):
        raise ValueError("Phase C.7 projection is incomplete or overlapping")
    for evidence in (c1, c7):
        if evidence["normalizer"] != NORMALIZER_VERSION or evidence["domain_grouping"] != PSL_VERSION:
            raise ValueError("Preprocessing settings differ")
    phi_path = Path("url_explain/partitions/train.csv")
    if metadata(phi_path) != c1["verified_inputs"][phi_path.as_posix()]:
        raise ValueError("PhiUSIIL training input changed")
    with phi_path.open(encoding="utf-8-sig", newline="") as file:
        phi = list(csv.DictReader(file))
    phi_roles = defaultdict(list)
    pointers = defaultdict(list)
    with Path(c1["row_manifest"]["path"]).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            role, position = row["role"], int(row["source_data_row_1based"])
            if role in {"calibration", "urlphish_v2", "hannousse_v3"}:
                pointers[role].append(row)
            if role not in {"fit", "development"}:
                continue
            raw = phi[position-1]
            url, label = normalize_url(raw["url"]), int(raw["label"])
            group = domain_group(url)
            if (digest(url), digest(group), label) != (
                    row["normalized_url_sha256"], row["domain_group_sha256"], int(row["label"])):
                raise ValueError("PhiUSIIL source pointer does not match")
            phi_roles[role].append((url, label, group, "phiusiil/train", position, None))

    phresh_rows = Path(c7["row_manifest"]["path"])
    if metadata(phresh_rows) != c7["row_manifest"]:
        raise ValueError("Phase C.7 retained manifest changed")
    shards = {Path(item["path"]).name: item for item in c7["audited_shards"]}
    projected = {}
    for name, evidence in shards.items():
        path = ROOT / "projection" / name
        if metadata(path)["sha256"] != evidence["sha256"]:
            raise ValueError("Phase C.7 projection changed")
        projected[name] = pq.read_table(path).to_pylist()
    phresh = defaultdict(list)
    with phresh_rows.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            shard, position = row["shard"], int(row["row_1based"])
            raw = projected[shard][position-1]
            if (raw["sha256"], raw["label"], raw["date"].isoformat()) != (
                    row["publisher_sample_sha256"], row["label"], row["collection_date"]):
                raise ValueError("PhreshPhish source pointer does not match")
            url = normalize_url(raw["url"])
            group = domain_group(url)
            bucket = int(digest("phase-c8:42:domain:" + group)[:8], 16) % 100
            role = "calibration" if bucket < 25 else "development" if bucket < 35 else "fit"
            phresh[role].append((url, {"benign": 0, "phish": 1}[raw["label"]], group,
                                 f"phreshphish/{shard}", position, row["collection_date"]))

    target_roles = verified_rows(c1)
    scored = defaultdict(list)
    for role, rows in target_roles.items():
        for (url, label, group), pointer in zip(rows, sorted(pointers[role],
                                            key=lambda row: int(row["source_data_row_1based"])), strict=True):
            if digest(url) != pointer["normalized_url_sha256"]:
                raise ValueError("Evaluation pointer order mismatch")
            scored[role].append((url, label, group, pointer["source"],
                                 int(pointer["source_data_row_1based"]), None))
    anchor, control_only, mixed_only = [], [], []
    for label in (0, 1):
        ranked = draw(phi_roles["fit"], label, 50000)
        anchor.extend(ranked[:25000])
        control_only.extend(ranked[25000:])
        mixed_only.extend(draw(phresh["fit"], label, 25000))
    plans = {
        "fit_shared_anchor": anchor, "fit_control_only": control_only, "fit_mixture_only": mixed_only,
        "development": phi_roles["development"] + draw(phresh["development"], 0, 6000) + draw(phresh["development"], 1, 6000),
        "calibration": [row for row in scored["calibration"] if row[1] == 0] + draw(phresh["calibration"], 0, 18076),
        "selection_urlphish_v2": scored["urlphish_v2"], "selection_hannousse_v3": scored["hannousse_v3"],
    }
    if len(plans["calibration"]) != 36152:
        raise ValueError("Shared calibration population differs from preregistration")
    independent = {key: rows for key, rows in plans.items() if not key.startswith("fit_")}
    independent["fit_union"] = anchor + control_only + mixed_only
    keys = {role: ({r[2] for r in rows}, {r[0] for r in rows}, {equivalent(r[0]) for r in rows})
            for role, rows in independent.items()}
    overlaps = {f"{a}/{b}": dict(zip(("domain", "url", "equivalent_url"),
                (len(left & right) for left, right in zip(keys[a], keys[b]))))
                for a, b in combinations(sorted(keys), 2)}
    if any(n for check in overlaps.values() for n in check.values()):
        raise ValueError("Split roles overlap")
    output_root.mkdir(exist_ok=True)
    output = output_root / "split-rows-v1.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("assignment", "source", "row_1based", "label", "url_sha256", "domain_sha256", "collection_date"))
        for assignment, rows in sorted(plans.items()):
            for url, label, group, source, index, date in sorted(rows, key=lambda row: (row[3], row[4])):
                writer.writerow((assignment, source, index, label, digest(url), digest(group), date))
    audit = {"preregistration": spec, "row_manifest": metadata(output), "split_code": metadata(Path(__file__)),
             "inputs": {"phase_c1": c1["row_manifest"], "phase_c7": c7["row_manifest"], "phresh_release": c7["revision"]},
             "assignments": {role: describe(rows) for role, rows in plans.items()},
             "training_arms": {"control": describe(anchor+control_only), "mixture": describe(anchor+mixed_only)},
             "phresh_pool_before_sampling": {role: describe(rows) for role, rows in phresh.items()},
             "calibration_allowances": {"0.1%": 36, "0.01%": 3},
             "known_domain_and_url_intersections": overlaps,
             "historical_protocol_only": True}
    (report_root / "phase-c8-split-verification-v1.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True)+"\n", encoding="utf-8")


    return plans

if __name__ == "__main__":
    main()
