"""Count exact TRAIN label coherence without fitting or reading held-out rows."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from message.intent_features import contact_independent_text

ROOT = Path(__file__).resolve().parents[1]
POLICY_SHA256 = "e78e8674a57e2a48fe9eb4e8093125055259768acd38712e2b0a7b102645b0dc"


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def digest(body, algorithm="sha256"):
    return hashlib.new(algorithm, body).hexdigest()


def load_policy(root=ROOT):
    body = (root / "message/train_projection_audit_policy.json").read_bytes()
    require(digest(body) == POLICY_SHA256, "Fixed TRAIN audit policy changed")
    policy = json.loads(body)
    bindings = {"message/" + n: h for n, h in policy["frozen_projection_code"].items()}
    for entry in [policy["dependency_lock"], policy["training_pointer"]]:
        bindings[entry["path"]] = entry["sha256"]
    for key in ["fit_report", "cache_manifest"]:
        bindings[policy["motivation"][key]] = policy["motivation"][key + "_sha256"]
    for name, expected in bindings.items():
        path = root / name
        require(
            not path.is_symlink() and digest(path.read_bytes()) == expected, "Bound input changed"
        )
    return policy


def runtime(root, policy):
    require(
        root.parent == Path("/content") and root.name.startswith("threatlens-train-coherence-"),
        "Use a fresh isolated cloud TRAIN audit checkout",
    )
    require(platform.python_version() == policy["python_version"], "Pinned Python required")
    versions = {}
    for line in (root / policy["dependency_lock"]["path"]).read_text().splitlines():
        if line and not line.startswith(("#", " ")):
            name, expected = line.split("==")
            versions[name] = importlib.metadata.version(name)
            require(versions[name].split("+")[0] == expected, "Pinned dependency changed")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    return {"python": platform.python_version(), "source_commit": source, "versions": versions}


def select_training_objects(body, policy):
    pointer = policy["training_pointer"]
    require(
        len(body) <= 262144
        and digest(body, "md5") == pointer["directory_md5"].removesuffix(".dir"),
        "Original training directory object changed",
    )
    entries = json.loads(body)
    require(len(entries) == pointer["directory_files"], "Training directory membership changed")
    files = {}
    for entry in entries:
        name = entry["relpath"]
        path = PurePosixPath(name)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and str(path) == name
            and name not in files
            and re.fullmatch("[a-f0-9]{32}", entry["md5"]),
            "Unsafe or duplicate training object entry",
        )
        files[name] = entry["md5"]
    require(set(policy["retrieval_allowlist"]) <= set(files), "Allowlisted TRAIN object missing")
    return {name: files[name] for name in policy["retrieval_allowlist"]}


def group_summary(groups, rows, buckets):
    sizes = {
        name: {"groups": 0, "rows": 0, "mixed_label_groups": 0, "mixed_label_rows": 0}
        for name in buckets
    }
    conflict_rows = set()
    duplicated_rows = mixed_groups = 0
    for indices in groups.values():
        count = len(indices)
        mixed = len({rows[i]["label"] for i in indices}) > 1
        if count > 1:
            duplicated_rows += count
        if mixed:
            mixed_groups += 1
            conflict_rows.update(indices)
        name = next(
            n for n, (lo, hi) in buckets.items() if lo <= count and (hi is None or count <= hi)
        )
        entry = sizes[name]
        entry["groups"] += 1
        entry["rows"] += count
        entry["mixed_label_groups"] += int(mixed)
        entry["mixed_label_rows"] += count if mixed else 0
    return {
        "groups": len(groups),
        "duplicate_groups": sum(len(v) > 1 for v in groups.values()),
        "rows_in_duplicate_groups": duplicated_rows,
        "duplicate_excess_rows": len(rows) - len(groups),
        "mixed_label_groups": mixed_groups,
        "rows_in_mixed_label_groups": len(conflict_rows),
        "mixed_label_row_counts": dict(
            sorted(Counter(rows[i]["label"] for i in conflict_rows).items())
        ),
        "size_buckets": sizes,
    }, conflict_rows


def audit_rows(rows, policy):
    require(len(rows) == policy["training_rows"], "TRAIN row count changed")
    require(all(set(policy["required_csv_fields"]) <= set(r) for r in rows), "TRAIN schema changed")
    require(
        all(r["label"] in {"0", "1"} for r in rows), "TRAIN labels must be explicit binary values"
    )
    require(
        dict(Counter(r["source"] for r in rows)) == policy["training_source_counts"],
        "TRAIN source counts changed",
    )
    raw, projected = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        raw[row["text"]].append(i)
        projected[contact_independent_text(row["text"])].append(i)
    unique = list(projected)
    projection_digest = digest(json.dumps(unique, ensure_ascii=False).encode())
    require(len(unique) == policy["projected_unique_inputs"], "TRAIN projected count changed")
    require(
        projection_digest == policy["projection_order_sha256"], "TRAIN projection order changed"
    )
    raw_summary, raw_conflicts = group_summary(raw, rows, policy["fixed_group_size_buckets"])
    projected_summary, projected_conflicts = group_summary(
        projected, rows, policy["fixed_group_size_buckets"]
    )
    spanning = {"multiple_raw_texts": 0, "multiple_sources": 0, "multiple_original_groups": 0}
    for indices in projected.values():
        if len(indices) > 1:
            for name, field in [
                ("multiple_raw_texts", "text"),
                ("multiple_sources", "source"),
                ("multiple_original_groups", "group_id"),
            ]:
                spanning[name] += int(len({rows[i][field] for i in indices}) > 1)
    sources = {}
    for source in sorted(policy["training_source_counts"]):
        indices = [i for i, row in enumerate(rows) if row["source"] == source]
        sources[source] = {
            "rows": len(indices),
            "label_counts": dict(sorted(Counter(rows[i]["label"] for i in indices).items())),
            "raw_conflict_rows": sum(i in raw_conflicts for i in indices),
            "projected_conflict_rows": sum(i in projected_conflicts for i in indices),
        }
    return {
        "training_rows": len(rows),
        "label_counts": dict(sorted(Counter(r["label"] for r in rows).items())),
        "original_group_count": len({r["group_id"] for r in rows}),
        "message_id_count": len({r["message_id"] for r in rows}),
        "projection_order_sha256": projection_digest,
        "raw_text_groups": raw_summary,
        "projected_text_groups": projected_summary,
        "projected_duplicate_groups_spanning": spanning,
        "sources": sources,
    }


def run(root, output, retrieval):
    root, output, retrieval = map(lambda p: Path(p).resolve(), [root, output, retrieval])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "stage": "train-projection-coherence-2026-11-11",
        "status": "failed",
        "policy_sha256": POLICY_SHA256,
        "training_csv_reads": 0,
        **{
            k: 0
            for k in [
                "classifier_candidates",
                "classifier_fits",
                "provider_feature_calls",
                "feature_matrix_reads",
                "development_csv_reads",
                "heldout_csv_reads",
                "accuracy_evaluations",
                "threshold_searches",
                "label_changes",
                "row_removals",
                "model_runs",
            ]
        },
        "use": "TRAIN label-coherence counts only; no model, data change or acceptance.",
    }
    try:
        policy = load_policy(root)
        report["runtime"] = runtime(root, policy)
        evidence = json.loads(retrieval.read_bytes())
        require(evidence["stage"] == report["stage"], "Retrieval stage changed")
        require(evidence["source_commit"] == report["runtime"]["source_commit"], "Source changed")
        require(evidence["policy_sha256"] == POLICY_SHA256, "Retrieval policy changed")
        require(
            evidence["directory_md5"] == policy["training_pointer"]["directory_md5"]
            and evidence["directory_object_gets"] == 1
            and evidence["data_object_gets"] == 2
            and evidence["whole_directory_pulled"] is False,
            "Retrieval exceeded its fixed scope",
        )
        require(
            set(evidence["original_files"]) == set(policy["retrieval_allowlist"]),
            "Unexpected retrieved population",
        )
        inputs = {}
        for name, expected in policy["retrieval_allowlist"].items():
            path = root / "data/intent-0.14.0" / name
            require(not any(p.is_symlink() for p in [path, *path.parents]), "Symlinked TRAIN input")
            body = path.read_bytes()
            if name.endswith("train.csv"):
                report["training_csv_reads"] += 1
            record = evidence["original_files"][name]
            require(set(record) == {"sha256", "md5", "size"}, "Unexpected retrieval metadata")
            require(
                digest(body) == expected["sha256"] == record["sha256"]
                and digest(body, "md5") == record["md5"]
                and len(body) == record["size"] <= expected["maximum_bytes"],
                "Original TRAIN input bytes changed",
            )
            inputs[name] = body
        manifest = json.loads(inputs["splits/manifest.json"])
        require(
            manifest["splits"]["train"]["sha256"]
            == policy["retrieval_allowlist"]["splits/train.csv"]["sha256"],
            "Original split manifest changed",
        )
        csv.field_size_limit(16 * 1024 * 1024)
        rows = list(csv.DictReader(io.StringIO(inputs["splits/train.csv"].decode("utf-8-sig"))))
        report["counts"] = audit_rows(rows, policy)
        report["original_files"] = evidence["original_files"]
        report["retrieval_evidence_sha256"] = digest(retrieval.read_bytes())
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc) if isinstance(exc, AuditError) else "Integrity or parsing failed",
        }
    with (output / "coherence.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieval-evidence", type=Path, required=True)
    args = parser.parse_args()
    result = run(ROOT, args.output, args.retrieval_evidence)
    print(
        json.dumps({"status": result["status"], "training_csv_reads": result["training_csv_reads"]})
    )
    raise SystemExit(0 if result["status"] == "passed" else 1)
