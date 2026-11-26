"""Regroup fitting data under contact-independent features without consuming old tests."""

import argparse
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from message.data import group_rows, read_csv, split_rows, write_csv, write_json
from message.intent_features import contact_independent_text
from message.model import sha256
from message.train import WEAK_SOURCES


def projection_audit(parts, diagnostic):
    populations = {**parts, "weak": diagnostic}
    projected, owners = [], []
    for name, rows in populations.items():
        projected += [dict(row, text=contact_independent_text(row["text"])) for row in rows]
        owners += [name] * len(rows)
    group_rows(projected)
    groups = {
        name: {
            row["group_id"] for row, owner in zip(projected, owners, strict=True) if owner == name
        }
        for name in populations
    }
    overlaps = {}
    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
        ("train", "weak"),
        ("validation", "weak"),
        ("test", "weak"),
    ]:
        shared = groups[a] & groups[b]
        overlaps[a + "__" + b] = {
            "groups": len(shared),
            "rows": dict(
                Counter(
                    owner
                    for row, owner in zip(projected, owners, strict=True)
                    if row["group_id"] in shared and owner in [a, b]
                )
            ),
        }
    return {
        "populations": {name: len(rows) for name, rows in populations.items()},
        "empty_projected_messages": {
            name: sum(
                not row["text"]
                for row, owner in zip(projected, owners, strict=True)
                if owner == name
            )
            for name in populations
        },
        "cross_partition": overlaps,
        "role": "Pre-fit projection audit; original predictions and cohort membership unchanged.",
    }


def regroup(reference, fitting, diagnostic):
    populations = [reference, diagnostic, fitting]
    projected = [
        dict(row, text=contact_independent_text(row["text"]))
        for population in populations
        for row in population
    ]
    group_rows(projected)
    a, b = len(reference), len(reference) + len(diagnostic)
    reserved = {row["group_id"] for row in projected[:a]}
    weak_development = [
        dict(row, group_id=value["group_id"])
        for row, value in zip(diagnostic, projected[a:b], strict=True)
        if value["group_id"] not in reserved and value["text"]
    ]
    diagnostic_groups = {row["group_id"] for row in weak_development}
    labels = defaultdict(set)
    for row in projected[b:]:
        labels[row["text"]].add(row["label"])
    ambiguous = {row["group_id"] for row in projected[b:] if len(labels[row["text"]]) > 1}
    explicit_groups = {
        value["group_id"]
        for row, value in zip(fitting, projected[b:], strict=True)
        if row["source"] not in WEAK_SOURCES
    }
    retained, removed, lineage = [], Counter(), {}
    for row, value in zip(fitting, projected[b:], strict=True):
        group = value["group_id"]
        reason = (
            "protected_reference_overlap"
            if group in reserved
            else "weak_development_overlap"
            if group in diagnostic_groups
            else "conflicting_projected_labels"
            if group in ambiguous
            else "empty_projection"
            if not value["text"]
            else "weak_duplicate_of_explicit_group"
            if row["source"] in WEAK_SOURCES and group in explicit_groups
            else None
        )
        if reason:
            removed[reason] += 1
        else:
            retained.append(dict(row, group_id=group))
            lineage[row["message_id"]] = {
                "previous_group": row["group_id"],
                "projected_group": group,
            }
    return (
        retained,
        weak_development,
        {
            "reference_rows": len(reference),
            "fitting_rows_before": len(fitting),
            "weak_development_rows_before": len(diagnostic),
            "weak_development_rows_after": len(weak_development),
            "removed_fitting_rows": dict(removed),
            "fitting_rows_after": len(retained),
            "method": "Contact-independent text; supplied family links; MinHash128/Jaccard >=0.85",
        },
        lineage,
    )


def prepare(root, base, malawi, reserved_references=None):
    root, base, malawi = Path(root), Path(base), Path(malawi)
    if root.exists():
        raise ValueError("Preserve the contact-independent trial snapshot")
    original = json.loads((base / "splits/manifest.json").read_text())
    cohort = json.loads((malawi / "manifest.json").read_text())
    if (
        sha256(base / "processed/messages.csv") != original["dataset_sha256"]
        or sha256(malawi / "messages.csv") != cohort["messages_sha256"]
        or cohort["frozen_model"]["dataset_sha256"] != original["dataset_sha256"]
        or cohort["frozen_model"]["split_manifest_sha256"] != sha256(base / "splits/manifest.json")
        or original["group_overlap"] != 0
    ):
        raise ValueError("Contact-independent source snapshot changed")
    parts = {}
    for name in ["train", "validation", "test"]:
        path = base / f"splits/{name}.csv"
        if sha256(path) != original["splits"][name]["sha256"]:
            raise ValueError("Contact-independent split changed")
        parts[name] = read_csv(path)
    weak_path = base / "development-conversations.csv"
    if sha256(weak_path) != original["conversation_development"]["sha256"]:
        raise ValueError("Original weak diagnostic changed")
    weak_development = read_csv(weak_path)
    if any(row["source"] not in WEAK_SOURCES or row["label"] != "0" for row in weak_development):
        raise ValueError("Invalid weak diagnostic")
    references = dict(original["evaluation_references"])
    for path in [
        malawi / "messages.csv",
        base / "splits/test.csv",
        base / "splits/validation.csv",
        *(reserved_references or []),
    ]:
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Contact-independent protected reference changed")
    reference_rows = [row for path in references for row in read_csv(path)]
    audit = projection_audit(parts, weak_development)
    retained, diagnostic, accounting, lineage = regroup(
        reference_rows, parts["train"], weak_development
    )
    gold = [row for row in retained if row["source"] not in WEAK_SOURCES]
    weak_training = [row for row in retained if row["source"] in WEAK_SOURCES]
    new_parts = split_rows(gold)
    new_parts["train"] += weak_training
    memberships = [{row["group_id"] for row in rows} for rows in [*new_parts.values(), diagnostic]]
    if any(a & b for i, a in enumerate(memberships) for b in memberships[i + 1 :]):
        raise ValueError("Contact-independent partition overlap")
    if not diagnostic or set(row["source"] for row in diagnostic) != set(
        row["source"] for row in weak_development
    ):
        raise ValueError("A required weak development population disappeared")
    shutil.copytree(base, root)
    for name, rows in new_parts.items():
        write_csv(root / f"splits/{name}.csv", rows)
    write_csv(root / "development-conversations.csv", diagnostic)
    write_csv(
        root / "processed/messages.csv",
        sorted(retained + diagnostic, key=lambda row: row["message_id"]),
    )
    write_json(root / "projected-lineage.json", lineage)
    manifest = {
        **original,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "evaluation_references": references,
        "contact_independent_features": True,
        "contact_independent_trial": {
            "base_manifest_sha256": sha256(base / "splits/manifest.json"),
            "base_input": str(base),
            "accounting": accounting,
            "original_partition_audit": audit,
            "group_lineage_sha256": sha256(root / "projected-lineage.json"),
            "pool_policy": (
                "Only the previous fitting split; previous gold validation/test remain protected."
            ),
            "current_internal_role": (
                "New group split from previously observed fitting corpus; "
                "not independent acceptance."
            ),
            "preserved_internal_test": str(base / "splits/test.csv"),
            "feature_policy": (
                "Remove normalized destination/numeric tokens; preserve action wording "
                "and extracted service destinations."
            ),
        },
        "group_overlap": 0,
        "conversation_development": {
            "rows": len(diagnostic),
            "sha256": sha256(root / "development-conversations.csv"),
            "source_counts": dict(Counter(row["source"] for row in diagnostic)),
        },
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(row["label"] for row in rows)),
                "source_class_counts": dict(
                    Counter(row["source"] + ":" + row["label"] for row in rows)
                ),
                "groups": len({row["group_id"] for row in rows}),
            }
            for name, rows in new_parts.items()
        },
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "frozen_for_model_version": "message-0.14.0",
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--malawi", type=Path, required=True)
    parser.add_argument("--reserved-reference", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.base, args.malawi, args.reserved_reference), indent=2))
