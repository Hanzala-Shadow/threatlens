"""Vary benign contact and identifier formats without consuming reserved messages."""

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from message.broader import conversation_split, record
from message.data import read_csv, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import sha256

KINDS = ("plain", "url", "url", "url", "url", "phone", "phone", "email", "number", "plain")


def vary(row):
    if row["source"] != "finee_weak_negative" or row["label"] != "0":
        raise ValueError("Contact variations require a weak benign FinEE parent")
    digest = hashlib.sha256(("contact-v1:" + row["message_id"]).encode()).hexdigest()
    kind = KINDS[int(digest[:8], 16) % len(KINDS)]
    text = row["text"]
    if kind == "url":
        text += " https://records.example.invalid/" + digest[:12]
    elif kind == "phone":
        text += " Information desk: 07700900123."
    elif kind == "email":
        text += " Information desk: records@example.invalid."
    elif kind == "number":
        reference = str(int(digest[:12], 16)).zfill(15)[:12]
        text += " Reference ID: " + reference + "."
    item = record(text, 0, "finee_weak_negative" + ("_" + kind if kind != "plain" else ""))
    if item is None:
        raise ValueError("Contact variation exceeds the supported message size")
    item["group_id"] = row["group_id"]
    return item, kind


def prepare(root, base):
    root, base = Path(root), Path(base)
    if root.exists():
        raise ValueError("Preserve earlier contact-coverage snapshots")
    prior = json.loads((base / "splits/manifest.json").read_text())
    if sha256(base / "processed/messages.csv") != prior["dataset_sha256"]:
        raise ValueError("Base processed snapshot changed")
    parts = {name: read_csv(base / f"splits/{name}.csv") for name in prior["splits"]}
    for name in parts:
        if sha256(base / f"splits/{name}.csv") != prior["splits"][name]["sha256"]:
            raise ValueError("Base split changed")
    references = dict(prior["evaluation_references"])
    for name in ["validation", "test"]:
        path = base / f"splits/{name}.csv"
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Protected reference changed")
    original = read_csv(base / "processed/messages.csv")
    parents = [r for r in original if r["source"] == "finee_weak_negative"]
    if len(parents) != 20000:
        raise ValueError("Unexpected parent FinEE cohort")
    transformed, lineage = [], {}
    for parent in parents:
        item, kind = vary(parent)
        if item["message_id"] in lineage:
            raise ValueError("Contact variations created a duplicate")
        transformed.append(item)
        lineage[item["message_id"]] = {
            "parent_message_id": parent["message_id"],
            "kind": kind,
            "parent_group_id": parent["group_id"],
        }
    preserved = [r for r in original if r["source"] != "finee_weak_negative"]
    # Every old non-FinEE group is protected as well, including NUS development groups.
    reserved = preserved + [r for path in references for r in read_csv(path)]
    retained, overlap = exclude_reference(reserved, transformed, normalizer=financial_contact)
    fitting, diagnostic = conversation_split(retained)
    if not fitting or not diagnostic:
        raise ValueError("Insufficient unoverlapped contact-format groups")
    if (
        sha256(base / "development-conversations.csv")
        != prior["conversation_development"]["sha256"]
    ):
        raise ValueError("Previous weak diagnostic changed")
    nus_diagnostic = [
        r
        for r in read_csv(base / "development-conversations.csv")
        if r["source"] == "nus_weak_negative"
    ]
    parts["train"] = [r for r in parts["train"] if r["source"] != "finee_weak_negative"] + fitting
    combined_diagnostic = nus_diagnostic + diagnostic
    shutil.copytree(base, root)
    for name, rows in parts.items():
        write_csv(root / f"splits/{name}.csv", rows)
    for name in ["validation", "test"]:
        if sha256(root / f"splits/{name}.csv") != prior["splits"][name]["sha256"]:
            raise ValueError("Contact augmentation changed a gold split")
    write_csv(
        root / "processed/messages.csv", sorted(preserved + retained, key=lambda r: r["message_id"])
    )
    write_csv(root / "development-conversations.csv", combined_diagnostic)
    write_json(root / "contact-lineage.json", lineage)
    policy = {
        "version": "contact-v1",
        "parent_rows": len(parents),
        "retained_rows": len(retained),
        "kind_counts": dict(Counter(lineage[r["message_id"]]["kind"] for r in retained)),
        "lineage_sha256": sha256(root / "contact-lineage.json"),
        "overlap": overlap,
        "additional_reference": "All non-FinEE rows of the checksum-verified base processed pool",
        "additional_reference_rows": len(preserved),
        "weight": 0.5,
        "partition_policy": "Re-group parent-linked weak variants and reserve whole weak groups.",
        "label_policy": "Assumed benign; authored format changes, never gold acceptance labels.",
        "destinations": "Inert .invalid URLs/email and the project's fictitious contact number.",
    }
    manifest = {
        **prior,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "base_manifest_sha256": sha256(base / "splits/manifest.json"),
        "evaluation_references": references,
        "contact_variation": policy,
        "parent_financial_coverage": prior["financial_coverage"],
        "financial_coverage": {
            "parent_snapshot": str(base),
            "parent_retained_sha256": prior["financial_coverage"]["retained_sha256"],
            "role": "Authored contact/reference formats on weak FinEE parents",
            "fitting_rows": len(fitting),
            "diagnostic_rows": len(diagnostic),
        },
        "conversation_development": {
            "rows": len(combined_diagnostic),
            "sha256": sha256(root / "development-conversations.csv"),
            "source_counts": dict(Counter(r["source"] for r in combined_diagnostic)),
        },
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(r["label"] for r in rows)),
                "source_class_counts": dict(Counter(r["source"] + ":" + r["label"] for r in rows)),
                "groups": len({r["group_id"] for r in rows}),
            }
            for name, rows in parts.items()
        },
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "frozen_for_model_version": "message-0.13.0",
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/contact-0.13.0"))
    parser.add_argument("--base", type=Path, default=Path("data/coverage-0.12.0"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.base), indent=2))
