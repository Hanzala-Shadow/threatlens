"""Add weak financial-notification coverage without changing gold or external labels."""

import argparse
import json
import shutil
import subprocess
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

from message.broader import conversation_split, deduplicate, record
from message.data import read_csv, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import sha256

SOURCE = {
    "repository": "https://huggingface.co/datasets/Ranjit0034/finee-dataset",
    "revision": "1ba5f56f22ee8fa28bbb77eac367dad9e078d877",
    "file": "data/train.jsonl",
    "sha256": "008cb55b8de5b4ab0e48c2cbb8b665e8bc277e46d309848adccb552515a791a2",
    "bytes": 197977234,
    "rows": 137267,
    "licence": "Apache-2.0 (publisher dataset card)",
    "author": "Ranjit Behera (2026)",
    "role": "Assumed-benign transaction notifications; weak training/development only",
    "limitations": [
        "Entity-extraction corpus, without independently reviewed phishing/benign labels.",
        "Publisher reports mostly grammar/Markov-generated examples and a small real component.",
        "Generation, anonymization, and annotation claims are not independently audited.",
        "Only the published train file is used; no claim of independent acceptance accuracy.",
    ],
}
PREFIXES = (
    "Extract the financial entities from the following message:",
    "Extract structured data from this bank notification:",
    "Identify transaction details in this message:",
    "Identify and extract all transaction details:",
    "Parse this banking SMS and extract entities:",
    "Extract financial entities from this message:",
    "Parse the financial information from this banking message:",
    "Analyze this transaction message and extract details:",
)


def message_text(value):
    messages = value.get("messages")
    if not isinstance(messages, list) or [m.get("role") for m in messages] != [
        "system",
        "user",
        "assistant",
    ]:
        raise ValueError("Unexpected FinEE message schema")
    user = messages[1].get("content")
    if not isinstance(user, str):
        raise ValueError("Invalid FinEE user content")
    for prefix in PREFIXES:
        if user.startswith(prefix):
            body = user[len(prefix) :].strip()
            if not body:
                break
            return body
    raise ValueError("Unknown FinEE extraction instruction; audit before proceeding")


def source_rows(path, maximum=20000):
    rows, counts, per_template = [], Counter(), Counter()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            value = json.loads(line)
            text = message_text(value)
            counts["publisher_rows"] += 1
            if any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in text):
                counts["non_latin_script_excluded"] += 1
                continue
            row = record(text, 0, "finee_weak_negative")
            if row is None:
                counts["empty_or_oversized"] += 1
                continue
            rows.append(row)
    if counts["publisher_rows"] != SOURCE["rows"]:
        raise ValueError("FinEE row count changed")
    rows, conflicts = deduplicate(rows)
    if conflicts:
        raise ValueError("Unexpected FinEE label conflicts")
    retained = []
    # Fixed hash order and a template cap prevent numerical variants dominating training.
    for row in rows:
        key = financial_contact(row["text"])
        if per_template[key] < 10:
            retained.append(row)
            per_template[key] += 1
        if len(retained) == maximum:
            break
    counts["distinct_records"] = len(rows)
    counts["retained_before_overlap"] = len(retained)
    return retained, dict(counts)


def prepare(root, base, source_root):
    root, base, source_root = Path(root), Path(base), Path(source_root)
    if root.exists() or (
        source_root.exists() and any(p.name != "train.jsonl" for p in source_root.iterdir())
    ):
        raise ValueError("Preserve completed coverage and source snapshots")
    prior = json.loads((base / "splits/manifest.json").read_text())
    parts = {name: read_csv(base / f"splits/{name}.csv") for name in prior["splits"]}
    for name in parts:
        if sha256(base / f"splits/{name}.csv") != prior["splits"][name]["sha256"]:
            raise ValueError("Base split changed")
    if sha256(base / "processed/messages.csv") != prior["dataset_sha256"]:
        raise ValueError("Base processed snapshot changed")
    references = dict(prior["evaluation_references"])
    references[str(base / "splits/test.csv")] = sha256(base / "splits/test.csv")
    english = Path("data/english-external-0.12.0")
    english_manifest = json.loads((english / "manifest.json").read_text())
    if sha256(english / "messages.csv") != english_manifest["messages_sha256"]:
        raise ValueError("Reserved English cohort changed before coverage preparation")
    references[str(english / "messages.csv")] = english_manifest["messages_sha256"]
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Protected evaluation reference changed")
    source_root.mkdir(parents=True, exist_ok=True)
    path = source_root / "train.jsonl"
    url = SOURCE["repository"] + "/resolve/" + SOURCE["revision"] + "/" + SOURCE["file"]
    size = path.stat().st_size if path.exists() else 0
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as response, path.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > SOURCE["bytes"]:
                    raise ValueError("FinEE download exceeds pinned size")
                stream.write(chunk)
    if size != SOURCE["bytes"] or sha256(path) != SOURCE["sha256"]:
        raise ValueError("FinEE checksum or size mismatch")
    candidates, accounting = source_rows(path)
    original = read_csv(base / "processed/messages.csv")
    # Also protect all existing training/development groups so new weak labels cannot
    # replace explicit labels, join gold splits, or break complete authored families.
    reserved = original + [r for p in references for r in read_csv(p)]
    retained, overlap = exclude_reference(reserved, candidates, normalizer=financial_contact)
    fitting, diagnostic = conversation_split(retained)
    if not fitting or not diagnostic:
        raise ValueError("Obtain more distinct unoverlapped weak financial groups")
    write_csv(source_root / "retained.csv", retained)
    write_json(
        source_root / "manifest.json",
        {
            **SOURCE,
            "url": url,
            "accounting": accounting,
            "overlap": overlap,
            "fitting_rows": len(fitting),
            "diagnostic_rows": len(diagnostic),
            "retained_sha256": sha256(source_root / "retained.csv"),
        },
    )
    shutil.copytree(base, root)
    parts["train"] += fitting
    for name, rows in parts.items():
        write_csv(root / f"splits/{name}.csv", rows)
    if any(
        sha256(root / f"splits/{name}.csv") != prior["splits"][name]["sha256"]
        for name in ["validation", "test"]
    ):
        raise ValueError("Weak coverage changed a gold split")
    previous_diagnostic = read_csv(base / "development-conversations.csv")
    if (
        sha256(base / "development-conversations.csv")
        != prior["conversation_development"]["sha256"]
    ):
        raise ValueError("Previous weak diagnostic changed")
    combined_diagnostic = previous_diagnostic + diagnostic
    write_csv(root / "development-conversations.csv", combined_diagnostic)
    write_csv(
        root / "processed/messages.csv", sorted(original + retained, key=lambda r: r["message_id"])
    )
    manifest = {
        **prior,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "base_manifest_sha256": sha256(base / "splits/manifest.json"),
        "evaluation_references": references,
        "sources": prior["sources"] + [SOURCE],
        "financial_coverage": json.loads((source_root / "manifest.json").read_text()),
        "training_weight_policy": {**prior["training_weight_policy"], "finee_weak_negative": 0.5},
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
        "gold_split_policy": (
            "Keep paired-family gold validation/test unchanged; weak labels never join them."
        ),
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "frozen_for_model_version": "message-0.12.0",
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/coverage-0.12.0"))
    parser.add_argument("--base", type=Path, default=Path("data/paired-0.11.0"))
    parser.add_argument("--source-root", type=Path, default=Path("data/finee-0.12.0"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.base, args.source_root), indent=2))
