"""Prepare broader research training data without consuming the frozen evaluation sets."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from message.data import group_rows, read_csv, split_rows, write_csv, write_json
from message.extraction import TEXT_LIMIT, normalize
from message.features import canonicalize
from message.model import sha256

SOURCES = [
    {
        "name": "imc25.csv",
        "url": "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/a6175560b57387199871e51fbef6bc523d2516b4/dataset/final_dataset_output.csv",
        "sha256": "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64",
        "licence": "CC-BY-4.0",
        "authors": "Agarwal, Papasavva, Suarez-Tangil, and Vasek (2025)",
        "record": "https://doi.org/10.1145/3730567.3764431",
    },
    {
        "name": "nus.zip",
        "url": "https://raw.githubusercontent.com/kite1988/nus-sms-corpus/bf0a365170d324e61e4025edf363d400f1edd1a6/smsCorpus_en_xml_2015.03.09_all.zip",
        "sha256": "bf73d77fce35c703dab21826cd2c1698205358c2c25b2d43da1f08671b825bdc",
        "licence": "Public research corpus; no explicit redistribution licence. Research only.",
        "authors": "Tao Chen and Min-Yen Kan (2013)",
        "record": "https://github.com/kite1988/nus-sms-corpus",
        "label_note": (
            "Personal conversation assumed benign; weak training labels and optional "
            "development diagnostic, never gold evaluation labels."
        ),
    },
]
HF_REVISION = "9d7c131cc63187c54dfd069d8070776c82f0be45"
GATEWAY_SOURCE = {
    "name": "phishing_messages.csv",
    "url": "https://raw.githubusercontent.com/wspr-ncsu/sms-phishing/a4f18cedc9909cbf8234eea3c2028080a1e95cd4/phishing_messages.csv",
    "sha256": "d125c394af792faeb2b71b3f7100cad3b4cece02aff78cb4ec1fb9e7db90f230",
    "licence": "MIT",
    "authors": "Nahapetyan et al. (IEEE Symposium on Security and Privacy, 2024)",
    "record": "https://github.com/wspr-ncsu/sms-phishing",
    "label_note": (
        "Public gateway messages marked phishing by VirusTotal or APWG; language unverified."
    ),
}
for _split, _hash in [
    ("train", "9fb92ea7e185297f4dd66442a7ed5f11ffc82d501c1ca2ea38385f430b9fe18e"),
    ("validation", "a6a652087bbc328618cc39720a3ec66be53e106d9184dcf83791bc4da705a1fc"),
    ("test", "2719d61aaf82b4b38e256e7e0d5ecee4a19588a7f522b863c713a435d0dffa31"),
]:
    SOURCES.append(
        {
            "name": f"{_split}-00000-of-00001.parquet",
            "url": f"https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset/resolve/{HF_REVISION}/data/{_split}-00000-of-00001.parquet",
            "sha256": _hash,
            "licence": "MIT (dataset card)",
            "authors": "Shariul Islam (2025)",
            "record": "https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset",
            "label_note": "Explicit normal/promo/smish labels; collection method unspecified.",
        }
    )


def record(text, label, source):
    text = normalize(text)
    if not text.strip() or len(text.encode()) > TEXT_LIMIT:
        return None
    return {
        "message_id": hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(),
        "text": text,
        "label": str(label),
        "source": source,
        "group_id": "",
    }


def deduplicate(rows):
    seen, conflicts = {}, set()
    for row in rows:
        if row is None:
            continue
        key = row["message_id"]
        if key in seen and seen[key]["label"] != row["label"]:
            conflicts.add(key)
        if key not in seen or seen[key]["source"] == "nus_weak_negative":
            seen[key] = row
    return sorted(
        (r for k, r in seen.items() if k not in conflicts), key=lambda r: r["message_id"]
    ), len(conflicts)


def quarantine(reference, candidates):
    # Canonical entity tokens also join redacted public reports to unredacted duplicates.
    combined = [dict(r, text=canonicalize(r["text"])) for r in reference + candidates]
    group_rows(combined)
    forbidden = {r["group_id"] for r in combined[: len(reference)]}
    labels, explicit = {}, set()
    for row in combined[len(reference) :]:
        labels.setdefault(row["group_id"], set()).add(row["label"])
        if row["source"] != "nus_weak_negative":
            explicit.add(row["group_id"])
    contradictory = {group for group, values in labels.items() if len(values) > 1}
    retained, counts = [], Counter()
    for row, grouped in zip(candidates, combined[len(reference) :], strict=True):
        group = grouped["group_id"]
        reason = (
            "frozen_evaluation_overlap"
            if group in forbidden
            else (
                "conflicting_group_labels"
                if group in contradictory
                else (
                    "weak_duplicate_of_explicit_group"
                    if row["source"] == "nus_weak_negative" and group in explicit
                    else None
                )
            )
        )
        if reason:
            counts[reason] += 1
        else:
            retained.append(dict(row, group_id=group))
    return retained, dict(counts)


def conversation_split(rows):
    """Hold out whole weak-label groups for a development diagnostic, never a gold test."""
    fitting, diagnostic = [], []
    for row in rows:
        bucket = int(hashlib.sha256(row["group_id"].encode()).hexdigest(), 16) % 5
        (diagnostic if bucket == 0 else fitting).append(row)
    return fitting, diagnostic


def gateway_records(raw, limit):
    """Read the audited body column; the published header omits a sender column."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(reader) != [
        "messageID",
        "objectID",
        "destination number",
        "message",
        "time",
        "error in time",
    ]:
        raise ValueError("Unexpected gateway source header")
    rows = []
    for values in reader:
        if len(values) != 7:
            raise ValueError("Unexpected gateway record width")
        text = values[3]
        if 15 <= len(text) <= 1000 and sum(ord(c) < 128 for c in text) / len(text) >= 0.95:
            rows.append(record(text, 1, "ncsu_gateway_phishing"))
    rows, _ = deduplicate(rows)
    return rows[:limit]


def prepare(
    root,
    base,
    weak_limit,
    conversation_development=False,
    gateway=False,
    gateway_limit=10000,
    reviewed=None,
):
    import pyarrow.parquet as pq

    root, base = Path(root), Path(base)
    if weak_limit < 0 or gateway_limit < 0:
        raise ValueError("Source sample sizes cannot be negative")
    if (root / "splits/manifest.json").exists():
        raise ValueError("Use a new data directory to preserve the frozen splits")
    baseline = json.loads((base / "splits/manifest.json").read_text())
    for name, info in baseline["splits"].items():
        if sha256(base / f"splits/{name}.csv") != info["sha256"]:
            raise ValueError("Original split checksum mismatch")
    external = json.loads((base / "independent/manifest.json").read_text())
    for name, key in [("messages", "messages_sha256"), ("ordinary-spam", "ordinary_spam_sha256")]:
        if sha256(base / f"independent/{name}.csv") != external[key]:
            raise ValueError("Frozen external dataset checksum mismatch")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    sources = SOURCES + ([GATEWAY_SOURCE] if gateway else [])
    reviewed_manifest = None
    if reviewed:
        from message.pakistan import SOURCE as REVIEWED_SOURCE

        reviewed = Path(reviewed)
        reviewed_manifest = json.loads((reviewed / "manifest.json").read_text())
        if (
            reviewed_manifest["source"]["sha256"] != REVIEWED_SOURCE["sha256"]
            or sha256(reviewed / "training.csv") != reviewed_manifest["training_sha256"]
            or sha256(reviewed / "evaluation/manifest.json")
            != reviewed_manifest["evaluation_manifest_sha256"]
        ):
            raise ValueError("Reviewed source or frozen pool checksum mismatch")
        sources += [REVIEWED_SOURCE]
    for source in sources:
        path = raw / source["name"]
        if not path.exists():
            with urllib.request.urlopen(source["url"], timeout=120) as response:
                content = response.read(16 * 1024 * 1024 + 1)
            if len(content) > 16 * 1024 * 1024:
                raise ValueError("Training source exceeds size limit")
            path.write_bytes(content)
        if sha256(path) != source["sha256"]:
            raise ValueError("Training source checksum mismatch")
    rows = read_csv(base / "splits/train.csv") + read_csv(base / "splits/validation.csv")
    imc = read_csv(raw / "imc25.csv")
    allowed = {"banking", "delivery", "government", "telecom", "others", "hey mum/dad"}
    rows += [
        record(r["text"], 1, "imc25_smishing")
        for r in imc
        if r["language"] == "English" and r["scam_type"] in allowed
    ]
    hf = [
        r
        for source in SOURCES
        if source["name"].endswith(".parquet")
        for r in pq.read_table(raw / source["name"]).to_pylist()
    ]
    for row in hf:
        if row["source"] != "English":
            continue
        if row["label"] not in {"smish", "normal", "promo"}:
            raise ValueError("Unknown explicit SMS label")
        rows.append(record(row["text"], int(row["label"] == "smish"), "smishdetect_english"))
    if gateway:
        rows += gateway_records((raw / GATEWAY_SOURCE["name"]).read_bytes(), gateway_limit)
    if reviewed:
        extra = read_csv(reviewed / "training.csv")
        labels = {"pakistan_normal": "0", "pakistan_promotional": "0", "pakistan_fraud": "1"}
        if any(labels.get(row["source"]) != row["label"] for row in extra):
            raise ValueError("Unexpected reviewed training labels")
        rows += extra
    with zipfile.ZipFile(raw / "nus.zip") as archive:
        item = archive.getinfo("smsCorpus_en_2015.03.09_all.xml")
        if item.file_size > 64 * 1024 * 1024:
            raise ValueError("NUS XML exceeds size limit")
        with archive.open(item) as stream:
            tree = ET.parse(stream)
    weak = [record(node.findtext("text", ""), 0, "nus_weak_negative") for node in tree.getroot()]
    weak = [
        r
        for r in weak
        if r
        and 15 <= len(r["text"]) <= 1000
        and sum(ord(c) < 128 for c in r["text"]) / len(r["text"]) >= 0.95
    ]
    weak, _ = deduplicate(weak)
    # Sampling before any scoring, then leakage filtering; never replenish from test results.
    rows += weak[:weak_limit]
    rows, conflicts = deduplicate(rows)
    reference_paths = [
        base / "splits/test.csv",
        base / "independent/messages.csv",
        base / "independent/ordinary-spam.csv",
    ]
    if reviewed:
        reference_paths += [
            reviewed / "evaluation/messages.csv",
            reviewed / "evaluation/ordinary-spam.csv",
        ]
    reference = [r for path in reference_paths for r in read_csv(path)]
    rows, removed = quarantine(reference, rows)
    explicit = [r for r in rows if r["source"] != "nus_weak_negative"]
    parts = split_rows(explicit)
    weak_rows = [r for r in rows if r["source"] == "nus_weak_negative"]
    diagnostic = []
    if conversation_development:
        weak_rows, diagnostic = conversation_split(weak_rows)
        write_csv(root / "development-conversations.csv", diagnostic)
    parts["train"] += weak_rows
    for name, values in parts.items():
        write_csv(root / f"splits/{name}.csv", values)
    write_csv(root / "processed/messages.csv", rows)
    manifest = {
        "seed": 42,
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "sources": sources,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "reviewed_sms": {
            "source": reviewed_manifest["source"],
            "training_sha256": reviewed_manifest["training_sha256"],
            "evaluation_manifest_sha256": reviewed_manifest["evaluation_manifest_sha256"],
        }
        if reviewed_manifest
        else None,
        "excluded_imc_categories": ["spam", "wrong number", "empty/unknown"],
        "exact_label_conflicts_removed": conflicts,
        "quarantined_rows": removed,
        "evaluation_references": {str(p): sha256(p) for p in reference_paths},
        "group_overlap": 0,
        "grouping": "canonical entities; combined templates; MinHash128 5-word Jaccard >=0.85",
        "weak_negative_policy": (
            "NUS conversations assumed benign; training weight 0.5. "
            "Optional group-held-out development diagnostic uses assumed labels, not gold truth. "
            "No NUS examples enter the test or external evaluation."
        ),
        "conversation_development": {
            "rows": len(diagnostic),
            "sha256": sha256(root / "development-conversations.csv") if diagnostic else None,
            "label_policy": "Assumed benign; weak-label model-selection diagnostic only.",
        },
        "weak_negative_sample_limit": weak_limit,
        "gateway_sample_limit": gateway_limit if gateway else 0,
        "gateway_policy": (
            "Body only; sender, destination, identifiers and timestamps discarded. "
            "15-1000 characters and >=95% ASCII; no manual language verification. "
            "Content-hash sampling before overlap exclusions."
        )
        if gateway
        else None,
        "splits": {
            name: {
                "sha256": sha256(root / f"splits/{name}.csv"),
                "class_counts": dict(Counter(r["label"] for r in part)),
                "source_class_counts": dict(Counter(r["source"] + ":" + r["label"] for r in part)),
                "groups": len({r["group_id"] for r in part}),
            }
            for name, part in parts.items()
        },
        "limitations": [
            "Research only: NUS has no explicit redistribution licence or phishing annotations.",
            "SmishDetect collection and annotation methods are not established by its card.",
            "Campaign grouping can miss duplicates; source-label confounding remains possible.",
            "External SMS results are already observed; regression evidence only.",
        ],
    }
    write_json(root / "splits/manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/broader"))
    parser.add_argument("--base", type=Path, default=Path("data"))
    parser.add_argument("--weak-limit", type=int, default=20_000)
    parser.add_argument("--conversation-development", action="store_true")
    parser.add_argument("--gateway", action="store_true")
    parser.add_argument("--gateway-limit", type=int, default=10000)
    parser.add_argument("--reviewed", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.root,
                args.base,
                args.weak_limit,
                args.conversation_development,
                args.gateway,
                args.gateway_limit,
                args.reviewed,
            ),
            indent=2,
        )
    )
