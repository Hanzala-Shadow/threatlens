"""Balanced training-only notification contrasts grouped by their complete receipt family."""

import argparse
import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from message.augmentation import ACTIONS
from message.broader import conversation_split, deduplicate, record
from message.data import read_csv, split_rows, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import sha256
from message.repair import cap_groups

RECEIPTS = [
    (
        "Posting completed: {currency} {amount} deducted for supermarket card purchase; "
        "funds left {balance}."
    ),
    "Statement entry: a credit of {currency} {amount} reached account ending {account} today.",
    "ATM cash dispensed {amount}. Your account statement now shows {balance} available.",
    "Transfer delivered to the selected beneficiary. Value {amount}; transaction status settled.",
    "Incoming wallet transfer received: {amount}. Spendable wallet funds are now {balance}.",
    "An interbank payment of {amount} has settled. This message is your receipt only.",
    "Payroll notification: monthly wages {amount} posted to your account ending {account}.",
    "A merchant refund of {amount} has cleared. Your available credit is {balance}.",
    "Card reversal recorded. The earlier charge {amount} was returned to account {account}.",
    "Cash deposit processed at the branch. Credit {amount}; closing ledger {balance}.",
    "Your standing order for rent {amount} was executed on {date}. No further action is required.",
    "Water service receipt: payment {amount} received; there are no outstanding charges.",
    "Electricity payment acknowledgement for {amount}. Your bill is marked paid in full.",
    "School fee receipt issued for {amount}. You can view it in your existing school account.",
    "Your insurance renewal payment {amount} was received. Coverage continues under your policy.",
    "Monthly card statement is ready. Current amount due {amount}; view it in the installed app.",
    "Account enquiry result: cleared balance {balance}, most recent credit {amount}.",
    "Balance information for a/c {account}: total {balance}, last withdrawal {amount}.",
    (
        "Debit posted successfully. A/C {account}; value {currency}{amount}; "
        "funds remaining {balance}."
    ),
    (
        "Credit posted successfully. A/C {account}; value {currency}{amount}; "
        "funds available {balance}."
    ),
    "Online shopping payment {amount} approved. This is a transaction record, not a request.",
    "Your card was used for transport fare {amount}. The transaction has already completed.",
    "Restaurant payment settled for {amount}. Keep this confirmation for your records.",
    "Mobile top-up value {amount} credited. You now have {balance} airtime available.",
    "Recharge receipt: the purchased airtime {amount} has been delivered to your own line.",
    "Data bundle activated following your purchase of {amount}. Usage is available in the app.",
    "You transferred {amount} airtime to the number you selected. Transfer status: completed.",
    "Airtime {amount} was shared with your line. No redemption fee or reply is needed.",
    "Self-service banking: balance enquiries are available from the registered menu *{short}#.",
    "To recharge your own phone, choose airtime in your bank's *{short}# menu and enter a value.",
    "The registered USSD menu *{short}# offers your account balance and airtime options.",
    "A one-time sign-in code was generated for your request: {code}. Keep it confidential.",
    "Payment authorization code {code}. Enter it only inside the app where you began the payment.",
    "Security notice for account {account}: bank staff must never be given your secret PIN.",
    (
        "Fraud prevention reminder: do not tell a caller your OTP, "
        "even if they claim to work at the bank."
    ),
    "If you did not request code {code}, ignore it. Never forward it or read it out to a caller.",
    "Your optional music plan costs {amount} each week. Reply STOP to cancel future renewals.",
    "Your chosen video plan renewed at {amount} per month. Manage renewal in account settings.",
    "Optional data offer: {amount} for a monthly bundle. Subscribe only if you want the service.",
    "Your paid news subscription is active. Price {amount} monthly; cancellation is available.",
    "Aap ki salary {amount} account mein aa gai. Yeh sirf payment ki rasid hai.",
    "Bijli ka bill {amount} ada ho chuka hai. Ab koi baqaya raqam nahin hai.",
    "Apni banking app mein code {code} darj karein. Kisi phone karne wale ko yeh code na dein.",
    "PIN aur OTP hamesha raaz rakhein. Bank ka amla kabhi aap se yeh maloomat nahin mangta.",
]


def generate():
    rng, rows, families, pairs = random.Random(43), [], {}, {}
    for index, template in enumerate(RECEIPTS):
        for variant in range(24):
            fields = {
                "account": str(rng.randrange(1000, 9999)),
                "amount": str(rng.randrange(10, 90000)),
                "balance": str(rng.randrange(100, 900000)),
                "currency": rng.choice(["NGN", "USD", "PKR", "INR"]),
                "date": f"{rng.randrange(1, 28):02d}/11/2026",
                "ref": str(rng.randrange(100000, 999999)),
                "code": str(rng.randrange(100000, 999999)),
                "short": str(rng.randrange(100, 999)),
                "phone": "07700900123",
                "url": "https://account-support.invalid/verify",
            }
            receipt = template.format(**fields) + " Notice reference " + fields["ref"] + "."
            if variant % 3 == 0:
                receipt += " View this receipt at https://notices.example.invalid/receipt."
            elif variant % 3 == 1:
                receipt += " For billing questions, contact the service desk at 07700900123."
            action = ACTIONS[(index + variant) % len(ACTIONS)].format(**fields)
            family = f"receipt-v2-{index}"
            for label, text in [(0, receipt), (1, receipt + " " + action)]:
                row = record(text, label, "notification_synthetic_v2")
                # Quarantine compares label-specific templates first. The complete family is
                # linked after quarantine, so intentional action contrasts are not conflicts.
                row["group_id"] = family + "-label-" + str(label)
                rows.append(row)
                families[row["message_id"]] = family
                pairs[row["message_id"]] = family + "-pair-" + str(variant)
    rows, conflicts = deduplicate(rows)
    if conflicts:
        raise ValueError("Controlled example labels conflict")
    return rows, families, pairs


def balance_controls(rows, families, pairs, maximum=10):
    buckets, retained = {}, []
    for row in rows:
        family = families.get(row["message_id"])
        if family:
            buckets.setdefault(family, {}).setdefault(pairs[row["message_id"]], {})[
                row["label"]
            ] = row
        else:
            retained.append(row)
    for values in buckets.values():
        complete = sorted(key for key, pair in values.items() if set(pair) == {"0", "1"})
        for key in complete[:maximum]:
            retained.extend([values[key]["0"], values[key]["1"]])
    return sorted(retained, key=lambda r: r["message_id"])


def link_families(rows, families):
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        group = find(row["group_id"])
        family = families.get(row["message_id"])
        if family:
            other = find("controlled-" + family)
            parent[max(group, other)] = min(group, other)
    return [dict(row, group_id=find(row["group_id"])) for row in rows]


def prepare(root, base):
    root, base = Path(root), Path(base)
    if root.exists():
        raise ValueError("Use a fresh directory for the corrected paired data")
    prior = json.loads((base / "splits/manifest.json").read_text())
    for name, info in prior["splits"].items():
        if sha256(base / f"splits/{name}.csv") != info["sha256"]:
            raise ValueError("Original input split changed")
    references = dict(prior["evaluation_references"])
    for path in [base / "splits/test.csv", Path("data/indian-external-0.9.0/messages.csv")]:
        references[str(path)] = sha256(path)
    for path, expected in references.items():
        if sha256(path) != expected:
            raise ValueError("Protected evaluation reference changed")
    synthetic, families, pairs = generate()
    original = [
        row
        for name in ["splits/train.csv", "splits/validation.csv", "development-conversations.csv"]
        for row in read_csv(base / name)
        if not row["source"].startswith("notification_synthetic")
    ]
    candidates, conflicts = deduplicate(original + synthetic)
    clean, accounting = exclude_reference(
        [row for path in references for row in read_csv(path)],
        candidates,
        normalizer=financial_contact,
    )
    retained_ids = {r["message_id"] for r in clean}
    excluded_families = {
        families[r["message_id"]] for r in synthetic if r["message_id"] not in retained_ids
    }
    clean = [r for r in clean if families.get(r["message_id"]) not in excluded_families]
    clean = cap_groups(clean, prefixes=("fintech_", "roman_training"))
    clean = link_families(balance_controls(clean, families, pairs), families)
    explicit = [r for r in clean if r["source"] != "nus_weak_negative"]
    explicit_groups = {r["group_id"] for r in explicit}
    weak = [
        r
        for r in clean
        if r["source"] == "nus_weak_negative" and r["group_id"] not in explicit_groups
    ]
    weak, diagnostic = conversation_split(weak)
    parts = split_rows(explicit)
    parts["train"] += weak
    family_roles = {}
    for name, rows in parts.items():
        for row in rows:
            if row["message_id"] in families:
                family_roles.setdefault(families[row["message_id"]], set()).add(name)
    if any(len(roles) != 1 for roles in family_roles.values()):
        raise ValueError("Controlled receipt family crosses splits")
    if len(family_roles) < 14:
        raise ValueError("Obtain more unoverlapped controlled receipt families")
    for part in parts.values():
        if {r["label"] for r in part if r["message_id"] in families} != {"0", "1"}:
            raise ValueError("Both controlled labels must appear in every split")
    rows = sorted(explicit + weak + diagnostic, key=lambda r: r["message_id"])
    root.mkdir(parents=True)
    write_csv(root / "processed/messages.csv", rows)
    write_csv(root / "synthetic-training.csv", synthetic)
    write_json(root / "synthetic-families.json", families)
    write_json(root / "synthetic-pairs.json", pairs)
    for name, part in parts.items():
        write_csv(root / f"splits/{name}.csv", part)
    write_csv(root / "development-conversations.csv", diagnostic)
    shutil.copytree(base / "evaluation", root / "evaluation")
    shutil.copytree(base / "exais", root / "exais")
    for path in [
        root / "evaluation/messages.csv",
        root / "evaluation/ordinary-spam.csv",
        root / "exais/messages.csv",
    ]:
        references[str(path)] = sha256(path)
    manifest = {
        **prior,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "base_manifest_sha256": sha256(base / "splits/manifest.json"),
        "evaluation_references": references,
        "training_quarantine": accounting,
        "training_weight_policy": {
            **prior["training_weight_policy"],
            "notification_synthetic_v2": 5.0,
        },
        "grouping": "Financial/contact templates plus complete controlled receipt families",
        "augmentation": {
            "seed": 43,
            "records_sha256": sha256(root / "synthetic-training.csv"),
            "families_sha256": sha256(root / "synthetic-families.json"),
            "pairs_sha256": sha256(root / "synthetic-pairs.json"),
            "rows_before_quarantine": len(synthetic),
            "combined_exact_conflicts": conflicts,
            "families_removed_after_any_overlap": sorted(excluded_families),
            "retained_families": len(family_roles),
            "family_split_overlap": 0,
            "maximum_per_family_per_label": 10,
            "pair_policy": "Keep each receipt and its fraudulent-action version together.",
            "destinations": "Neutral URLs/help numbers occur identically in matched label pairs.",
            "label_policy": "Authored receipts and fraudulent-request contrasts; training only",
            "correction": "Both labels of each receipt family share one split, with balanced caps.",
        },
        "conversation_development": {
            "rows": len(diagnostic),
            "sha256": sha256(root / "development-conversations.csv"),
        },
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
            "All original external labels and cohorts stay unchanged and outside fitting.",
            "Previously observed datasets are regression evidence, not fresh blind acceptance.",
            "Authored training controls are not real-user messages or independent acceptance data.",
            "Approximate grouping and unaudited publisher labels require independent review.",
        ],
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "frozen_for_model_version": "message-0.11.0",
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/paired-0.11.0"))
    parser.add_argument("--base", type=Path, default=Path("data/repair-0.9.0"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.base), indent=2, allow_nan=False))
