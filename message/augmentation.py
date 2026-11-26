"""Controlled training-only receipt examples and fraudulent-action contrasts."""

import argparse
import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from message.broader import conversation_split, deduplicate, record
from message.data import read_csv, split_rows, write_csv, write_json
from message.external import exclude_reference
from message.financial_features import financial_contact
from message.model import sha256
from message.repair import cap_groups

RECEIPTS = [
    (
        "Acct: ****{account}Amt: {currency}{amount} DRDesc: ATM withdrawalAvail Bal: "
        "{currency}{balance}"
    ),
    (
        "AlertZAcct: {account}Dt: {date}POS purchaseDR Amt: {amount}Br: Main "
        "branchBal: {balance}Ref: {ref}"
    ),
    (
        "Your account ending {account} was debited {currency}{amount} for a card "
        "purchase. Balance {balance}."
    ),
    (
        "Credit alert: account {account}, amount {currency}{amount}, description "
        "salary. Available balance {balance}."
    ),
    (
        "Txn ID {ref}: recharge of {amount} for your mobile completed successfully. "
        "New balance {balance}."
    ),
    (
        "{currency}{amount} was transferred to you through the mobile wallet. Your "
        "new balance is {balance}."
    ),
    "Card purchase confirmed at the grocery store on {date}. Amount {amount}. Reference {ref}.",
    (
        "Payment receipt. Electricity bill {amount} paid from account {account}. "
        "Transaction {ref} successful."
    ),
    (
        "Mobile airtime top-up successful. Value {amount}, reference {ref}, remaining "
        "credit {balance}."
    ),
    (
        "Bank statement notice: debit {amount}, account ****{account}, posting date "
        "{date}, closing balance {balance}."
    ),
    "Ap ke account mein {amount} ki salary jama ho gai hai. Mojooda balance {balance} hai.",
    "Aap ki bijli ki payment {amount} wasool ho gai. Rasid number {ref}. Shukriya.",
    "Your sign-in code is {code}. It expires in ten minutes. Never disclose this code to anyone.",
    (
        "Use {code} to confirm the payment you initiated in the banking application. "
        "Do not share this code."
    ),
    "Bank security reminder: staff never ask for a PIN or OTP. Keep those details private.",
    "Apka mobile recharge {amount} kamyab ho gaya. Baqi balance {balance} hai.",
    "An easier way to recharge your phone from your own bank account: dial *{short}*amount#.",
    "Manage airtime through the bank's self-service menu. Choose recharge and enter your amount.",
    "Your data bundle subscription of {amount} per month renewed. Cancel in your account settings.",
    (
        "Weekly music subscription costs {amount}. To stop renewal, reply STOP. No "
        "payment details are requested."
    ),
]
ACTIONS = [
    "To stop this unexpected debit, send your PIN and one-time password to our officer at {phone}.",
    (
        "Your account will be frozen today unless you submit your card number and "
        "security code at {url}."
    ),
    (
        "A reversal is waiting. Pay a verification deposit to the agent at {phone} "
        "before it can be released."
    ),
    "This is urgent. Tell the support caller the code you just received to protect your savings.",
    "Receive a government reward by sending your identity number and bank password to {phone}.",
    "Apka account band ho jayega. Apna PIN aur OTP foran is number par bhejein: {phone}.",
    "Inaam hasil karne ke liye pehle processing fees agent ko dein aur password batayein: {phone}.",
    "Aap ki raqam release karne ke liye bank login ki tafseel is link par jama karein: {url}.",
]


def generate():
    rng, rows = random.Random(42), []
    for index, receipt in enumerate(RECEIPTS):
        for variant in range(30):
            fields = {
                "account": str(rng.randrange(1000, 9999)),
                "amount": str(rng.randrange(10, 90000)),
                "balance": str(rng.randrange(100, 900000)),
                "currency": rng.choice(["NGN", "USD", "PKR"]),
                "date": f"{rng.randrange(1, 28):02d}/10/2026",
                "ref": str(rng.randrange(100000, 999999)),
                "code": str(rng.randrange(100000, 999999)),
                "short": str(rng.randrange(100, 999)),
                "phone": "07700900123",
                "url": "https://account-support.invalid/verify",
            }
            text = receipt.format(**fields)
            rows.append(
                dict(record(text, 0, "notification_synthetic"), group_id=f"receipt-{index}")
            )
            action = ACTIONS[(index + variant) % len(ACTIONS)].format(**fields)
            rows.append(
                dict(
                    record(text + " " + action, 1, "notification_synthetic"),
                    group_id=f"receipt-{index}-action-{(index + variant) % len(ACTIONS)}",
                )
            )
    return deduplicate(rows)


def prepare(root, base):
    root, base = Path(root), Path(base)
    if root.exists():
        raise ValueError("Use a new directory for controlled augmentation")
    prior = json.loads((base / "splits/manifest.json").read_text())
    for name, info in prior["splits"].items():
        if sha256(base / f"splits/{name}.csv") != info["sha256"]:
            raise ValueError("Prior split changed")
    protected = dict(prior["evaluation_references"])
    protected[str(base / "splits/test.csv")] = sha256(base / "splits/test.csv")
    for path, expected in protected.items():
        if sha256(path) != expected:
            raise ValueError("Reserved cohort changed")
    synthetic, conflicts = generate()
    candidates = (
        read_csv(base / "splits/train.csv")
        + read_csv(base / "splits/validation.csv")
        + read_csv(base / "development-conversations.csv")
        + synthetic
    )
    candidates, exact_conflicts = deduplicate(candidates)
    references = [r for name in protected for r in read_csv(name)]
    clean, accounting = exclude_reference(references, candidates, normalizer=financial_contact)
    clean = cap_groups(clean, prefixes=("fintech_", "roman_training", "notification_synthetic"))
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
    rows = sorted(explicit + weak + diagnostic, key=lambda r: r["message_id"])
    root.mkdir(parents=True)
    write_csv(root / "processed/messages.csv", rows)
    write_csv(root / "synthetic-training.csv", synthetic)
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
        protected[str(path)] = sha256(path)
    manifest = {
        **prior,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(root / "processed/messages.csv"),
        "base_manifest_sha256": sha256(base / "splits/manifest.json"),
        "evaluation_references": protected,
        "training_quarantine": accounting,
        "financial_feature_candidates": True,
        "training_weight_policy": {
            **prior["training_weight_policy"],
            "notification_synthetic": 5.0,
        },
        "augmentation": {
            "rows_before_quarantine": len(synthetic),
            "exact_conflicts": conflicts,
            "combined_exact_conflicts": exact_conflicts,
            "seed": 42,
            "label_policy": (
                "Controlled receipt/confirmation negatives and fraudulent-action positives; "
                "training only."
            ),
            "limitation": "Authored synthetic examples, not independently reviewed real messages.",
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
    }
    write_json(root / "splits/manifest.json", manifest)
    evaluation = json.loads((root / "evaluation/manifest.json").read_text())
    evaluation.update(
        {
            "training_manifest_sha256": sha256(root / "splits/manifest.json"),
            "benchmark_role": "observed external financial regression; excluded from fitting",
            "frozen_for_model_version": "message-0.9.0",
        }
    )
    write_json(root / "evaluation/manifest.json", evaluation)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/repair-0.9.0"))
    parser.add_argument("--base", type=Path, default=Path("data/repair-0.8.0"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.base), indent=2, allow_nan=False))
