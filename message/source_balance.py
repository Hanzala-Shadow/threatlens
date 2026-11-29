"""Compute training-only source-family weights under a fixed experiment protocol."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

POLICY_PATH = Path(__file__).with_name("source_balance_policy.json")
FAMILY_PREFIXES = {
    "finee_weak_negative": "finee_weak_negative",
    "fintech_": "fintech",
    "pakistan_": "pakistan",
    "notification_synthetic": "notification",
}
POWERS = [0.0, 0.5, 1.0]


def load_policy(version):
    policy = json.loads(POLICY_PATH.read_text())
    expected = {
        "model_version": version,
        "histogram_weight": [0.1],
        "linear_C": [1.0, 4.0],
        "class_weight": [None, "balanced"],
        "source_balance_power": POWERS,
        "family_prefixes": FAMILY_PREFIXES,
        "candidate_count": 12,
        "nli_columns": 40,
        "tree_parameters": {"max_depth": 3, "l2_regularization": 10.0},
    }
    if version != "message-0.21.0" or any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError("Source balance experiment does not match its committed protocol")
    return policy


def training_weights(rows, original, power):
    if power not in POWERS or not rows or len(rows) != len(original):
        raise ValueError("Invalid source balance training weights")
    if any(not math.isfinite(w) or w <= 0 for w in original):
        raise ValueError("Source confidence weights must be finite and positive")
    families = []
    for row in rows:
        source = row["source"]
        if not isinstance(source, str) or not source:
            raise ValueError("Training source must be named")
        families.append(
            next((v for k, v in FAMILY_PREFIXES.items() if source.startswith(k)), source)
        )
    counts = Counter(families)
    mass = defaultdict(float)
    for family, weight in zip(families, original, strict=True):
        mass[family] += weight
    total = math.fsum(original)
    mean = total / len(mass)
    adjusted = list(original)
    if power:
        adjusted = [w * (mean / mass[g]) ** power for g, w in zip(families, original, strict=True)]
        scale = total / math.fsum(adjusted)
        adjusted = [w * scale for w in adjusted]
    if any(not math.isfinite(w) or w <= 0 for w in adjusted):
        raise ValueError("Invalid adjusted source weights")
    final = defaultdict(float)
    for family, weight in zip(families, adjusted, strict=True):
        final[family] += weight
    return adjusted, {
        "power": power,
        "original_total_weight": total,
        "adjusted_total_weight": math.fsum(adjusted),
        "families": {
            name: {"rows": counts[name], "original_mass": mass[name], "adjusted_mass": final[name]}
            for name in sorted(mass)
        },
        "inputs": "Training source names and original confidence weights only",
    }
