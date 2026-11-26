"""Balance training family row counts while retaining original confidence weights."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from numbers import Real
from pathlib import Path

from message.channel_stability import Z
from message.source_balance import FAMILY_PREFIXES, POWERS

POLICY_PATH = Path(__file__).with_name("row_count_balance_policy.json")
EXPERIMENT = "source_family_row_count_balance"
INPUTS = "Training source names and row counts; original confidence weights retained"


def load_policy(version):
    policy = json.loads(POLICY_PATH.read_text())
    expected = {
        "model_version": "message-0.23.0",
        "histogram_weight": [0.1],
        "linear_C": [1.0, 4.0],
        "class_weight": [None, "balanced"],
        "source_row_count_power": POWERS,
        "family_prefixes": FAMILY_PREFIXES,
        "candidate_count": 12,
        "nli_columns": 40,
        "tree_parameters": {"max_depth": 3, "l2_regularization": 10.0},
        "wilson_z": Z,
        "confidence_populations": ["all", "email", "sms"],
    }
    if version != expected["model_version"] or any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError("Row-count balance experiment does not match its committed protocol")
    return policy


def evidence_sha256(evidence):
    return hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def training_weights(rows, original, power):
    if power not in POWERS or not rows or len(rows) != len(original):
        raise ValueError("Invalid row-count balance training weights")
    if any(not isinstance(w, Real) or not math.isfinite(w) or w <= 0 for w in original):
        raise ValueError("Source confidence weights must be finite and positive")
    families = []
    for row in rows:
        source = row.get("source")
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
    mean = len(rows) / len(counts)
    factors = {name: (mean / count) ** power for name, count in counts.items()}
    adjusted, scale = list(original), 1.0
    if power:
        adjusted = [w * factors[g] for g, w in zip(families, original, strict=True)]
        scale = total / math.fsum(adjusted)
        adjusted = [w * scale for w in adjusted]
    if any(not math.isfinite(w) or w <= 0 for w in adjusted):
        raise ValueError("Invalid adjusted row-count weights")
    final = defaultdict(float)
    for family, weight in zip(families, adjusted, strict=True):
        final[family] += weight
    evidence = {
        "power": power,
        "training_rows": len(rows),
        "family_count": len(counts),
        "mean_family_rows": mean,
        "normalization_scale": scale,
        "original_total_weight": total,
        "adjusted_total_weight": math.fsum(adjusted),
        "families": {
            name: {"rows": counts[name], "original_mass": mass[name], "adjusted_mass": final[name]}
            for name in sorted(mass)
        },
        "inputs": INPUTS,
    }
    validate_evidence(evidence)
    return adjusted, evidence


def validate_evidence(evidence):
    """Check the training aggregate formula before trusting a serialized pipeline."""
    try:
        power, families = evidence["power"], evidence["families"]
        if power not in POWERS or not families or evidence["inputs"] != INPUTS:
            raise ValueError
        if any(
            not isinstance(name, str)
            or not name
            or type(v["rows"]) is not int
            or v["rows"] <= 0
            or any(
                not isinstance(v[k], Real) or not math.isfinite(v[k]) or v[k] <= 0
                for k in ["original_mass", "adjusted_mass"]
            )
            for name, v in families.items()
        ):
            raise ValueError
        rows = sum(v["rows"] for v in families.values())
        total = math.fsum(v["original_mass"] for v in families.values())
        mean = rows / len(families)
        raw = {
            name: v["original_mass"] * (mean / v["rows"]) ** power for name, v in families.items()
        }
        scale = total / math.fsum(raw.values()) if power else 1.0
        expected = {
            "training_rows": rows,
            "family_count": len(families),
            "mean_family_rows": mean,
            "normalization_scale": scale,
            "original_total_weight": total,
            "adjusted_total_weight": total,
        }
        if any(
            not isinstance(evidence[k], Real)
            or not math.isfinite(evidence[k])
            or not math.isclose(evidence[k], v, rel_tol=1e-10, abs_tol=1e-8)
            for k, v in expected.items()
        ) or any(
            not math.isclose(
                families[name]["adjusted_mass"], value * scale, rel_tol=1e-10, abs_tol=1e-8
            )
            for name, value in raw.items()
        ):
            raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid fitted row-count balance evidence") from error
