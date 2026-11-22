"""Apply fixed uncertainty gates to gold development channels only."""

import json
from pathlib import Path

import numpy as np

from message import selection
from message.source_balance import FAMILY_PREFIXES, POWERS

POLICY_PATH = Path(__file__).with_name("channel_stability_policy.json")
Z = 1.959963984540054


def load_policy(version):
    policy = json.loads(POLICY_PATH.read_text())
    expected = {
        "model_version": "message-0.22.0",
        "histogram_weight": [0.1],
        "linear_C": [1.0, 4.0],
        "class_weight": [None, "balanced"],
        "source_balance_power": POWERS,
        "family_prefixes": FAMILY_PREFIXES,
        "candidate_count": 12,
        "nli_columns": 40,
        "tree_parameters": {"max_depth": 3, "l2_regularization": 10.0},
        "wilson_z": Z,
        "confidence_populations": ["all", "email", "sms"],
    }
    if version != expected["model_version"] or any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError("Channel stability experiment does not match its committed protocol")
    return policy


def wilson(successes, trials):
    successes, trials = np.broadcast_arrays(np.asarray(successes, float), np.asarray(trials, float))
    safe = np.maximum(trials, 1)
    rate = successes / safe
    denominator = 1 + Z * Z / safe
    middle = (rate + Z * Z / (2 * safe)) / denominator
    width = Z * np.sqrt(rate * (1 - rate) / safe + Z * Z / (4 * safe * safe)) / denominator
    return (
        np.where(trials > 0, np.maximum(0, middle - width), 0),
        np.where(trials > 0, np.minimum(1, middle + width), 1),
    )


def channel_bounds(rows, scores, thresholds, targets):
    scores, thresholds = np.asarray(scores, float), np.asarray(thresholds, float)
    allowed = np.ones(len(thresholds), bool)
    diagnostics = {}
    for name in ["all", "email", "sms"]:
        mask = np.asarray([name == "all" or selection.channel(r) == name for r in rows])
        labels = np.asarray([int(r["label"]) for r in rows])[mask]
        values = scores[mask]
        order = np.argsort(values)
        positives = np.r_[0, np.cumsum(labels[order])]
        cut = np.searchsorted(values[order], thresholds, side="left")
        tp = positives[-1] - positives[cut]
        fp = len(labels) - cut - tp
        total_positive, total_negative = int(labels.sum()), int(len(labels) - labels.sum())
        p_lower, _ = wilson(tp, tp + fp)
        r_lower, _ = wilson(tp, total_positive)
        _, f_upper = wilson(fp, total_negative)
        allowed &= (total_positive > 0) & (total_negative > 0)
        allowed &= (tp + fp > 0) & (p_lower >= targets["precision_minimum"])
        allowed &= (r_lower >= targets["recall_minimum"]) & (
            f_upper <= targets["false_positive_rate_maximum"]
        )
        diagnostics[name] = {
            "precision_lower": p_lower,
            "recall_lower": r_lower,
            "false_positive_rate_upper": f_upper,
            "predicted_positives": tp + fp,
            "true_positives": tp,
            "false_positives": fp,
            "positive_labels": np.full(len(thresholds), total_positive),
            "negative_labels": np.full(len(thresholds), total_negative),
        }
    return allowed, diagnostics


def select(
    rows, scores, targets, conversation_scores=None, conversation_sources=None, midpoints=False
):
    threshold, report = selection.select_threshold(
        rows,
        scores,
        targets,
        conversation_scores,
        conversation_sources,
        midpoints,
        threshold_filter=lambda r, s, t: channel_bounds(r, s, t, targets)[0],
    )
    allowed, diagnostics = channel_bounds(rows, scores, [threshold], targets)
    report["channel_stability"] = {
        "z": Z,
        "targets_met": bool(allowed[0]),
        "populations": {
            name: {key: values[0].item() for key, values in result.items()}
            for name, result in diagnostics.items()
        },
        "role": "Gold development filter only; not independent acceptance",
    }
    return threshold, report
