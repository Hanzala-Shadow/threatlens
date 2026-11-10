"""Choose a frozen threshold using development labels and channel-specific gates."""

import numpy as np

from message.evaluate import metrics


def channel(row):
    return "email" if row["source"] in {"enron_legitimate", "nazario_phishing"} else "sms"


def by_channel(rows, scores, threshold):
    return {
        name: metrics(
            [int(r["label"]) for r in rows if channel(r) == name],
            [float(s) for r, s in zip(rows, scores, strict=True) if channel(r) == name],
            threshold,
        )
        for name in sorted({channel(r) for r in rows})
    }


def threshold_counts(labels, scores, thresholds):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    order = np.argsort(scores)
    positives = np.r_[0, np.cumsum(labels[order])]
    cut = np.searchsorted(scores[order], thresholds, side="left")
    tp = positives[-1] - positives[cut]
    fp = len(labels) - cut - tp
    fn = positives[-1] - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
    recall = tp / max(1, int(positives[-1]))
    fpr = fp / max(1, len(labels) - int(positives[-1]))
    f1 = np.divide(
        2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=2 * tp + fp + fn > 0
    )
    return precision, recall, fpr, f1, bool(positives[-1] and len(labels) - positives[-1])


def select_threshold(
    rows,
    scores,
    targets,
    conversation_scores=None,
    conversation_sources=None,
    midpoints=False,
    threshold_filter=None,
):
    scores = np.asarray(scores, dtype=float)
    conversation_scores = np.asarray(
        [] if conversation_scores is None else conversation_scores, dtype=float
    )
    all_scores = np.r_[scores, conversation_scores]
    thresholds = np.unique(np.r_[all_scores[(all_scores > 0) & (all_scores < 1)], 0.5])
    if midpoints:
        unique = np.unique(np.r_[0, all_scores, 1])
        thresholds = (unique[:-1] + unique[1:]) / 2
    valid = np.ones(len(thresholds), dtype=bool)
    valid &= {channel(r) for r in rows} == {"email", "sms"}
    worst_f1 = np.ones(len(thresholds))
    labels = [int(r["label"]) for r in rows]
    overall = threshold_counts(labels, scores, thresholds)
    for name in ["all", *sorted({channel(r) for r in rows})]:
        mask = np.array([name == "all" or channel(r) == name for r in rows])
        precision, recall, fpr, f1, both_classes = threshold_counts(
            np.asarray(labels)[mask], scores[mask], thresholds
        )
        valid &= both_classes & (precision >= targets["precision_minimum"])
        valid &= (recall >= targets["recall_minimum"]) & (
            fpr <= targets["false_positive_rate_maximum"]
        )
        worst_f1 = np.minimum(worst_f1, f1)
    populations = {
        name: np.array([row["source"].startswith(prefix) for row in rows])
        for name, prefix in [
            ("reviewed_regional_sms", "pakistan_"),
            ("financial_sms", "fintech_"),
            ("roman_sms", "roman_training"),
            ("notification_examples", "notification_synthetic"),
        ]
    }
    for mask in populations.values():
        if not mask.any():
            continue
        precision, recall, fpr, f1, both = threshold_counts(
            np.asarray(labels)[mask], scores[mask], thresholds
        )
        valid &= both & (precision >= targets["precision_minimum"])
        valid &= (recall >= targets["recall_minimum"]) & (
            fpr <= targets["false_positive_rate_maximum"]
        )
        worst_f1 = np.minimum(worst_f1, f1)
    # Weak negatives supplement the diagnostic; they cannot dilute explicit SMS failures.
    if len(conversation_scores):
        weak = threshold_counts([0] * len(conversation_scores), conversation_scores, thresholds)
        valid &= weak[2] <= targets["false_positive_rate_maximum"]
        sms_mask = np.array([channel(r) == "sms" for r in rows])
        mixed = threshold_counts(
            np.r_[np.asarray(labels)[sms_mask], np.zeros(len(conversation_scores), dtype=int)],
            np.r_[scores[sms_mask], conversation_scores],
            thresholds,
        )
        valid &= mixed[0] >= targets["precision_minimum"]
        worst_f1 = np.minimum(worst_f1, mixed[3])
    negative_populations = {}
    if conversation_sources is not None:
        if len(conversation_sources) != len(conversation_scores):
            raise ValueError("Weak diagnostic sources and scores do not align")
        for source in sorted(set(conversation_sources)):
            values = conversation_scores[np.asarray(conversation_sources) == source]
            negative_populations[source] = values
            per_source = threshold_counts([0] * len(values), values, thresholds)
            valid &= per_source[2] <= targets["false_positive_rate_maximum"]
    if threshold_filter is not None:
        valid &= threshold_filter(rows, scores, thresholds)
    # Gate first; then protect the weakest channel before aggregate F1 and precision.
    index = np.lexsort((thresholds, overall[0], overall[3], worst_f1, valid))[-1]
    threshold = float(thresholds[index])
    report = {
        "targets_met": bool(valid[index]),
        "worst_channel_f1": float(worst_f1[index]),
        "channels": by_channel(rows, scores, threshold),
    }
    for name, mask in populations.items():
        if mask.any():
            report[name] = metrics(np.asarray(labels)[mask], scores[mask], threshold)
    if len(conversation_scores):
        report["conversation_diagnostic"] = metrics(
            [0] * len(conversation_scores), conversation_scores, threshold
        )
        report["sms_with_weak_conversations"] = metrics(
            np.r_[np.asarray(labels)[sms_mask], np.zeros(len(conversation_scores), dtype=int)],
            np.r_[scores[sms_mask], conversation_scores],
            threshold,
        )
    if negative_populations:
        report["weak_source_diagnostics"] = {
            source: metrics([0] * len(values), values, threshold)
            for source, values in negative_populations.items()
        }
    return threshold, report
