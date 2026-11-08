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


def select_threshold(rows, scores, targets):
    scores = np.asarray(scores, dtype=float)
    thresholds = np.unique(np.r_[scores[(scores > 0) & (scores < 1)], 0.5])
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
        if name == "sms":
            # Guard precision under a low-prevalence workload rather than a positive-heavy corpus.
            standardized = np.divide(
                recall * 0.1,
                recall * 0.1 + fpr * 0.9,
                out=np.zeros_like(recall),
                where=recall * 0.1 + fpr * 0.9 > 0,
            )
            valid &= standardized >= targets["precision_minimum"]
    # Gate first; then protect the weakest channel before aggregate F1 and precision.
    index = np.lexsort((thresholds, overall[0], overall[3], worst_f1, valid))[-1]
    threshold = float(thresholds[index])
    return threshold, {
        "targets_met": bool(valid[index]),
        "worst_channel_f1": float(worst_f1[index]),
        "channels": by_channel(rows, scores, threshold),
    }
