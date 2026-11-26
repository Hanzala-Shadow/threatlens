"""Check deployment-CPU development decisions before freezing an NLI threshold."""

import copy

import numpy as np

from message.selection import select_threshold


def select(pipeline, rows, scores, diagnostic, diagnostic_scores, targets, encoder, cpu_cache):
    scores = np.asarray(scores, dtype=float).copy()
    weak = np.asarray([] if diagnostic_scores is None else diagnostic_scores, dtype=float).copy()
    combined = np.r_[scores, weak]
    checked, maximum = set(), 0.0
    while True:
        threshold, report = select_threshold(
            rows,
            combined[: len(rows)],
            targets,
            combined[len(rows) :],
            [row["source"] for row in diagnostic],
            midpoints=True,
        )
        near = [
            i
            for i, score in enumerate(combined)
            if abs(score - threshold) <= 0.0002 and i not in checked
        ]
        if not near:
            break
        if len(checked) + len(near) > 512:
            raise ValueError("Too many NLI boundary cases; score development wholly on CPU")
        if "features" not in cpu_cache:
            features = copy.deepcopy(pipeline.named_steps["tfidf"])
            features.configure(encoder, device="cpu")
            cpu_cache["features"] = features
        examples = rows + diagnostic
        matrix = cpu_cache["features"].transform([examples[i]["text"] for i in near])
        cpu = pipeline.named_steps["classifier"].predict_proba(matrix)[:, 1]
        maximum = max(maximum, float(np.max(np.abs(cpu - combined[near]))))
        if maximum > 0.0002:
            raise ValueError("NLI GPU/CPU development agreement failed")
        combined[near] = cpu
        checked.update(near)
    report.update(
        {
            "development_scoring": "GPU features with CPU rescoring near threshold",
            "cpu_boundary_cases": len(checked),
            "gpu_cpu_max_score_difference": maximum,
            "threshold_candidates": "Midpoints between distinct development/diagnostic scores",
        }
    )
    return threshold, report, combined[: len(rows)], combined[len(rows) :]
