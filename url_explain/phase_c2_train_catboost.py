"""Fit the Phase C.2 CatBoost candidate using only verified Phase C.1 rows."""
import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, __version__
from sklearn.metrics import log_loss

from .boosted import url_shape
from .phase_a_dataset_audit import metadata, read_json
from .urls import normalize_url


def main():
    base = Path("url_explain")
    review = read_json(base / "reports/phase-c1-verification-v1.json")
    if review["readiness"] != "PASS":
        raise ValueError("Phase C.1 readiness prerequisite failed")
    manifest = Path(review["row_manifest"]["path"])
    if metadata(manifest) != review["row_manifest"]:
        raise ValueError("Row manifest changed")
    requested = defaultdict(dict)
    roles = {"fit", "development", "calibration"}
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["role"] in roles:
                requested[row["source"]][int(row["source_data_row_1based"])] = row
    assignments = defaultdict(list)
    for source, pointers in requested.items():
        split = {"phiusiil_train": "train", "phiusiil_validation": "validation"}[source]
        path = base / f"partitions/{split}.csv"
        if metadata(path) != review["verified_inputs"][path.as_posix()]:
            raise ValueError("Split source checksum changed")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for number, row in enumerate(csv.DictReader(stream), 1):
                if number not in pointers:
                    continue
                pointer = pointers.pop(number)
                url = normalize_url(row["url"])
                if (sha256(url.encode()).hexdigest() != pointer["normalized_url_sha256"]
                        or row["label"] != pointer["label"]):
                    raise ValueError("Row pointer does not match the verified record")
                assignments[pointer["role"]].append((url, int(row["label"])))
        if pointers:
            raise ValueError("Unresolved manifest row pointers")
    if any(len(assignments[role]) != review["retained"][role]["rows"] for role in roles):
        raise ValueError("Verified role size changed")

    fit_urls, fit_labels = zip(*assignments["fit"])
    dev_urls, dev_labels = zip(*assignments["development"])
    fit_features, dev_features = url_shape(fit_urls), url_shape(dev_urls)
    config = dict(random_seed=42, depth=6, learning_rate=0.05, iterations=1000,
                  loss_function="Logloss", eval_metric="Logloss", thread_count=4,
                  allow_writing_files=False)
    model = CatBoostClassifier(**config)
    model.fit(fit_features, np.asarray(fit_labels), eval_set=(dev_features, np.asarray(dev_labels)),
              early_stopping_rounds=50, use_best_model=True, verbose=100)
    out = Path("artifacts/phase-c2")
    out.mkdir(exist_ok=True)
    saved = out / "catboost-structural-v1.cbm"
    model.save_model(str(saved))
    restored = CatBoostClassifier().load_model(str(saved))
    probabilities = model.predict_proba(dev_features)
    if (probabilities != restored.predict_proba(dev_features)).any():
        raise ValueError("Serialized candidate predictions changed")
    benign = sorted(model.predict_proba(url_shape(
        [url for url, label in assignments["calibration"] if label == 0]
    ))[:, 1], reverse=True)
    cutoffs = {}
    for name, budget in review["budgets"].items():
        allowance = budget["allowance"]
        threshold = float(np.nextafter(benign[allowance], np.inf))
        warnings = sum(float(score) >= threshold for score in benign)
        if warnings > allowance:
            raise ValueError("Calibration budget exceeded")
        cutoffs[name] = {"cutoff": threshold, "calibration_benign": len(benign),
                         "allowance": allowance, "warnings": warnings,
                         "boundary_ties": sum(float(score) == float(benign[allowance]) for score in benign)}
    report = {
        "status": "TRAINED", "artifact": metadata(saved), "row_manifest": metadata(manifest),
        "trainer": metadata(Path(__file__)), "feature_code": metadata(base / "boosted.py"),
        "catboost_version": __version__, "parameters": config, "early_stopping_rounds": 50,
        "best_iteration_zero_based": model.get_best_iteration(), "trees": model.tree_count_,
        "fit_rows": len(fit_labels), "development_rows": len(dev_labels),
        "development_log_loss": float(log_loss(dev_labels, probabilities)),
        "serialization_parity": True, "candidate_calibration_cutoffs": cutoffs,
        "frozen_hybrid_calibration": "Pending common-comparison scoring",
        "selection_cohorts_scored": False,
    }
    (base / "reports/phase-c2-catboost-v1.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
