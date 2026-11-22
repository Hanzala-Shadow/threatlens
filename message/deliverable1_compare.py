"""Compare a private rerun with the frozen, aggregate 0.12.0 record."""

import argparse
import json
import math
from pathlib import Path


def compare(actual_report, actual_model, expected_report, expected_model):
    actual = json.loads(Path(actual_report).read_text())
    model = json.loads(Path(actual_model).read_text())
    expected = json.loads(Path(expected_report).read_text())
    frozen = json.loads(Path(expected_model).read_text())
    for field in ("selected_feature_set", "selected_C"):
        if actual.get(field) != expected.get(field):
            raise ValueError(f"Selected configuration changed: {field}")
    if actual.get("selected_class_weight") != expected.get("selected_class_weight"):
        raise ValueError("Selected class weight changed")
    if model.get("source_commit") != frozen["source_commit"]:
        raise ValueError("Training source commit changed")
    if any(model.get(key) != frozen[key] for key in ("dataset_sha256", "split_manifest_sha256")):
        raise ValueError("Dataset or split snapshot changed")
    if not math.isclose(model["threshold"], frozen["threshold"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Selected threshold changed")
    observed, reference = actual["test"], expected["test"]
    for key in ("confusion_matrix", "denominators"):
        if observed[key] != reference[key]:
            raise ValueError(f"Held-out {key} changed")
    for key in ("precision", "recall", "f1", "false_positive_rate"):
        if not math.isclose(observed[key], reference[key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Held-out {key} changed")
    return {
        "status": "metrics_reproduced",
        "source_commit": model["source_commit"],
        "dataset_sha256": model["dataset_sha256"],
        "split_manifest_sha256": model["split_manifest_sha256"],
        "available_lock_sha256": model["lock_sha256"],
        "original_lock_sha256": frozen["lock_sha256"],
        "original_environment_reproduced": model["lock_sha256"] == frozen["lock_sha256"],
        "original_model_binary_reproduced": model["model_sha256"] == frozen["model_sha256"],
        "threshold": model["threshold"],
        "test": observed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-report", type=Path, required=True)
    parser.add_argument("--actual-model", type=Path, required=True)
    parser.add_argument("--expected-report", type=Path, required=True)
    parser.add_argument("--expected-model", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
