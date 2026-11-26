import copy
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from message import source_transfer_audit as audit


def digest(value):
    return hashlib.sha256(value).hexdigest()


def examples():
    families = [
        "fintech_fraud",
        "notification_synthetic_v2",
        "pakistan_fraud",
        "roman_training",
        "smishdetect_english",
    ]
    rows = []
    for index, source in enumerate(families):
        for label in (0, 1):
            rows.append(
                {
                    "message_id": f"private-{index}-{label}",
                    "group_id": f"group-{index}-{label}",
                    "source": source,
                    "text": f"Synthetic message {index} label {label}",
                    "label": str(label),
                }
            )
    for index in range(6):
        rows.append(
            {
                "message_id": f"single-{index}",
                "group_id": f"single-group-{index}",
                "source": f"single_source_{index}",
                "text": f"Synthetic single source {index}",
                "label": "0",
            }
        )
    return rows


def fixture_inputs(tmp_path, rows=None):
    rows = examples() if rows is None else rows
    policy = copy.deepcopy(audit.load_policy())
    policy["input_snapshot"]["rows"] = len(rows)
    policy["input_snapshot"]["labels"] = dict(Counter(row["label"] for row in rows))
    policy["input_snapshot"]["dataset_sha256"] = "fixture-dataset"
    policy["input_snapshot"]["provider_manifest_sha256"] = "fixture-provider"
    policy["fixed_held_out_families"] = {name: {"0": 1, "1": 1} for name in audit.FOLDS}
    data = tmp_path / "data/intent-0.14.0"
    cache = tmp_path / "artifacts/nli-cache-0.18.0"
    (data / "splits").mkdir(parents=True)
    cache.mkdir(parents=True)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (data / "splits/train.csv").write_text(output.getvalue())
    train_sha = audit.digest(data / "splits/train.csv")
    policy["input_snapshot"]["train_csv_sha256"] = train_sha
    manifest = {
        "dataset_sha256": "fixture-dataset",
        "splits": {
            "train": {"sha256": train_sha, "class_counts": policy["input_snapshot"]["labels"]}
        },
        "training_weight_policy": policy["fixed_baseline"]["original_confidence_weights"],
    }
    (data / "splits/manifest.json").write_text(json.dumps(manifest))
    policy["input_snapshot"]["split_manifest_sha256"] = audit.digest(data / "splits/manifest.json")
    nli = np.tile(np.array([0.2, 0.3, 0.5, 0.2, 0.5], dtype=np.float32), (len(rows), 8))
    np.save(cache / "train.npy", nli)
    matrix_sha = audit.digest(cache / "train.npy")
    policy["input_snapshot"]["train_nli_matrix_sha256"] = matrix_sha
    unique = list(dict.fromkeys(audit.contact_independent_text(row["text"]) for row in rows))
    projection = digest(json.dumps(unique, ensure_ascii=False).encode())
    state = {
        "status": "complete",
        "fingerprint": {
            "device": "cpu",
            "dataset_sha256": "fixture-dataset",
            "split_manifest_sha256": policy["input_snapshot"]["split_manifest_sha256"],
            "provider_manifest_sha256": "fixture-provider",
        },
        "populations": {
            "train": {
                "projection_sha256": projection,
                "unique_inputs": len(unique),
                "matrix_sha256": matrix_sha,
            }
        },
    }
    (cache / "manifest.json").write_text(json.dumps(state))
    policy["input_snapshot"]["cache_manifest_sha256"] = audit.digest(cache / "manifest.json")
    sources = {}
    for row in rows:
        sources.setdefault(row["source"], Counter())[row["label"]] += 1
    original = {
        "counts": {
            "original_group_count": len(rows),
            "projection_order_sha256": projection,
            "sources": {name: {"label_counts": dict(counts)} for name, counts in sources.items()},
        }
    }
    audit_path = tmp_path / "message/reports/audit.json"
    audit_path.parent.mkdir(parents=True)
    audit_path.write_text(json.dumps(original))
    policy["motivation"]["source"] = "message/reports/audit.json"
    policy["motivation"]["source_sha256"] = audit.digest(audit_path)
    return policy, rows, nli, data, cache


def test_committed_scope_and_family_mapping():
    policy = audit.load_policy()
    assert policy["fold_order"] == audit.FOLDS
    assert policy["budget"]["development_and_held_out_csv_reads"] == 0
    assert policy["budget"]["threshold_searches"] == 0
    assert audit.family("fintech_safe", policy) == "fintech"
    assert audit.family("fintech_fraud", policy) == "fintech"
    assert audit.family("finee_weak_negative_url", policy) == "finee_weak_negative"


def test_fold_metrics_have_exact_denominators_and_no_row_predictions():
    result = audit.fold_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert result["denominators"] == {"0": 2, "1": 2}
    assert result["fixed_0_5_confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert result["roc_auc"] == 1.0 and result["average_precision"] == 1.0
    assert "0.1" not in json.dumps(result)
    with pytest.raises(ValueError):
        audit.fold_metrics([0, 0], [0.2, 0.3])


def test_only_original_train_inputs_are_read_and_tampering_stops(tmp_path, monkeypatch):
    policy, rows, nli, data, cache = fixture_inputs(tmp_path)
    forbidden = data / "splits/validation.csv"
    forbidden.write_text("forbidden held-out sentinel")
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != forbidden
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    loaded, matrix, families = audit.load_train(tmp_path, data, cache, policy)
    assert loaded == rows and np.array_equal(matrix, nli)
    assert families == policy["fixed_held_out_families"]
    (data / "splits/train.csv").write_text("changed original CSV")
    with pytest.raises(ValueError, match="fingerprint"):
        audit.load_train(tmp_path, data, cache, policy)


def test_original_long_csv_field_survives_without_truncation(tmp_path):
    rows = examples()
    rows[0]["text"] = "synthetic long field " * 7500
    policy, expected, _, data, cache = fixture_inputs(tmp_path, rows)
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(131072)
        loaded, _, _ = audit.load_train(tmp_path, data, cache, policy)
        assert loaded[0]["text"] == expected[0]["text"]
    finally:
        csv.field_size_limit(previous)


def test_five_fixed_folds_exclude_their_family_and_publish_aggregates(monkeypatch):
    policy = copy.deepcopy(audit.load_policy())
    rows = examples()
    policy["fixed_held_out_families"] = {name: {"0": 1, "1": 1} for name in audit.FOLDS}
    nli = np.tile(np.array([0.2, 0.3, 0.5, 0.2, 0.5], dtype=np.float32), (len(rows), 8))
    for index, row in enumerate(rows):
        nli[index, 0] = 0.8 if row["label"] == "1" else 0.2
        nli[index, 1] = 0.1 if row["label"] == "1" else 0.3
        nli[index, 2] = 0.1 if row["label"] == "1" else 0.5
    fitted = []

    class Vectorizer:
        def fit(self, texts):
            fitted.append(set(texts))
            return self

        def transform(self, texts):
            return sparse.csr_matrix(np.ones((len(texts), 1)))

    class Classifier:
        def __init__(self, **kwargs):
            assert kwargs == {"C": 4.0, "histogram_weight": 0.1, "class_weight": None}

        def fit(self, values, labels, sample_weight):
            assert values.shape[0] == len(labels) == len(sample_weight)
            assert set(labels.tolist()) == {0, 1}
            return self

        def predict_proba(self, values):
            scores = values[:, -40].toarray().ravel() / 3
            return np.column_stack([1 - scores, scores])

    monkeypatch.setattr(audit, "intent_vectorizer", Vectorizer)
    monkeypatch.setattr(audit, "NliBlendClassifier", Classifier)
    result = audit.audit_folds(rows, nli, policy)
    assert list(result) == audit.FOLDS and len(fitted) == 5
    for name, training_texts in zip(audit.FOLDS, fitted, strict=True):
        excluded = {row["text"] for row in rows if audit.family(row["source"], policy) == name}
        assert not training_texts & excluded
        assert result[name]["denominators"] == {"0": 1, "1": 1}
    exported = json.dumps(result)
    assert all(row["text"] not in exported and row["message_id"] not in exported for row in rows)


def test_completed_fold_checkpoint_is_bound_and_skipped(tmp_path, monkeypatch):
    policy = copy.deepcopy(audit.load_policy())
    policy["fixed_held_out_families"] = {name: {"0": 1, "1": 1} for name in audit.FOLDS}
    runtime = {"source_commit": "fixed-source"}
    output = tmp_path / "source-transfer.json"
    completed, start, save = audit.fold_checkpoints(output, policy, runtime)
    assert completed == {}
    metrics = audit.fold_metrics([0, 1], [0.2, 0.8])
    start("fintech")
    save("fintech", metrics)
    completed, start, save = audit.fold_checkpoints(output, policy, runtime)
    assert completed == {"fintech": metrics}
    rows = examples()
    nli = np.tile(np.array([0.2, 0.3, 0.5, 0.2, 0.5], dtype=np.float32), (len(rows), 8))
    called = []

    class Vectorizer:
        def fit(self, texts):
            called.append(len(texts))
            return self

        def transform(self, texts):
            return sparse.csr_matrix(np.ones((len(texts), 1)))

    class Classifier:
        def __init__(self, **kwargs):
            pass

        def fit(self, values, labels, sample_weight):
            return self

        def predict_proba(self, values):
            scores = np.full(values.shape[0], 0.5)
            return np.column_stack([1 - scores, scores])

    monkeypatch.setattr(audit, "intent_vectorizer", Vectorizer)
    monkeypatch.setattr(audit, "NliBlendClassifier", Classifier)
    result = audit.audit_folds(rows, nli, policy, completed=completed, start=start, save=save)
    assert result["fintech"] == metrics and len(called) == 4
    directory = tmp_path / "source-transfer.fold-checkpoints"
    assert len(list(directory.glob("*.json"))) == 11
    changed = copy.deepcopy(policy)
    changed["input_snapshot"]["rows"] += 1
    with pytest.raises(ValueError, match="binding"):
        audit.fold_checkpoints(output, changed, runtime)


def test_started_fold_without_result_refuses_refit(tmp_path):
    policy = audit.load_policy()
    output = tmp_path / "source-transfer.json"
    _, start, _ = audit.fold_checkpoints(output, policy, {"source_commit": "fixed-source"})
    start("fintech")
    with pytest.raises(ValueError, match="Indeterminate"):
        audit.fold_checkpoints(output, policy, {"source_commit": "fixed-source"})


def test_aggregate_cannot_escape_isolated_workspace(tmp_path):
    with pytest.raises(ValueError, match="isolated cloud workspace"):
        audit.run(tmp_path / "root", None, None, tmp_path / audit.AUDIT_NAME)
