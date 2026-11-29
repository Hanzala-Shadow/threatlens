import numpy as np
import pytest

from message.data import write_csv, write_json
from message.finetune import balanced_weights, validated_data, verify_encoder_training
from message.model import sha256


def prepared(tmp_path, weak_gold=False, shared_group=False):
    parts = {}
    for name in ["train", "validation", "test"]:
        parts[name] = [
            {
                "message_id": name + str(label),
                "text": name + " sample " + str(label),
                "label": str(label),
                "source": "gold",
                "group_id": name + "group" + str(label),
            }
            for label in [0, 1]
        ]
    if weak_gold:
        parts["validation"][0]["source"] = "finee_weak_negative_url"
    if shared_group:
        parts["test"][0]["group_id"] = parts["train"][0]["group_id"]
    write_csv(tmp_path / "processed/messages.csv", [r for rows in parts.values() for r in rows])
    for name, rows in parts.items():
        write_csv(tmp_path / f"splits/{name}.csv", rows)
    manifest = {
        "dataset_sha256": sha256(tmp_path / "processed/messages.csv"),
        "splits": {n: {"sha256": sha256(tmp_path / f"splits/{n}.csv")} for n in parts},
        "evaluation_references": {},
    }
    write_json(tmp_path / "splits/manifest.json", manifest)
    return manifest


def test_encoder_data_guard_preserves_training_and_development_separation(tmp_path):
    manifest = prepared(tmp_path)
    actual, training, validation = validated_data(tmp_path)
    assert actual == manifest and len(training) == len(validation) == 2
    (tmp_path / "processed/messages.csv").write_text("changed")
    with pytest.raises(ValueError, match="processed"):
        validated_data(tmp_path)


def test_encoder_refuses_weak_gold_labels(tmp_path):
    prepared(tmp_path, weak_gold=True)
    with pytest.raises(ValueError, match="Weak labels"):
        validated_data(tmp_path)


def test_encoder_refuses_cross_partition_groups(tmp_path):
    prepared(tmp_path, shared_group=True)
    with pytest.raises(ValueError, match="leakage"):
        validated_data(tmp_path)


def test_adapted_encoder_must_match_the_fitted_training_snapshot(tmp_path):
    manifest = prepared(tmp_path)
    info = {
        "completed": True,
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(tmp_path / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
    }
    verify_encoder_training(info, tmp_path, manifest)
    for key, value in [
        ("completed", False),
        ("dataset_sha256", "wrong"),
        ("train_sha256", "wrong"),
        ("split_manifest_sha256", "wrong"),
    ]:
        with pytest.raises(ValueError, match="does not match"):
            verify_encoder_training({**info, key: value}, tmp_path, manifest)


def test_encoder_balancing_respects_confidence_before_balancing_classes():
    rows = [
        {"label": "1", "source": "explicit"},
        {"label": "0", "source": "finee_weak_negative_url"},
        {"label": "0", "source": "fintech_safe"},
    ]
    weights, report = balanced_weights(rows, {"fintech_": 5.0})
    assert np.isclose(weights[0], weights[1:].sum())
    assert np.isclose(weights[2], weights[1] * 10)
    assert report["confidence_weighted_class_totals"] == [5.5, 1.0]
