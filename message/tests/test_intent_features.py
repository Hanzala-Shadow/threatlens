from pathlib import Path

import numpy as np
import pytest
import sklearn

from message.data import read_csv, write_csv, write_json
from message.finetune import token_cache, verify_encoder_training
from message.intent_data import prepare, regroup
from message.intent_features import (
    IntentSemanticFeatures,
    contact_independent_text,
    intent_vectorizer,
)
from message.model import MessageModel, sha256
from message.semantic import SemanticFeatures, semantic_text


@pytest.mark.parametrize(
    "contact",
    [
        "https://receipt.example.invalid/view",
        "+447700900123",
        "help@bank.example.com",
        "1234",
        "<URL>",
    ],
)
def test_recognized_contact_and_numeric_presence_cannot_change_lexical_input(contact):
    body = "Your payment receipt is ready."
    assert contact_independent_text(body + " " + contact) == contact_independent_text(body)
    features = intent_vectorizer().fit(
        [body, body, "Send your password now", "Send your password now"]
    )
    original = features.transform([body])
    assert (original != features.transform([body + " " + contact])).nnz == 0


def test_contact_independent_features_preserve_actions_and_negation():
    safe = contact_independent_text("Do not share your PIN or password. Code 123456.")
    unsafe = contact_independent_text("Send your PIN and password to this officer: +447700900123")
    assert "do not share your pin or password" in safe
    assert "send your pin and password to this officer" in unsafe
    assert "token" not in safe + unsafe
    assert safe != unsafe


def test_semantic_feature_uses_the_same_contact_independent_input(monkeypatch):
    captured = []

    def embeddings(self, texts):
        captured.extend(texts)
        return np.zeros((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(SemanticFeatures, "embeddings", embeddings)
    features = IntentSemanticFeatures("unused")
    text = "Keep your password private. https://receipt.example.invalid/view"
    assert features.embeddings([text]).shape == (1, 384)
    assert captured == [contact_independent_text(text)]


def test_training_token_cache_applies_the_inference_preprocessor():
    captured = []

    def tokenizer(texts, **kwargs):
        captured.append(texts)
        if kwargs.get("return_tensors") == "np":
            return {
                k: np.ones((len(texts), 128), dtype=int) for k in ["input_ids", "attention_mask"]
            }
        return {"input_ids": [[1] * len(text.split()) for text in texts]}

    features = IntentSemanticFeatures("unused")
    features._tokenizer = tokenizer
    features._tail_tokenizer = tokenizer
    text = "Do not share your PIN. https://receipt.example.invalid/view"
    cache = token_cache(features, [text])
    expected = [semantic_text(contact_independent_text(text))]
    assert captured == [expected, expected]
    assert not cache["long"].any()


def snapshot(tmp_path, overlapping=False):
    base, cohort = tmp_path / "base", tmp_path / "cohort"
    rows = []
    parts = {}
    for name in ["train", "validation", "test"]:
        parts[name] = [
            {
                "message_id": name + str(i),
                "text": name + " discussion " + chr(97 + i // 26) + chr(97 + i % 26),
                "label": str(i % 2),
                "source": "gold",
                "group_id": name + str(i),
            }
            for i in range(140 if name == "train" else 14)
        ]
        rows.extend(parts[name])
        write_csv(base / f"splits/{name}.csv", parts[name])
    diagnostic = [
        {
            "message_id": "weak",
            "text": "Lunch arrangements for our local kitchen",
            "label": "0",
            "source": "nus_weak_negative",
            "group_id": "weak",
        }
    ]
    write_csv(base / "development-conversations.csv", diagnostic)
    write_csv(base / "processed/messages.csv", rows + diagnostic)
    manifest = {
        "dataset_sha256": sha256(base / "processed/messages.csv"),
        "splits": {name: {"sha256": sha256(base / f"splits/{name}.csv")} for name in parts},
        "evaluation_references": {},
        "group_overlap": 0,
        "conversation_development": {
            "rows": 1,
            "sha256": sha256(base / "development-conversations.csv"),
        },
    }
    write_json(base / "splits/manifest.json", manifest)
    write_json(base / "evaluation/manifest.json", {"training_manifest_sha256": "old"})
    candidate = (
        dict(parts["train"][0])
        if overlapping
        else {
            "message_id": "new",
            "text": "Gardeners finished planting tomatoes yesterday",
            "label": "0",
            "source": "malawi_human",
            "group_id": "new",
        }
    )
    write_csv(cohort / "messages.csv", [candidate])
    write_json(
        cohort / "manifest.json",
        {
            "messages_sha256": sha256(cohort / "messages.csv"),
            "frozen_model": {
                "dataset_sha256": manifest["dataset_sha256"],
                "split_manifest_sha256": sha256(base / "splits/manifest.json"),
            },
        },
    )
    return base, cohort, manifest


def test_intent_snapshot_regroups_only_prior_fitting_and_preserves_original_tests(tmp_path):
    base, cohort, original = snapshot(tmp_path)
    prior = (base / "splits/manifest.json").read_bytes()
    target = tmp_path / "intent"
    manifest = prepare(target, base, cohort)
    assert manifest["dataset_sha256"] != original["dataset_sha256"]
    assert manifest["contact_independent_features"] is True
    assert manifest["evaluation_references"][str(cohort / "messages.csv")] == sha256(
        cohort / "messages.csv"
    )
    assert (base / "splits/manifest.json").read_bytes() == prior
    original_fitting = {row["message_id"] for row in read_csv(base / "splits/train.csv")}
    memberships = []
    for name in ["train", "validation", "test"]:
        rows = read_csv(target / f"splits/{name}.csv")
        assert {row["message_id"] for row in rows} <= original_fitting
        memberships.append({row["group_id"] for row in rows})
    assert all(not a & b for i, a in enumerate(memberships) for b in memberships[i + 1 :])
    for name in ["validation", "test"]:
        assert manifest["evaluation_references"][str(base / f"splits/{name}.csv")] == sha256(
            base / f"splits/{name}.csv"
        )


def test_intent_snapshot_quarantines_new_reference_overlap_from_fitting(tmp_path):
    base, cohort, _ = snapshot(tmp_path, overlapping=True)
    target = tmp_path / "intent"
    manifest = prepare(target, base, cohort)
    assert "train0" not in {
        row["message_id"] for row in read_csv(target / "processed/messages.csv")
    }
    assert (
        manifest["contact_independent_trial"]["accounting"]["removed_fitting_rows"][
            "protected_reference_overlap"
        ]
        == 1
    )


@pytest.mark.parametrize("development", [False, True])
def test_projection_overlap_quarantines_whole_parent_family(development):
    def row(identity, text, group, source="gold", label="0"):
        return {
            "message_id": identity,
            "text": text,
            "group_id": group,
            "source": source,
            "label": label,
        }

    reserved = [
        row(
            "r",
            "Monthly fee confirmed. https://receipt.example.invalid",
            "reserved",
            "nus_weak_negative" if development else "gold",
        )
    ]
    fitting = [
        row("a", "Monthly fee confirmed.", "parent"),
        row("b", "Another member of this complete receipt family", "parent", label="1"),
    ]
    retained, diagnostic, accounting, _ = regroup(
        [] if development else reserved, fitting, reserved if development else []
    )
    assert retained == []
    reason = "weak_development_overlap" if development else "protected_reference_overlap"
    assert accounting["removed_fitting_rows"][reason] == 2
    assert bool(diagnostic) == development


def test_projection_label_conflicts_are_removed_before_splitting():
    fitting = [
        {
            "message_id": str(i),
            "text": "Your code " + code,
            "group_id": str(i),
            "source": "gold",
            "label": str(i),
        }
        for i, code in enumerate(["1234", "5678"])
    ]
    retained, _, accounting, _ = regroup([], fitting, [])
    assert retained == []
    assert accounting["removed_fitting_rows"] == {"conflicting_projected_labels": 2}


def test_adapted_encoder_cannot_mix_contact_dependent_and_independent_input(tmp_path):
    base, _, manifest = snapshot(tmp_path)
    manifest["contact_independent_features"] = True
    info = {
        "completed": True,
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(base / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
    }
    with pytest.raises(ValueError, match="preprocessing does not match"):
        verify_encoder_training(info, base, manifest)
    info["contact_independent_features"] = True
    with pytest.raises(ValueError, match="code changed"):
        verify_encoder_training(info, base, manifest)
    info["intent_preprocessing_sha256"] = sha256(Path(__file__).parents[1] / "intent_features.py")
    verify_encoder_training(info, base, manifest)


def test_intent_code_checksum_is_checked_before_model_deserialization(tmp_path, monkeypatch):
    (tmp_path / "pipeline.joblib").write_bytes(b"do not deserialize")
    write_json(
        tmp_path / "manifest.json",
        {
            "model_sha256": sha256(tmp_path / "pipeline.joblib"),
            "sklearn_version": sklearn.__version__,
            "intent_preprocessing_sha256": "wrong",
        },
    )

    def unexpected_load(_):
        pytest.fail("Deserialization must follow preprocessing verification")

    monkeypatch.setattr("message.model.joblib.load", unexpected_load)
    with pytest.raises(ValueError, match="contact-independent preprocessing"):
        MessageModel(tmp_path)
