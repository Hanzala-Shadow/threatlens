import copy
import json

import numpy as np
import pytest
import sklearn
from scipy import sparse

from message import conditional_nli, conditional_nli_train
from message.model import MessageModel
from message.train import train as old_train


def input_matrix():
    lexical = sparse.csr_matrix([[1.0, 2.0], [0.0, 1.0]])
    nli = np.zeros((2, 8, 5), dtype=np.float32)
    nli[:, :, :3] = [0.25, 0.5, 0.25]
    nli[0, 0, :3] = [0.8, 0.1, 0.1]
    nli[0, 4, :3] = [0.1, 0.1, 0.8]
    nli[1, 0, :3] = [0.1, 0.1, 0.8]
    nli[1, 4, :3] = [0.7, 0.2, 0.1]
    nli[:, :, 3] = nli[:, :, 0]
    nli[:, :, 4] = nli[:, :, 2]
    return sparse.hstack([lexical, sparse.csr_matrix(3 * nli.reshape(2, 40))], format="csr")


def test_fixed_sparse_interactions_keep_full_lexical_and_nli():
    values = input_matrix()
    before = values.copy()
    result = conditional_nli.interaction_matrix(values).toarray()
    np.testing.assert_array_equal(values.toarray(), before.toarray())
    np.testing.assert_array_equal(result[:, :42], before.toarray())
    np.testing.assert_allclose(result[0, 42:44], [0.6, 1.2], atol=1e-6)
    np.testing.assert_allclose(result[0, 44:], [-0.5, -1.0], atol=1e-6)
    np.testing.assert_allclose(result[1, 42:44], [0, -0.5], atol=1e-6)
    np.testing.assert_allclose(result[1, 44:], [0, 0.4], atol=1e-6)
    assert result.shape == (2, 46)


@pytest.mark.parametrize("kind", ["nan", "probability", "normalization", "dimensions"])
def test_invalid_original_nli_matrix_rejected(kind):
    values = input_matrix().tolil()
    if kind == "nan":
        values[0, 2] = np.nan
    elif kind == "probability":
        values[0, 2] = 4
    elif kind == "normalization":
        values[0, 2] = 0
    else:
        values = values[:, :-1]
    with pytest.raises(ValueError):
        conditional_nli.interaction_matrix(values)


def test_one_fixed_linear_fit_and_prediction_shape():
    values = sparse.vstack([input_matrix()] * 20, format="csr")
    labels = np.tile([1, 0], 20)
    weights = np.where(labels, 5.0, 0.5)
    classifier = conditional_nli.ConditionalNliClassifier().fit(values, labels, weights)
    expected = classifier.linear_.predict_proba(conditional_nli.interaction_matrix(values))
    np.testing.assert_array_equal(classifier.predict_proba(values), expected)
    assert classifier.fit_evidence_["original_total_weight"] == weights.sum()
    assert classifier.fit_evidence_["original_rows"] == len(labels)
    assert classifier.fit_evidence_["interaction_features"] == 46
    with pytest.raises(ValueError, match="dimensions changed"):
        classifier.predict_proba(values[:, :-1])
    with pytest.raises(ValueError):
        conditional_nli.ConditionalNliClassifier(C=1).fit(values, labels, weights)
    with pytest.raises(ValueError):
        conditional_nli.ConditionalNliClassifier().fit(values, labels, np.zeros(len(labels)))


def test_policy_hash_and_old_entrypoint(tmp_path, monkeypatch):
    policy = conditional_nli.load_policy()
    assert policy["budget"]["linear_fits"] == 1
    assert policy["budget"]["provider_feature_calls"] == 0
    path = tmp_path / "changed.json"
    path.write_text(conditional_nli.POLICY_PATH.read_text() + " ")
    monkeypatch.setattr(conditional_nli, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        conditional_nli.load_policy()
    with pytest.raises(ValueError, match="dedicated"):
        old_train("unused", "unused", conditional_nli.VERSION)


@pytest.mark.parametrize(
    "worst,expected",
    [(0.91, "failed_fixed_control_comparison"), (0.94, "pending_internal_evaluation")],
)
def test_single_candidate_stopping_and_first_output(tmp_path, monkeypatch, worst, expected):
    policy = conditional_nli.load_policy()
    rows = {
        name: [{"text": f"text{i}", "label": str(i % 2), "source": "fixture"} for i in range(100)]
        for name in ("train", "validation", "weak")
    }
    values = sparse.vstack([input_matrix()] * 50, format="csr")
    weights = np.r_[np.full(99, 443.5), 477.0]
    monkeypatch.setattr(conditional_nli_train, "runtime", lambda _: {"source_commit": "fixture"})
    provider_dir = tmp_path / "provider"
    provider_dir.mkdir()
    (provider_dir / "manifest.json").write_text("{}")
    monkeypatch.setattr(
        conditional_nli_train,
        "load_inputs",
        lambda *a: (
            {"dataset_sha256": policy["input_snapshot"]["dataset_sha256"]},
            rows,
            {},
            {"files": {}},
        ),
    )
    monkeypatch.setattr(
        conditional_nli_train.multiview_train, "confidence_weights", lambda *a: weights
    )
    monkeypatch.setattr(
        conditional_nli_train.multiview_train,
        "feature_matrices",
        lambda *a: (None, {name: values for name in rows}),
    )
    calls = []

    def select(*args, **kwargs):
        calls.append(kwargs)
        return 0.5, {
            "targets_met": True,
            "worst_channel_f1": worst,
            "channel_stability": {"targets_met": True},
        }

    monkeypatch.setattr(conditional_nli_train.channel_stability, "select", select)
    monkeypatch.setattr(conditional_nli_train, "metrics", lambda *a: {"f1": worst})
    output = tmp_path / "output"
    if expected == "pending_internal_evaluation":
        monkeypatch.setattr(conditional_nli, "validate_manifest", lambda *a: None)
        monkeypatch.setattr(conditional_nli, "validate_fitted", lambda *a: None)
        monkeypatch.setattr(
            conditional_nli_train.importlib.metadata,
            "version",
            lambda _: "fixture",
        )
    result = conditional_nli_train.train("unused", "unused", provider_dir, output)
    assert result["status"] == expected
    assert len(calls) == 1 and calls[0]["midpoints"] is True
    if expected != "pending_internal_evaluation":
        assert [p.name for p in output.iterdir()] == ["selection.json"]
        report = json.loads((output / "selection.json").read_text())
        assert report["classifier_fits"] == 1 and report["model_runs"] == 0
    before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="first .25"):
        conditional_nli_train.train("unused", "unused", provider_dir, output)
    assert before == {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}


def test_manifest_rejects_control_comparison_and_wrong_code(monkeypatch):
    policy = conditional_nli.load_policy()
    evidence = {
        "original_rows": 57356,
        "original_class_counts": [49581, 7775],
        "original_total_weight": 44383.5,
        "original_weight_sha256": "a" * 64,
        "original_features": 100,
        "interaction_features": 220,
    }
    binding = {
        "model_version": conditional_nli.VERSION,
        "classifier_family": conditional_nli.FAMILY,
        "training_objective_experiment": conditional_nli.EXPERIMENT,
        "experiment_protocol_sha256": conditional_nli.POLICY_SHA256,
        "conditional_code": conditional_nli.code_bindings(),
        "frozen_code": policy["frozen_code"],
        "input_snapshot": policy["input_snapshot"],
        "input_snapshot_sha256": conditional_nli.canonical_sha256(policy["input_snapshot"]),
        "dataset_sha256": policy["input_snapshot"]["dataset_sha256"],
        "split_manifest_sha256": policy["input_snapshot"]["split_manifest_sha256"],
        "lock_sha256": policy["dependency_lock"]["sha256"],
        "conditional_parameters": conditional_nli.ConditionalNliClassifier().configuration(),
        "fitting_device": "cpu",
        "channel_stability": {"targets_met": True},
        "development_targets_met": True,
        "worst_channel_f1": 0.94,
        "evaluation_stage": "pending_internal_evaluation",
        "fit_evidence": evidence,
        "fit_evidence_sha256": conditional_nli.canonical_sha256(evidence),
    }
    conditional_nli.validate_manifest(binding, "cpu")
    bad = copy.deepcopy(binding)
    bad["worst_channel_f1"] = 0.92
    with pytest.raises(ValueError):
        conditional_nli.validate_manifest(bad, "cpu")
    bad = copy.deepcopy(binding)
    bad["conditional_code"]["conditional_nli.py"] = "0" * 64
    with pytest.raises(ValueError):
        conditional_nli.validate_manifest(bad, "cpu")
    with pytest.raises(ValueError):
        conditional_nli.validate_manifest(binding, "cuda")


def test_message_loader_rejects_bad_conditional_binding_before_deserialization(
    tmp_path, monkeypatch
):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "pipeline.joblib").write_bytes(b"not a model")
    manifest = {
        "model_version": conditional_nli.VERSION,
        "classifier_family": conditional_nli.FAMILY,
        "training_objective_experiment": conditional_nli.EXPERIMENT,
        "model_sha256": conditional_nli.digest(folder / "pipeline.joblib"),
        "sklearn_version": sklearn.__version__,
        "nli_statement_preprocessing_sha256": conditional_nli.load_policy()["frozen_code"][
            "nli_statements.py"
        ],
        "encoder": {"kind": "frozen_statement_nli_message_intent"},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))

    def forbidden_load(*args, **kwargs):
        pytest.fail("Untrusted model bytes were deserialized")

    monkeypatch.setattr("message.model.joblib.load", forbidden_load)
    with pytest.raises(ValueError, match="Incompatible conditional NLI"):
        MessageModel(folder, allow_pending_internal=True)
