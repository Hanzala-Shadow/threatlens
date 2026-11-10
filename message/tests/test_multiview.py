import copy
import csv
import hashlib
import json

import joblib
import numpy as np
import pytest
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline

from message import multiview, multiview_train, nli_cache
from message.model import MessageModel
from message.nli_blend import NliBlendClassifier
from message.nli_statements import StatementNliFeatures
from message.train import train as old_train


def fixture_matrix():
    rng = np.random.default_rng(43)
    return sparse.csr_matrix(rng.uniform(0, 1, (100, 46))), np.tile([0, 1], 50)


@pytest.mark.parametrize("weight", [None, "balanced"])
def test_zero_ratio_exact_frozen_control_parity(weight):
    values, labels = fixture_matrix()
    weights = np.where(labels, 5, 0.5)
    original = NliBlendClassifier(C=1, histogram_weight=0.1, class_weight=weight).fit(
        values, labels, weights
    )
    control = multiview.MultiviewClassifier(1, 0, weight).fit(values, labels, weights)
    np.testing.assert_array_equal(control.predict_proba(values), original.predict_proba(values))
    np.testing.assert_array_equal(control.linear_.coef_, original.linear_.coef_)
    assert control.view_evidence_["linear_rows"] == len(labels)


@pytest.mark.parametrize("ratio", [0, 0.25, 1])
def test_per_row_confidence_mass_and_feature_immutability(ratio):
    values, labels = fixture_matrix()
    before = values.copy()
    weights = np.arange(1, 101, dtype=float)
    augmented, repeated, divided, evidence = multiview.training_views(
        values, labels, weights, ratio
    )
    np.testing.assert_array_equal(before.toarray(), values.toarray())
    np.testing.assert_array_equal(augmented[:100].toarray(), values.toarray())
    assert (
        evidence["original_weight_sha256"]
        == hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest()
    )
    assert sum(evidence["original_class_counts"]) == 100
    if ratio:
        np.testing.assert_array_equal(augmented[100:, :-40].toarray(), np.zeros((100, 6)))
        np.testing.assert_array_equal(augmented[100:, -40:].toarray(), values[:, -40:].toarray())
        np.testing.assert_allclose(divided[:100] + divided[100:], weights)
        np.testing.assert_array_equal(repeated, np.tile(labels, 2))
    else:
        np.testing.assert_array_equal(divided, weights)
    np.testing.assert_allclose(divided.sum(), weights.sum())


def test_masked_training_full_inference_and_serialization(tmp_path):
    values, labels = fixture_matrix()
    model = multiview.MultiviewClassifier(masked_view_ratio=0.25).fit(values, labels)
    expected = 0.9 * model.linear_.predict_proba(values) + 0.1 * model.histogram_.predict_proba(
        values[:, -40:]
    )
    np.testing.assert_array_equal(model.predict_proba(values), expected)
    path = tmp_path / "classifier.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict_proba(values), expected)
    with pytest.raises(ValueError, match="dimensions changed"):
        model.predict_proba(np.zeros((1, 47)))


@pytest.mark.parametrize("kind", ["ratio", "C", "class", "labels", "nan", "zero", "shape", "nli"])
def test_invalid_fitting_inputs_fail(kind):
    values, labels = fixture_matrix()
    weights = np.ones(100)
    options = {}
    if kind == "ratio":
        options["masked_view_ratio"] = 0.5
    elif kind == "C":
        options["C"] = 2
    elif kind == "class":
        options["class_weight"] = "other"
    elif kind == "labels":
        labels[:] = 0
    elif kind == "nan":
        weights[0] = np.nan
    elif kind == "zero":
        weights[0] = 0
    elif kind == "shape":
        weights = weights[:-1]
    else:
        values[0, -1] = 4
    with pytest.raises(ValueError):
        multiview.MultiviewClassifier(**options).fit(values, labels, weights)


def test_fixed_policy_and_old_entrypoint(tmp_path, monkeypatch):
    policy = multiview.load_policy()
    assert len(multiview.configurations(policy)) == 12
    assert multiview.configurations(policy)[:4] == [
        (0, 1, None),
        (0, 1, "balanced"),
        (0, 4, None),
        (0, 4, "balanced"),
    ]
    path = tmp_path / "policy.json"
    path.write_text(multiview.POLICY_PATH.read_text() + " ")
    monkeypatch.setattr(multiview, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        multiview.load_policy()
    with pytest.raises(ValueError, match="dedicated"):
        old_train("unused", "unused", multiview.VERSION)


def test_train_only_lexical_basis_without_provider_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Provider or old cache path was called")

    monkeypatch.setattr(StatementNliFeatures, "embeddings", forbidden)
    monkeypatch.setattr(nli_cache, "load", forbidden)
    monkeypatch.setattr(nli_cache, "prepare", forbidden)
    rows = {
        name: [{"text": text}, {"text": text}]
        for name, text in (
            ("train", "trainingtoken ordinary work note"),
            ("validation", "developmenttoken"),
            ("weak", "weaktoken"),
        )
    }
    cached = {name: np.full((2, 40), 0.5, dtype=np.float32) for name in rows}
    features, matrices = multiview_train.feature_matrices(rows, cached, "unused")
    assert features._encoder is None
    names = features.lexical_.get_feature_names_out()
    assert any("trainingtoken" in name for name in names)
    assert not any("developmenttoken" in name or "weaktoken" in name for name in names)
    for matrix in matrices.values():
        np.testing.assert_array_equal(matrix[:, -40:].toarray(), np.full((2, 40), 1.5))


@pytest.mark.parametrize("feasible", [False, True])
def test_all_candidates_once_control_or_failure_saves_only_selection(
    tmp_path, monkeypatch, feasible
):
    policy = multiview.load_policy()
    rows = {
        name: [{"text": f"text{i}", "label": str(i % 2), "source": "fixture"} for i in range(100)]
        for name in ("train", "validation", "weak")
    }
    values, _ = fixture_matrix()
    weights = np.r_[np.full(99, 443.5), 477.0]
    monkeypatch.setattr(multiview_train, "runtime", lambda _: {"source_commit": "fixture"})
    monkeypatch.setattr(
        multiview_train,
        "load_inputs",
        lambda *a: ({"dataset_sha256": policy["input_snapshot"]["dataset_sha256"]}, rows, {}, {}),
    )
    monkeypatch.setattr(multiview_train, "confidence_weights", lambda *a: weights)
    monkeypatch.setattr(
        multiview_train, "feature_matrices", lambda *a: (None, {n: values for n in rows})
    )
    calls = []

    def select(*args, **kwargs):
        calls.append((len(args[0]), kwargs))
        return 0.5, {
            "targets_met": feasible,
            "worst_channel_f1": 0.5,
            "channel_stability": {"targets_met": feasible},
        }

    monkeypatch.setattr(multiview_train.channel_stability, "select", select)
    monkeypatch.setattr(multiview_train, "metrics", lambda *a: {"f1": 0.5, "precision": 0.5})
    output = tmp_path / "output"
    result = multiview_train.train("unused", "unused", "unused", output)
    assert result["status"] == (
        "selected_control_not_advanced" if feasible else "failed_development_targets"
    )
    assert [p.name for p in output.iterdir()] == ["selection.json"]
    report = json.loads((output / "selection.json").read_text())
    assert len(calls) == 12 and all(c[1]["midpoints"] for c in calls)
    assert report["classifier_fits"] == 24 and report["model_runs"] == 0
    assert report["selected_candidate"]["masked_view_ratio"] == 0
    original = (output / "selection.json").read_bytes()
    with pytest.raises(ValueError, match="first .24"):
        multiview_train.train("unused", "unused", "unused", output)
    assert (output / "selection.json").read_bytes() == original


def valid_binding():
    policy = multiview.load_policy()
    snapshot = policy["input_snapshot"]
    evidence = {
        "masked_view_ratio": 0.25,
        "original_rows": 57356,
        "linear_rows": 114712,
        "histogram_rows": 57356,
        "original_class_counts": [49581, 7775],
        "original_total_weight": 44383.5,
        "full_total_weight": 44383.5 / 1.25,
        "masked_total_weight": 44383.5 * 0.25 / 1.25,
        "original_weight_sha256": "a" * 64,
    }
    return {
        "model_version": multiview.VERSION,
        "classifier_family": multiview.FAMILY,
        "training_objective_experiment": multiview.EXPERIMENT,
        "experiment_protocol_sha256": multiview.POLICY_SHA256,
        "multiview_code": multiview.code_bindings(),
        "frozen_code": policy["frozen_code"],
        "input_snapshot": snapshot,
        "input_snapshot_sha256": multiview.canonical_sha256(snapshot),
        "dataset_sha256": snapshot["dataset_sha256"],
        "split_manifest_sha256": snapshot["split_manifest_sha256"],
        "lock_sha256": policy["dependency_lock"]["sha256"],
        "multiview_parameters": multiview.MultiviewClassifier().configuration(),
        "view_evidence": evidence,
        "view_evidence_sha256": multiview.canonical_sha256(evidence),
        "fitting_device": "cpu",
        "channel_stability": {"targets_met": True},
        "development_targets_met": True,
    }


@pytest.mark.parametrize(
    "change", ["cuda", "control", "code", "input", "mass", "counts", "gates", "family"]
)
def test_loader_rejects_tampering_before_deserialization(tmp_path, monkeypatch, change):
    binding = valid_binding()
    multiview.validate_manifest(binding, "cpu")
    binding.update(
        model_sha256=hashlib.sha256(b"placeholder").hexdigest(),
        sklearn_version=sklearn.__version__,
        threshold=0.5,
        positive_class=1,
    )
    (tmp_path / "pipeline.joblib").write_bytes(b"placeholder")
    device = "cuda" if change == "cuda" else "cpu"
    if change == "control":
        binding["multiview_parameters"]["masked_view_ratio"] = 0
    elif change == "code":
        binding["multiview_code"]["multiview_train.py"] = "changed"
    elif change == "input":
        binding["input_snapshot"]["populations"]["validation"]["rows"] += 1
    elif change == "mass":
        binding["view_evidence"]["full_total_weight"] += 10
    elif change == "counts":
        binding["view_evidence"]["original_class_counts"] = [49580, 7776]
    elif change == "gates":
        binding["channel_stability"]["targets_met"] = False
    elif change == "family":
        binding["classifier_family"] = "other"
    (tmp_path / "manifest.json").write_text(json.dumps(binding))
    monkeypatch.setattr("message.model.joblib.load", lambda *a: pytest.fail("Late metadata guard"))
    with pytest.raises(ValueError, match="multiview"):
        MessageModel(tmp_path, device=device)


def test_post_load_configuration_and_input_bindings():
    values, labels = fixture_matrix()
    classifier = multiview.MultiviewClassifier().fit(values, labels)
    binding = {
        "multiview_parameters": classifier.configuration(),
        "view_evidence": classifier.view_evidence_,
        "input_snapshot": {"fixture": True},
        "channel_stability": {"targets_met": True},
    }
    classifier.input_snapshot_ = copy.deepcopy(binding["input_snapshot"])
    classifier.channel_stability_ = copy.deepcopy(binding["channel_stability"])
    pipeline = Pipeline([("tfidf", StatementNliFeatures(lexical=True)), ("classifier", classifier)])
    multiview.validate_fitted(pipeline, binding)
    classifier.input_snapshot_["fixture"] = False
    with pytest.raises(ValueError, match="provenance"):
        multiview.validate_fitted(pipeline, binding)
    classifier.input_snapshot_ = copy.deepcopy(binding["input_snapshot"])
    classifier.linear_.C = 1
    with pytest.raises(ValueError, match="provenance"):
        multiview.validate_fitted(pipeline, binding)


def test_input_hash_fails_before_any_csv_or_matrix_read(tmp_path, monkeypatch):
    policy = multiview.load_policy()
    data = tmp_path / "data"
    (data / "splits").mkdir(parents=True)
    (data / "splits/manifest.json").write_text("{}")
    monkeypatch.setattr(
        multiview_train.csv, "DictReader", lambda *a: pytest.fail("Read before guard")
    )
    monkeypatch.setattr(
        multiview_train.np, "load", lambda *a, **k: pytest.fail("Matrix before guard")
    )
    with pytest.raises(ValueError, match="fingerprint"):
        multiview_train.load_inputs(data, tmp_path / "cache", tmp_path / "encoder", policy)


def bounded_inputs(tmp_path, monkeypatch, overlap=False, long_text=False):
    policy = copy.deepcopy(multiview.load_policy())
    snapshot = policy["input_snapshot"]
    data, cache, encoder = [tmp_path / name for name in ("data", "cache", "encoder")]
    (data / "splits").mkdir(parents=True)
    cache.mkdir()
    encoder.mkdir()
    provider = {"fixture": True}
    (encoder / "manifest.json").write_text(json.dumps(provider))
    snapshot["provider_manifest_sha256"] = multiview.digest(encoder / "manifest.json")
    manifest = {
        "dataset_sha256": snapshot["dataset_sha256"],
        "contact_independent_features": True,
        "training_weight_policy": snapshot["original_confidence_weight_policy"],
        "splits": {},
    }
    state = {
        "status": "complete",
        "fingerprint": {
            "device": "cpu",
            "dataset_sha256": snapshot["dataset_sha256"],
            "provider_manifest_sha256": snapshot["provider_manifest_sha256"],
        },
        "populations": {},
    }
    for name, relative in multiview_train.FILES.items():
        rows = [
            {
                "message_id": name + str(i),
                "group_id": name + str(i),
                "source": "nus_weak_negative" if name == "weak" else "fixture",
                "label": "0" if name == "weak" else str(i % 2),
                "text": f"{name} ordinary item {i}",
            }
            for i in range(4)
        ]
        if overlap and name == "validation":
            rows[0]["group_id"] = "train0"
        if long_text:
            rows[0]["text"] = "long original message " * 7000
        with (data / relative).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        projected = list(
            dict.fromkeys(multiview_train.contact_independent_text(r["text"]) for r in rows)
        )
        values = np.tile(np.array([0.2, 0.3, 0.5, 0.2, 0.5], np.float32), (4, 8))
        np.save(cache / f"{name}.npy", values, allow_pickle=False)
        snapshot["populations"][name] = {
            "rows": 4,
            "input_sha256": multiview.digest(data / relative),
            "matrix_sha256": multiview.digest(cache / f"{name}.npy"),
        }
        state["populations"][name] = {
            "projection_sha256": hashlib.sha256(
                json.dumps(projected, ensure_ascii=False).encode()
            ).hexdigest(),
            "unique_inputs": len(projected),
            "matrix_sha256": snapshot["populations"][name]["matrix_sha256"],
        }
        info = {"sha256": snapshot["populations"][name]["input_sha256"]}
        if name == "weak":
            manifest["conversation_development"] = {**info, "rows": 4}
        else:
            manifest["splits"][name] = {**info, "class_counts": {"0": 2, "1": 2}}
    (data / "splits/manifest.json").write_text(json.dumps(manifest))
    snapshot["split_manifest_sha256"] = multiview.digest(data / "splits/manifest.json")
    state["fingerprint"]["split_manifest_sha256"] = snapshot["split_manifest_sha256"]
    (cache / "manifest.json").write_text(json.dumps(state))
    snapshot["cache_manifest_sha256"] = multiview.digest(cache / "manifest.json")
    snapshot["training_source_counts"] = {"fixture": 4}
    monkeypatch.setattr(multiview_train, "validate_provider", lambda *a: provider)
    return data, cache, encoder, policy


@pytest.mark.parametrize("change", [None, "csv", "matrix", "overlap"])
def test_bounded_original_population_and_matrix_path(tmp_path, monkeypatch, change):
    data, cache, encoder, policy = bounded_inputs(tmp_path, monkeypatch, change == "overlap")
    if change == "csv":
        with (data / "splits/validation.csv").open("a") as stream:
            stream.write("changed")
    elif change == "matrix":
        with (cache / "train.npy").open("ab") as stream:
            stream.write(b"changed")
    reads = []
    original_reader = multiview_train.csv.DictReader

    def reader(stream, *a, **kw):
        reads.append(str(stream.name))
        assert stream.name.endswith(tuple(multiview_train.FILES.values()))
        return original_reader(stream, *a, **kw)

    monkeypatch.setattr(multiview_train.csv, "DictReader", reader)
    if change:
        with pytest.raises(ValueError, match="fingerprint|alignment|overlap"):
            multiview_train.load_inputs(data, cache, encoder, policy)
    else:
        _, rows, matrices, _ = multiview_train.load_inputs(data, cache, encoder, policy)
        assert len(reads) == 3 and all(len(r) == 4 for r in rows.values())
        assert all(m.shape == (4, 40) for m in matrices.values())


def test_long_original_csv_fields_are_preserved(tmp_path, monkeypatch):
    data, cache, encoder, policy = bounded_inputs(tmp_path, monkeypatch, long_text=True)
    previous = csv.field_size_limit(131072)
    try:
        _, rows, _, _ = multiview_train.load_inputs(data, cache, encoder, policy)
        assert all(r[0]["text"] == "long original message " * 7000 for r in rows.values())
    finally:
        csv.field_size_limit(previous)


def test_positive_fit_freezes_before_any_heldout_use(tmp_path, monkeypatch):
    policy = multiview.load_policy()
    rows = {
        name: [
            {
                "text": "routine work notice" if i % 2 else "request secret password",
                "label": str(i % 2),
                "source": "fixture",
            }
            for i in range(100)
        ]
        for name in ("train", "validation", "weak")
    }
    values, _ = fixture_matrix()
    features = StatementNliFeatures(lexical=True).fit([r["text"] for r in rows["train"]])
    provider = {"files": {}, "kind": "frozen_statement_nli_message_intent"}
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "manifest.json").write_text(json.dumps(provider))
    monkeypatch.setattr(multiview_train, "runtime", lambda _: {"source_commit": "fixture"})
    monkeypatch.setattr(
        multiview_train,
        "load_inputs",
        lambda *a: (
            {"dataset_sha256": policy["input_snapshot"]["dataset_sha256"]},
            rows,
            {},
            provider,
        ),
    )
    monkeypatch.setattr(
        multiview_train, "confidence_weights", lambda *a: np.r_[np.full(99, 443.5), 477.0]
    )
    monkeypatch.setattr(
        multiview_train, "feature_matrices", lambda *a: (features, {n: values for n in rows})
    )
    selections = []

    def select(*a, **kw):
        feasible = len(selections) >= 4
        selections.append(feasible)
        return 0.5, {
            "targets_met": feasible,
            "worst_channel_f1": 0.5,
            "channel_stability": {"targets_met": feasible},
        }

    monkeypatch.setattr(multiview_train.channel_stability, "select", select)
    monkeypatch.setattr(multiview_train, "metrics", lambda *a: {"f1": 0.5, "precision": 0.5})
    # Real manifest guards are tested separately with exact frozen population counts.
    monkeypatch.setattr(multiview, "validate_manifest", lambda *a: None)
    monkeypatch.setattr(multiview_train.importlib.metadata, "version", lambda *a: "fixture-version")
    output = tmp_path / "output"
    result = multiview_train.train("unused", "unused", encoder, output)
    assert result["status"] == "pending_internal_evaluation"
    assert set(p.name for p in output.iterdir()) == {
        "encoder",
        "pipeline.joblib",
        "fitting.json",
        "manifest.json",
    }
    artifact = json.loads((output / "manifest.json").read_text())
    pipeline = joblib.load(output / "pipeline.joblib")
    multiview.validate_fitted(pipeline, artifact)
    assert artifact["multiview_parameters"]["masked_view_ratio"] == 0.25
    assert artifact["model_sha256"] == multiview.digest(output / "pipeline.joblib")
    assert artifact["evaluation_stage"] == "pending_internal_evaluation"
    assert artifact["mlflow_run_id"] is None and not (output / "metrics.json").exists()
    with pytest.raises(ValueError, match="Complete internal"):
        MessageModel(output)
