import importlib.metadata
import json

import joblib
import numpy as np
import pytest
from scipy import sparse

from message import (
    channel_stability,
    nli_blend,
    nli_cache,
    nli_statements,
    row_count_balance,
    selection,
    source_balance,
)
from message.data import read_csv, write_csv, write_json
from message.model import MessageModel, sha256
from message.tests.test_nli_features import research_data
from message.tests.test_nli_statements import provider, reserved_cohort
from message.train import train


def test_blend_averages_components_preserves_weights_and_serializes(tmp_path):
    values = sparse.csr_matrix(np.full((100, 43), 0.5))
    labels = np.repeat([0, 1], 50)
    model = nli_blend.NliBlendClassifier(histogram_weight=0.25).fit(
        values, labels, sample_weight=np.where(labels, 3.0, 1.0)
    )
    scores = model.predict_proba(values)
    np.testing.assert_allclose(scores[:, 1], 0.75, atol=0.0002)
    expected = 0.75 * model.linear_.predict_proba(values) + 0.25 * model.histogram_.predict_proba(
        values[:, -40:]
    )
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_allclose(scores.sum(axis=1), 1)
    path = tmp_path / "classifier.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict_proba(values.toarray()), scores)
    with pytest.raises(ValueError, match="dimensions changed"):
        model.predict_proba(np.full((1, 44), 0.5))


@pytest.mark.parametrize(
    "values", [np.zeros((2, 40)), np.full((2, 41), np.nan), np.full((2, 41), 4)]
)
def test_blend_rejects_missing_lexical_or_invalid_nli(values):
    with pytest.raises(ValueError, match="NLI"):
        nli_blend.NliBlendClassifier().fit(values, [0, 1])


@pytest.mark.parametrize(
    "change",
    [
        {"fitting_device": "cuda"},
        {"nli_cache_dir": None},
        {"defer_evaluation": False},
        {"reserved_cohorts": []},
        {"track": True},
        {"nli_histogram": True},
    ],
)
def test_blend_cannot_bypass_trial_isolation(change):
    options = dict(
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder="provider",
        nli_cache_dir="cache",
        reserved_cohorts=["reserved"],
        fitting_device="cpu",
        nli_blend=True,
    )
    options.update(change)
    with pytest.raises(ValueError, match="Blend fitting|one classifier experiment"):
        train("unused", "unused", "message-0.20.0", **options)


def test_blend_requires_fixed_protocol(tmp_path, monkeypatch):
    policy = json.loads(nli_blend.POLICY_PATH.read_text())
    policy["histogram_weight"] = [0.0]
    path = tmp_path / "policy.json"
    write_json(path, policy)
    monkeypatch.setattr(nli_blend, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="committed protocol"):
        nli_blend.load_policy("message-0.20.0")


@pytest.mark.parametrize(
    "mode,reject",
    [
        (mode, reject)
        for mode in ["blend", "source", "stability", "rows"]
        for reject in [False, True]
    ]
    + [("control", False)],
)
def test_blend_cache_matches_inference_and_keeps_heldout_unscored(
    tmp_path, monkeypatch, reject, mode
):
    row_balanced = mode in {"rows", "control"}
    source_balanced, stable = (
        mode in {"source", "stability"},
        mode in {"stability", "rows", "control"},
    )
    data = research_data(tmp_path / "data")
    if stable:
        development = read_csv(data / "splits/validation.csv")
        write_csv(
            data / "splits/validation.csv",
            [
                {**r, "message_id": r["message_id"] + str(i), "group_id": r["group_id"] + str(i)}
                for i in range(25)
                for r in development
            ],
        )
    rows = read_csv(data / "splits/train.csv")
    training = [
        {**row, "message_id": row["message_id"] + str(i), "group_id": row["group_id"] + str(i)}
        for i in range(8)
        for row in rows
    ]
    write_csv(data / "splits/train.csv", training)
    write_csv(
        data / "processed/messages.csv",
        training
        + read_csv(data / "splits/validation.csv")
        + read_csv(data / "splits/test.csv")
        + read_csv(data / "development-conversations.csv"),
    )
    manifest = json.loads((data / "splits/manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(data / "processed/messages.csv")
    manifest["splits"]["train"]["sha256"] = sha256(data / "splits/train.csv")
    manifest["splits"]["validation"]["sha256"] = sha256(data / "splits/validation.csv")
    write_json(data / "splits/manifest.json", manifest)
    encoder, cache, output = [tmp_path / name for name in ["encoder", "cache", "model"]]
    nli_statements.provision(provider(tmp_path), encoder)
    reserved, _, _ = reserved_cohort(tmp_path, data)

    def features(texts):
        assert not any("test-only" in text or "reserved-only" in text for text in texts)
        return np.asarray(
            [
                np.tile([p, (1 - p) / 2, (1 - p) / 2, p, (1 - p) / 2], 8)
                for p in [0.9 if "request secret" in text else 0.1 for text in texts]
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr(nli_cache, "runtime_versions", lambda: {"environment": "fixture"})
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "_load",
        lambda self: setattr(
            self, "_tokenizer", lambda texts, **kwargs: {"input_ids": [[0] * len(t) for t in texts]}
        ),
    )
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "_score_projected",
        lambda self, texts, lengths: features(texts),
    )
    nli_cache.prepare(data, encoder, cache, chunk_size=32)
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "embeddings",
        lambda *args: pytest.fail("Fitting recomputed cached features"),
    )
    actual_version = importlib.metadata.version
    monkeypatch.setattr(
        "message.train.importlib.metadata.version",
        lambda name: "fixture-version"
        if name in {"torch", "transformers", "huggingface-hub", "safetensors"}
        else actual_version(name),
    )
    monkeypatch.setattr(
        "message.train.subprocess.check_output",
        lambda args, **kwargs: "fixture-source\n" if args[1] == "rev-parse" else "",
    )
    fits = []
    original_fit = nli_statements.StatementNliFeatures.fit

    def feature_fit(self, texts, *args):
        fits.append(list(texts))
        return original_fit(self, texts, *args)

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "fit", feature_fit)
    if reject:
        actual_select = selection.select_threshold

        def refuse(*args, **kwargs):
            threshold, result = actual_select(*args, **kwargs)
            return threshold, {**result, "targets_met": False}

        monkeypatch.setattr(selection, "select_threshold", refuse)
    elif mode == "rows":
        # Exercise non-control publication deterministically on these synthetic perfect scores.
        actual_select = channel_stability.select
        selections = []

        def prefer_noncontrol(*args, **kwargs):
            threshold, result = actual_select(*args, **kwargs)
            if len(selections) < 4:
                result["worst_channel_f1"] = 0
            selections.append(result)
            return threshold, result

        monkeypatch.setattr(channel_stability, "select", prefer_noncontrol)
    result = train(
        data,
        output,
        "message-0.23.0"
        if row_balanced
        else "message-0.22.0"
        if stable
        else "message-0.21.0"
        if source_balanced
        else "message-0.20.0",
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
        nli_cache_dir=cache,
        reserved_cohorts=[reserved],
        fitting_device="cpu",
        nli_blend=mode == "blend",
        nli_source_balanced=mode == "source",
        nli_channel_stability=mode == "stability",
        nli_row_count_balanced=row_balanced,
    )
    assert result["test_evaluated"] is False and len(fits) == 1
    assert not (output / "metrics.json").exists()
    report_only = reject or mode == "control"
    report = json.loads(
        (output / ("selection.json" if report_only else "fitting.json")).read_text()
    )
    assert len(report["candidates"]) == 12
    assert {c["histogram_weight"] for c in report["candidates"]} == (
        {0.1} if source_balanced or row_balanced else {0.1, 0.25, 0.5}
    )
    protocol = (
        row_count_balance
        if row_balanced
        else channel_stability
        if stable
        else source_balance
        if source_balanced
        else nli_blend
    )
    assert report["experiment_protocol_sha256"] == sha256(protocol.POLICY_PATH)
    if source_balanced:
        assert {c["source_balance"]["power"] for c in report["candidates"]} == {0, 0.5, 1}
    if row_balanced:
        assert {c["row_count_balance"]["power"] for c in report["candidates"]} == {0, 0.5, 1}
        for candidate in report["candidates"]:
            row_count_balance.validate_evidence(candidate["row_count_balance"])
    if stable:
        assert all(c["channel_stability"]["targets_met"] for c in report["candidates"])
    if report_only:
        assert not (output / "pipeline.joblib").exists() and report["external_evaluated"] is False
        if mode == "control":
            assert result["status"] == "selected_control_not_advanced"
            assert report["selected_row_count_balance"]["power"] == 0
        else:
            assert result["status"] == "failed_development_targets"
        return
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures, "embeddings", lambda self, texts: features(texts)
    )
    model = MessageModel(output, allow_pending_internal=True)
    development = read_csv(data / "splits/validation.csv")
    scores = model.scores([r["text"] for r in development])
    expected = next(
        c["validation"]
        for c in report["candidates"]
        if c["feature_set"] == report["selected_feature_set"]
        and c["C"] == report["selected_C"]
        and c["class_weight"] == report["selected_class_weight"]
        and (not source_balanced or c["source_balance"] == report["source_balance"])
        and (not row_balanced or c["row_count_balance"] == report["row_count_balance"])
    )
    from message.evaluate import metrics

    assert (
        metrics([int(r["label"]) for r in development], scores, model.manifest["threshold"])
        == expected
    )
    with pytest.raises(ValueError, match="requires CPU scoring"):
        MessageModel(output, allow_pending_internal=True, device="cuda")
    manifest = result["manifest"]
    if row_balanced:
        assert manifest["row_count_balance"]["power"] > 0
        assert manifest["training_feature_cache"]["manifest_sha256"] == sha256(
            cache / "manifest.json"
        )
        for key in [
            "row_count_balance_code_sha256",
            "row_count_balance_sha256",
            "experiment_protocol_sha256",
        ]:
            altered = json.loads(json.dumps(manifest))
            altered[key] = "changed"
            write_json(output / "manifest.json", altered)
            with monkeypatch.context() as guard:
                guard.setattr("message.model.joblib.load", lambda *args: pytest.fail("Late guard"))
                with pytest.raises(ValueError, match="row-count balance protocol binding"):
                    MessageModel(output, allow_pending_internal=True)
        altered = json.loads(json.dumps(manifest))
        altered["row_count_balance"]["normalization_scale"] += 1
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr("message.model.joblib.load", lambda *args: pytest.fail("Late guard"))
            with pytest.raises(ValueError, match="fitted row-count"):
                MessageModel(output, allow_pending_internal=True)
        # Valid arithmetic and a matching digest still cannot authorize the control for inference.
        original_weights = [1.0] * len(training)
        control = row_count_balance.training_weights(training, original_weights, 0)[1]
        altered = json.loads(json.dumps(manifest))
        altered["row_count_balance"] = control
        altered["row_count_balance_sha256"] = row_count_balance.evidence_sha256(control)
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr("message.model.joblib.load", lambda *args: pytest.fail("Late guard"))
            with pytest.raises(ValueError, match="row-count balance protocol binding"):
                MessageModel(output, allow_pending_internal=True)
        changed = row_count_balance.training_weights(training, original_weights, 1)[1]
        altered["row_count_balance"] = changed
        altered["row_count_balance_sha256"] = row_count_balance.evidence_sha256(changed)
        write_json(output / "manifest.json", altered)
        with pytest.raises(ValueError, match="Fitted row-count balance evidence changed"):
            MessageModel(output, allow_pending_internal=True)
        write_json(output / "manifest.json", manifest)
        altered = json.loads(json.dumps(manifest))
        altered["training_feature_cache"]["dataset_sha256"] = "changed"
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr("message.model.joblib.load", lambda *args: pytest.fail("Late guard"))
            with pytest.raises(ValueError, match="row-count balance protocol binding"):
                MessageModel(output, allow_pending_internal=True)
        altered = json.loads(json.dumps(manifest))
        altered["training_feature_cache"]["manifest_sha256"] = "changed"
        write_json(output / "manifest.json", altered)
        with pytest.raises(ValueError, match="Fitted row-count input evidence changed"):
            MessageModel(output, allow_pending_internal=True)
        altered = json.loads(json.dumps(manifest))
        altered["channel_stability_policy_sha256"] = "changed"
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr("message.model.joblib.load", lambda *args: pytest.fail("Late guard"))
            with pytest.raises(ValueError, match="channel stability protocol binding"):
                MessageModel(output, allow_pending_internal=True)
        write_json(output / "manifest.json", manifest)
    if stable:
        altered = json.loads(json.dumps(manifest))
        altered["channel_stability"]["populations"]["email"]["precision_lower"] -= 0.001
        write_json(output / "manifest.json", altered)
        with pytest.raises(ValueError, match="Fitted channel stability evidence changed"):
            MessageModel(output, allow_pending_internal=True)
        altered = json.loads(json.dumps(manifest))
        altered["channel_stability_code_sha256"] = "changed"
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr(
                "message.model.joblib.load", lambda *args: pytest.fail("Guard ran after loading")
            )
            with pytest.raises(ValueError, match="channel stability protocol binding"):
                MessageModel(output, allow_pending_internal=True)
        write_json(output / "manifest.json", manifest)
    if source_balanced:
        altered = json.loads(json.dumps(manifest))
        altered["source_balance"]["power"] = 1 if manifest["source_balance"]["power"] == 0 else 0
        write_json(output / "manifest.json", altered)
        with pytest.raises(ValueError, match="Fitted source balance evidence changed"):
            MessageModel(output, allow_pending_internal=True)
        write_json(output / "manifest.json", manifest)
        altered = json.loads(json.dumps(manifest))
        altered["source_balance_code_sha256"] = "changed"
        write_json(output / "manifest.json", altered)
        with monkeypatch.context() as guard:
            guard.setattr(
                "message.model.joblib.load", lambda *args: pytest.fail("Guard ran after loading")
            )
            with pytest.raises(ValueError, match="source balance protocol binding"):
                MessageModel(output, allow_pending_internal=True)
        write_json(output / "manifest.json", manifest)
    original_histogram_weight = manifest["blend_parameters"]["histogram_weight"]
    manifest["blend_parameters"]["histogram_weight"] = 0.99
    write_json(output / "manifest.json", manifest)
    with pytest.raises(
        ValueError,
        match="row-count balance protocol binding"
        if row_balanced
        else "source balance protocol binding"
        if source_balanced
        else "parameters changed",
    ):
        MessageModel(output, allow_pending_internal=True)
    manifest["blend_parameters"]["histogram_weight"] = original_histogram_weight
    manifest["blend_classifier_sha256"] = "changed"
    write_json(output / "manifest.json", manifest)
    monkeypatch.setattr(
        "message.model.joblib.load",
        lambda *args: pytest.fail("Code guard ran after deserialization"),
    )
    with pytest.raises(ValueError, match="Incompatible blend classifier code"):
        MessageModel(output, allow_pending_internal=True)
