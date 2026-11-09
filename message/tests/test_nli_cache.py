import importlib.metadata
import json

import numpy as np
import pytest

from message import nli_cache, nli_statements
from message.data import read_csv, write_csv, write_json
from message.intent_features import contact_independent_text
from message.model import sha256
from message.tests.test_nli_features import research_data
from message.tests.test_nli_statements import provider
from message.train import train


@pytest.fixture(autouse=True)
def declared_fixture_environment(monkeypatch):
    monkeypatch.setattr(nli_cache, "runtime_versions", lambda: {"environment": "fixture"})


def setup_cache(tmp_path, monkeypatch):
    data = research_data(tmp_path / "data")
    manifest = json.loads((data / "splits/manifest.json").read_text())
    original = read_csv(data / "splits/train.csv")
    rows = []
    for i in range(66):
        row = dict(original[i % len(original)])
        row.update(message_id=f"row{i}", group_id=f"row{i}", text="a" * (67 - i))
        rows.append(row)
    rows.append({**rows[0], "message_id": "duplicate", "group_id": "duplicate"})
    write_csv(data / "splits/train.csv", rows)
    all_rows = rows + read_csv(data / "splits/validation.csv") + read_csv(data / "splits/test.csv")
    write_csv(data / "processed/messages.csv", all_rows)
    manifest["dataset_sha256"] = sha256(data / "processed/messages.csv")
    manifest["splits"]["train"]["sha256"] = sha256(data / "splits/train.csv")
    write_json(data / "splits/manifest.json", manifest)
    encoder = tmp_path / "statements"
    nli_statements.provision(provider(tmp_path), encoder)
    calls = []

    def load(self):
        self._tokenizer = lambda texts, **kwargs: {
            "input_ids": [list(range(len(text))) for text in texts]
        }

    def score(self, texts, lengths):
        assert not any("test-only" in text for text in texts)
        calls.append((texts, lengths))
        return np.asarray([feature(text) for text in texts], dtype=np.float32)

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_load", load)
    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_score_projected", score)
    return data, encoder, tmp_path / "cache", rows, calls


def feature(text):
    probability = len(text) / 1000
    return np.tile([probability, 0.5, 0.5 - probability, probability, 0.5 - probability], 8)


def test_cache_preserves_sorted_batches_original_rows_and_duplicate_weights(tmp_path, monkeypatch):
    data, encoder, output, rows, calls = setup_cache(tmp_path, monkeypatch)
    state = nli_cache.prepare(data, encoder, output, chunk_size=32)
    arrays, info = nli_cache.load(output, data, encoder)
    np.testing.assert_array_equal(
        arrays["train"],
        np.asarray([feature(contact_independent_text(row["text"])) for row in rows], np.float32),
    )
    assert [len(texts) for texts, _ in calls[:3]] == [32, 32, 2]
    assert [length for _, lengths in calls[:3] for length in lengths] == list(range(2, 68))
    assert set(arrays) == {"train", "validation", "weak"}
    assert state["status"] == "complete" and "test" not in state["populations"]
    assert info["manifest_sha256"] == sha256(output / "manifest.json")
    previous_calls = len(calls)
    nli_cache.prepare(data, encoder, output, chunk_size=32)
    assert len(calls) == previous_calls


def test_interrupted_cache_resumes_without_recomputing_completed_shards(tmp_path, monkeypatch):
    data, encoder, output, _, calls = setup_cache(tmp_path, monkeypatch)
    original = nli_statements.StatementNliFeatures._score_projected

    def interrupted(self, texts, lengths):
        if calls:
            raise RuntimeError("simulated runtime termination")
        return original(self, texts, lengths)

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_score_projected", interrupted)
    with pytest.raises(RuntimeError, match="termination"):
        nli_cache.prepare(data, encoder, output, chunk_size=32)
    first = sha256(output / "train/00000000.npy")
    with pytest.raises(ValueError, match="Incomplete"):
        nli_cache.load(output, data, encoder)
    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_score_projected", original)
    state = nli_cache.prepare(data, encoder, output, chunk_size=32)
    assert state["status"] == "complete"
    assert len(calls[1][0]) == 32 and len(calls[2][0]) == 2
    assert sha256(output / "train/00000000.npy") == first


def test_resuming_rejects_changed_shard_or_dependency_environment(tmp_path, monkeypatch):
    data, encoder, output, _, calls = setup_cache(tmp_path, monkeypatch)
    original = nli_statements.StatementNliFeatures._score_projected

    def interrupted(self, texts, lengths):
        if calls:
            raise RuntimeError("interrupted")
        return original(self, texts, lengths)

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_score_projected", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        nli_cache.prepare(data, encoder, output, chunk_size=32)
    monkeypatch.setattr(nli_cache, "runtime_versions", lambda: {"environment": "changed"})
    with pytest.raises(ValueError, match="protocol changed"):
        nli_cache.prepare(data, encoder, output, chunk_size=32)
    monkeypatch.setattr(nli_cache, "runtime_versions", lambda: {"environment": "fixture"})
    (output / "train/00000000.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="shard changed"):
        nli_cache.prepare(data, encoder, output, chunk_size=32)


def test_changed_shard_and_input_protocol_are_rejected(tmp_path, monkeypatch):
    data, encoder, output, _, _ = setup_cache(tmp_path, monkeypatch)
    nli_cache.prepare(data, encoder, output, chunk_size=32)
    with pytest.raises(ValueError, match="changed"):
        nli_cache.prepare(data, encoder, output, chunk_size=64)
    path = output / "train.npy"
    values = np.load(path, allow_pickle=False)
    values[0, 0] = np.nan
    nli_cache.write_array(path, values)
    with pytest.raises(ValueError, match="matrix changed"):
        nli_cache.load(output, data, encoder)
    state = json.loads((output / "manifest.json").read_text())
    state["populations"]["train"]["matrix_sha256"] = sha256(path)
    nli_cache.write_state(output / "manifest.json", state)
    with pytest.raises(ValueError, match="Invalid cached"):
        nli_cache.load(output, data, encoder)
    (data / "splits/train.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        nli_cache.load(output, data, encoder)


def test_preparation_preserves_unversioned_files_and_rejects_unaligned_chunks(
    tmp_path, monkeypatch
):
    data, encoder, output, _, _ = setup_cache(tmp_path, monkeypatch)
    output.mkdir()
    (output / "existing.txt").write_text("preserve")
    with pytest.raises(ValueError, match="unversioned"):
        nli_cache.prepare(data, encoder, output)
    with pytest.raises(ValueError, match="aligned"):
        nli_cache.prepare(data, encoder, output, chunk_size=33)
    assert (output / "existing.txt").read_text() == "preserve"


def test_cached_and_uncached_classifier_selection_agree_without_test_scoring(tmp_path, monkeypatch):
    data = research_data(tmp_path / "data")
    encoder, cache = tmp_path / "statements", tmp_path / "cache"
    nli_statements.provision(provider(tmp_path), encoder)

    def features(texts):
        assert not any("test-only" in text for text in texts)
        values = []
        for text in texts:
            probability = 0.9 if "request secret" in text else 0.1
            other = (1 - probability) / 2
            values.append(np.tile([probability, other, other, probability, other], 8))
        return np.asarray(values, dtype=np.float32)

    def load(self):
        self._tokenizer = lambda texts, **kwargs: {"input_ids": [[0] * len(t) for t in texts]}

    monkeypatch.setattr(nli_statements.StatementNliFeatures, "_load", load)
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "_score_projected",
        lambda self, texts, lengths: features(texts),
    )
    nli_cache.prepare(data, encoder, cache, chunk_size=32)
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures, "embeddings", lambda self, texts: features(texts)
    )
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        "message.train.importlib.metadata.version",
        lambda name: "fixture-version"
        if name in {"torch", "transformers", "huggingface-hub", "safetensors"}
        else real_version(name),
    )
    monkeypatch.setattr(
        "message.train.subprocess.check_output",
        lambda args, **kwargs: "fixture-source\n" if args[1] == "rev-parse" else "",
    )
    arguments = dict(
        broader=True,
        contact_independent=True,
        defer_evaluation=True,
        nli_encoder=encoder,
        fitting_device="cpu",
    )
    plain = train(data, tmp_path / "plain", "message-fixture", **arguments)
    monkeypatch.setattr(
        nli_statements.StatementNliFeatures,
        "embeddings",
        lambda *args: pytest.fail("Cached fitting recomputed encoder features"),
    )
    cached = train(data, tmp_path / "cached", "message-fixture", nli_cache_dir=cache, **arguments)
    assert plain["test_evaluated"] is cached["test_evaluated"] is False
    plain_report = json.loads((tmp_path / "plain/fitting.json").read_text())
    cache_report = json.loads((tmp_path / "cached/fitting.json").read_text())
    assert plain_report["candidates"] == cache_report["candidates"]
    assert plain["manifest"]["threshold"] == cached["manifest"]["threshold"]
    assert cache_report["training_feature_cache"]["manifest_sha256"] == sha256(
        cache / "manifest.json"
    )
