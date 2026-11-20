"""Regression checks for the offline URLBERT architecture and cutoff contracts."""

import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pytest
from scipy.sparse import hstack

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from url_explain.compare_host_path import evaluate, slices
from url_explain.compare_url_components import hosts, paths
from url_explain.compare_urlbert import MODEL_FILES, FrozenEncoder
from url_explain.compare_urlbert_channels import routed_features
from url_explain.data import sha256
from url_explain.experiment_warn_only import threshold_for
from url_explain.urls import normalize_url

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "url_explain/reports"


def test_hostname_path_features_and_route_boundary():
    links = [
        "https://example.test", "https://example.test/?x=1",
        "https://example.test/a?secret=1", "https://example.test/%2F",
    ]
    assert hosts(links) == ["example.test"] * 4
    assert paths(links) == ["/", "/", "/a", "/%2F"]
    embeddings = np.arange(1, 9, dtype=np.float32).reshape(4, 2)
    routed = routed_features(embeddings, links)
    np.testing.assert_array_equal(routed[:, :2], embeddings)
    np.testing.assert_array_equal(routed[:, 2:4], embeddings * [[1], [1], [0], [0]])
    np.testing.assert_array_equal(routed[:, 4:6], embeddings * [[0], [0], [1], [1]])
    np.testing.assert_array_equal(routed[:, -1], [0, 0, 1, 1])


def test_cutoffs_are_inclusive_and_route_specific():
    rows = [
        ("https://a.test/", 0, "a.test", "synthetic"),
        ("https://b.test/", 1, "b.test", "synthetic"),
        ("https://c.test/x", 0, "c.test", "synthetic"),
        ("https://d.test/x", 1, "d.test", "synthetic"),
    ]
    probabilities = np.array([0.5, 0.8, 0.5, 0.8])
    masks = slices(rows)
    same = evaluate(rows, probabilities, 0.5, masks)
    assert same == evaluate(rows, probabilities, np.full(4, 0.5), masks)
    assert same["all"]["false_warnings"] == 2
    routed = evaluate(rows, probabilities, np.where(masks["deep"], 0.9, 0.8), masks)
    assert routed["root"]["detected_phishing"] == 1
    assert routed["deep"]["detected_phishing"] == 0
    assert routed["all"]["recall"] == 0.5
    assert routed["all"]["false_warning_rate"] == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cutoff_honors_ties_and_worst_source(dtype):
    groups = {
        "one": (np.array([0.6, 0.9, 0.9, 0.95], dtype=dtype), np.array([0, 0, 0, 1])),
        "two": (np.array([0.1, 0.2, 0.99], dtype=dtype), np.array([0, 0, 1])),
    }
    cutoff = threshold_for(groups, 1 / 3)
    assert cutoff > float(groups["one"][0][1])
    for scores, labels in groups.values():
        benign = scores[labels == 0]
        assert int((benign >= cutoff).sum()) <= int(len(benign) / 3)


def test_urlphish_deduplicates_and_rejects_conflicting_or_reserved_domains(tmp_path):
    pytest.importorskip("pyarrow")
    from url_explain.benchmark_urlphish import load_cohort

    archive = tmp_path / "cohort.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(
            "release/Dataset.csv",
            "url,label\nhttp://keep.example.com,0\nhttps://keep.example.com/,0\n"
            "http://conflict.example.org,0\nhttps://conflict.example.org/,1\n"
            "https://a.reserved.net/example,1\nhttps://unique.example.edu/path,1\n"
            "invalid,1\n",
        )
    rows, audit = load_cohort(archive, {"reserved.net"})
    assert [(label, domain) for _, label, domain, _ in rows] == [(0, "example.com"), (1, "example.edu")]
    assert audit["0"]["duplicates"] == 1
    assert audit["0"]["conflicting"] == audit["1"]["conflicting"] == 1
    assert audit["1"]["previous_domain"] == audit["1"]["invalid"] == 1


def test_frozen_artifacts_and_tensor_inference():
    checkpoint = ARTIFACTS / "urlbert-tiny-v6"
    if not (checkpoint / "model.safetensors").is_file():
        pytest.skip("Local URLBERT benchmark artifacts are required")
    original = json.loads((REPORTS / "urlbert-comparison.json").read_text(encoding="utf-8"))
    hashes = {name: sha256(checkpoint / name) for name in MODEL_FILES}
    assert hashes == original["checkpoint_sha256"]
    torch.set_num_threads(4)
    encoder = FrozenEncoder(checkpoint, batch_size=8)
    assert not encoder.model.training
    long_url = "https://example.test/" + "a" * (2048 - len("https://example.test/"))
    links = [normalize_url(link) for link in (
        "https://EXAMPLE.test/?a=1#fragment", "https://bücher.test/path",
        "http://[2001:db8::1]/a", long_url,
    )]
    embedding = encoder.embed(links)
    np.testing.assert_array_equal(embedding, encoder.embed(links))
    np.testing.assert_allclose(embedding, encoder.embed(links[::-1])[::-1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(embedding[:1], encoder.embed(links[:1]), rtol=1e-5, atol=1e-5)
    for tag, name in (("channels", "channel"), ("routed", "routed")):
        artifact = ARTIFACTS / "host-path-comparison" / f"urlbert_{tag}.joblib"
        report = json.loads((REPORTS / f"urlbert-{name}-comparison.json").read_text(encoding="utf-8"))
        assert sha256(artifact) == report["model_sha256"]
        saved = joblib.load(artifact)
        assert saved["checkpoint_sha256"] == hashes
        assert saved["threshold"] == report["threshold"]
        assert list(saved["head"].classes_) == [0, 1]
        is_routed = saved.get("routed", False)
        assert is_routed == (tag == "routed")
        semantic = saved["scaler"].transform(embedding)
        features = (routed_features(semantic, links) if is_routed else
                    hstack((semantic, saved["lexical"].transform(links)), format="csr"))
        scores = saved["head"].predict_proba(features)[:, 1]
        assert np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
        if is_routed:
            width = embedding.shape[1]
            route_weights = saved["head"].coef_[0, width:3 * width].reshape(2, width)
            assert np.all(np.linalg.norm(route_weights, axis=1) > 0)
