import hashlib
import json

import joblib
import pytest
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from url_explain.model import load_model
from url_explain.train import validation_threshold
from url_explain.urls import NORMALIZER_VERSION


def test_model_load_and_checksum(tmp_path, monkeypatch):
    urls = ["https://docs.example.invalid/", "https://verify.example.invalid/login"]
    pipeline = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5)), LogisticRegression())
    pipeline.fit(urls, [0, 1])
    artifact = tmp_path / "model.joblib"
    joblib.dump(pipeline, artifact)
    metadata = {
        "normalizer_version": NORMALIZER_VERSION, "scikit_learn_version": sklearn.__version__,
        "positive_class": 1, "threshold": 0.5, "model_version": "fixture",
        "model_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    model = load_model(tmp_path)
    assert model.score(urls[0]) < model.threshold <= model.score(urls[1])
    artifact.write_bytes(b"invalid checksum")

    def unexpected_deserialization(*args, **kwargs):
        pytest.fail("Corrupt model reached deserialization")

    monkeypatch.setattr(joblib, "load", unexpected_deserialization)
    with pytest.raises(ValueError, match="checksum"):
        load_model(tmp_path)


def test_validation_cutoff_prefers_precision_on_f1_tie():
    # Threshold .1 gives precision .5 and recall 1. Threshold .8 gives
    # precision 1 and recall .5. Both have F1 of 2/3.
    assert validation_threshold([1, 0, 0, 1], [0.1, 0.3, 0.5, 0.8]) == 0.8
