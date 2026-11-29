"""Load only a trusted, version-matched artifact from the configured directory."""

import hashlib
import hmac
import io
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .urls import NORMALIZER_VERSION


@dataclass(frozen=True)
class URLModel:
    pipeline: Pipeline
    version: str
    threshold: float

    def score(self, normalized):
        return float(self.pipeline.predict_proba([normalized])[0, 1])


def load_model(directory):
    directory = Path(directory)
    if (directory / "MLmodel").is_file():
        from .c8_serving import load_c8

        return load_c8(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") == "urlbert-host-path":
        from .hybrid_serving import load_hybrid

        return load_hybrid(directory, manifest)
    if (
        manifest["normalizer_version"] != NORMALIZER_VERSION
        or manifest["scikit_learn_version"] != sklearn.__version__
        or manifest["positive_class"] != 1
        or not isinstance(manifest["model_version"], str)
        or not manifest["model_version"]
        or not 0 < manifest["threshold"] < 1
    ):
        raise ValueError("Incompatible URL model manifest")
    payload = (directory / "model.joblib").read_bytes()
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), manifest["model_sha256"]):
        raise ValueError("Model checksum mismatch")
    pipeline = joblib.load(io.BytesIO(payload))
    if not isinstance(pipeline, Pipeline) or list(pipeline.classes_) != [0, 1]:
        raise ValueError("Unexpected classifier artifact")
    check_is_fitted(pipeline)
    model = URLModel(pipeline, manifest["model_version"], manifest["threshold"])
    if not 0 <= model.score("https://example.invalid/") <= 1:
        raise ValueError("Invalid model score")
    return model
