"""Serve the frozen hostname and path hybrid with its benchmark feature order."""

import hashlib
import io
from dataclasses import dataclass
from importlib.metadata import version

import joblib
import torch
from scipy.sparse import hstack
from sklearn.utils.validation import check_is_fitted

from .compare_urlbert import MODEL_FILES, FrozenEncoder
from .urls import NORMALIZER_VERSION

RUNTIME_PACKAGES = {
    "scikit-learn", "torch", "transformers", "tokenizers", "safetensors", "numpy", "scipy", "joblib",
}


@dataclass(frozen=True)
class FrozenHybrid:
    encoder: FrozenEncoder
    scaler: object
    lexical: object
    head: object
    version: str
    threshold: float

    def score(self, normalized):
        urls = [normalized]
        embedding = self.scaler.transform(self.encoder.embed(urls))
        features = hstack((embedding, self.lexical.transform(urls)), format="csr")
        probability = float(self.head.predict_proba(features)[0, 1])
        if not 0 <= probability <= 1:
            raise ValueError("Invalid hybrid phishing score")
        return probability


def checked_path(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Hybrid artifact path is outside the model directory")
    return path


def load_hybrid(directory, manifest):
    directory = directory.resolve()
    runtime = manifest.get("runtime", {})
    threshold = manifest.get("threshold")
    model_version = manifest.get("model_version")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("normalizer_version") != NORMALIZER_VERSION
        or manifest.get("positive_class") != 1
        or not isinstance(model_version, str) or not model_version
        or type(threshold) not in (int, float) or not 0 < threshold < 1
        or set(runtime) != RUNTIME_PACKAGES
        or any(version(package) != expected for package, expected in runtime.items())
    ):
        raise ValueError("Incompatible hybrid manifest or inference runtime")

    encoder_dir = checked_path(directory, manifest["encoder_directory"])
    hashes = manifest["checkpoint_sha256"]
    if set(hashes) != set(MODEL_FILES) or {path.name for path in encoder_dir.iterdir()} != set(MODEL_FILES):
        raise ValueError("Invalid hybrid encoder file list")
    for name, expected_hash in hashes.items():
        path = checked_path(directory, encoder_dir / name)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Hybrid encoder checksum mismatch: {name}")

    payload = checked_path(directory, manifest["bundle"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["model_sha256"]:
        raise ValueError("Hybrid bundle checksum mismatch")
    saved = joblib.load(io.BytesIO(payload))
    head = saved["head"]
    if (
        saved.get("routed", False) or saved["checkpoint_sha256"] != hashes
        or saved["threshold"] != threshold or list(head.classes_) != [0, 1]
    ):
        raise ValueError("Hybrid bundle does not match the manifest")
    for fitted in (head, saved["scaler"], saved["lexical"]):
        check_is_fitted(fitted)
    torch.set_num_threads(4)
    model = FrozenHybrid(
        FrozenEncoder(encoder_dir, batch_size=1),
        saved["scaler"], saved["lexical"], head, model_version, threshold,
    )
    model.score("https://example.invalid/")
    return model
