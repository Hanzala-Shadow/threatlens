"""Version-bound lexical-masked training objective; full-view CPU inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from message.nli_blend import TREE_PARAMETERS, NliBlendClassifier
from message.nli_histogram import NliHistogramClassifier

VERSION = "message-0.24.0"
EXPERIMENT = "lexical_masked_multiview_loss"
FAMILY = "lexical_nli_multiview_blend"
POLICY_PATH = Path(__file__).with_name("multiview_policy.json")
POLICY_SHA256 = "57468f52f02be893a594c323fb9bbc7c2f8701bbb4b82fa638bf2d08cac0f4be"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_policy():
    if digest(POLICY_PATH) != POLICY_SHA256:
        raise ValueError("Multiview committed protocol changed")
    policy = json.loads(POLICY_PATH.read_text())
    for name, expected in policy["frozen_code"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError("Multiview frozen code changed: " + name)
    return policy


def configurations(policy):
    return [
        (ratio, C, weight)
        for ratio in policy["masked_view_ratio"]
        for C in policy["linear_C"]
        for weight in policy["class_weight"]
    ]


def training_views(values, labels, weights, ratio):
    """Preserve each row's confidence mass; never mutate original feature values."""
    values, _ = NliBlendClassifier._matrix(values)
    labels, weights = np.asarray(labels), np.asarray(weights, dtype=float)
    if (
        ratio not in (0.0, 0.25, 1.0)
        or labels.shape != (values.shape[0],)
        or set(labels.tolist()) != {0, 1}
        or weights.shape != labels.shape
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid multiview training rows, labels or confidence weights")
    full = weights / (1 + ratio)
    masked = ratio * weights / (1 + ratio)
    evidence = {
        "masked_view_ratio": ratio,
        "original_rows": len(labels),
        "linear_rows": len(labels) * (2 if ratio else 1),
        "histogram_rows": len(labels),
        "original_total_weight": float(weights.sum()),
        "full_total_weight": float(full.sum()),
        "masked_total_weight": float(masked.sum()),
        "original_weight_sha256": hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest(),
        "original_class_counts": [int((labels == i).sum()) for i in (0, 1)],
    }
    if not ratio:
        return values, labels, weights, evidence
    masked_values = sparse.hstack(
        [sparse.csr_matrix((len(labels), values.shape[1] - 40)), values[:, -40:]], format="csr"
    )
    return (
        sparse.vstack([values, masked_values], format="csr"),
        np.tile(labels, 2),
        np.r_[full, masked],
        evidence,
    )


class MultiviewClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=4.0, masked_view_ratio=0.25, class_weight=None):
        self.C = C
        self.masked_view_ratio = masked_view_ratio
        self.class_weight = class_weight

    def configuration(self):
        if self.masked_view_ratio not in (0.0, 0.25, 1.0):
            raise ValueError("Choose multiview ratio from the committed grid")
        return {
            **NliBlendClassifier(self.C, 0.1, self.class_weight).configuration(),
            "masked_view_ratio": self.masked_view_ratio,
        }

    def fit(self, values, labels, sample_weight=None):
        parameters = self.configuration()
        values, nli = NliBlendClassifier._matrix(values)
        weights = np.ones(values.shape[0]) if sample_weight is None else sample_weight
        augmented, repeated, divided, self.view_evidence_ = training_views(
            values, labels, weights, self.masked_view_ratio
        )
        self.linear_ = LogisticRegression(**parameters["linear"]).fit(
            augmented, repeated, sample_weight=divided
        )
        self.histogram_ = NliHistogramClassifier(
            **TREE_PARAMETERS, class_weight=self.class_weight
        ).fit(nli, labels, sample_weight=weights)
        if not np.array_equal(self.linear_.classes_, self.histogram_.classes_):
            raise ValueError("Multiview component classes differ")
        self.classes_ = self.linear_.classes_
        self.n_features_in_ = values.shape[1]
        return self

    def predict_proba(self, values):
        check_is_fitted(self, ["linear_", "histogram_"])
        values, nli = NliBlendClassifier._matrix(values)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Multiview feature dimensions changed")
        return 0.9 * self.linear_.predict_proba(values) + 0.1 * self.histogram_.predict_proba(nli)

    def predict(self, values):
        return self.classes_[np.argmax(self.predict_proba(values), axis=1)]


def code_bindings():
    return {
        name: digest(Path(__file__).with_name(name))
        for name in ("multiview.py", "multiview_train.py", "model.py", "train.py")
    }


def validate_manifest(manifest, device):
    """Validate version/configuration/input bindings before any pickle is loaded."""
    policy = load_policy()
    parameters = manifest.get("multiview_parameters", {})
    linear = parameters.get("linear", {})
    expected = MultiviewClassifier(
        linear.get("C"), parameters.get("masked_view_ratio"), linear.get("class_weight")
    ).configuration()
    evidence = manifest.get("view_evidence", {})
    ratio = parameters.get("masked_view_ratio")
    counts = evidence.get("original_class_counts", [])
    snapshot = policy["input_snapshot"]
    if (
        device != "cpu"
        or manifest.get("model_version") != VERSION
        or manifest.get("classifier_family") != FAMILY
        or manifest.get("training_objective_experiment") != EXPERIMENT
        or manifest.get("experiment_protocol_sha256") != POLICY_SHA256
        or manifest.get("multiview_code") != code_bindings()
        or manifest.get("input_snapshot") != snapshot
        or manifest.get("input_snapshot_sha256") != canonical_sha256(snapshot)
        or manifest.get("dataset_sha256") != snapshot["dataset_sha256"]
        or manifest.get("split_manifest_sha256") != snapshot["split_manifest_sha256"]
        or manifest.get("lock_sha256") != policy["dependency_lock"]["sha256"]
        or parameters != expected
        or ratio not in (0.25, 1.0)
        or manifest.get("fitting_device") != "cpu"
        or manifest.get("channel_stability", {}).get("targets_met") is not True
        or manifest.get("development_targets_met") is not True
        or manifest.get("training_weight_experiment")
        or evidence.get("original_rows") != snapshot["populations"]["train"]["rows"]
        or evidence.get("linear_rows") != 2 * evidence.get("original_rows", 0)
        or evidence.get("histogram_rows") != evidence.get("original_rows")
        or evidence.get("masked_view_ratio") != ratio
        or len(counts) != 2
        or counts != [49581, 7775]
        or evidence.get("original_total_weight") != snapshot["original_total_weight"]
        or not isinstance(evidence.get("original_weight_sha256"), str)
        or len(evidence.get("original_weight_sha256", "")) != 64
        or not np.isclose(evidence.get("full_total_weight", -1), 44383.5 / (1 + ratio))
        or not np.isclose(evidence.get("masked_total_weight", -1), ratio * 44383.5 / (1 + ratio))
        or manifest.get("view_evidence_sha256") != canonical_sha256(evidence)
    ):
        raise ValueError("Incompatible multiview CPU protocol, inputs or fitted view evidence")
    for name, expected_hash in policy["frozen_code"].items():
        if manifest.get("frozen_code", {}).get(name) != expected_hash:
            raise ValueError("Missing multiview frozen code binding")


def validate_fitted(pipeline, manifest):
    from message.nli_statements import StatementNliFeatures

    classifier = pipeline.named_steps["classifier"]
    features = pipeline.named_steps.get("tfidf")
    if (
        type(classifier) is not MultiviewClassifier
        or type(features) is not StatementNliFeatures
        or features.lexical is not True
        or classifier.configuration() != manifest["multiview_parameters"]
        or getattr(classifier, "view_evidence_", None) != manifest["view_evidence"]
        or getattr(classifier, "input_snapshot_", None) != manifest["input_snapshot"]
        or getattr(classifier, "channel_stability_", None) != manifest["channel_stability"]
        or type(classifier.linear_) is not LogisticRegression
        or any(
            classifier.linear_.get_params().get(key) != value
            for key, value in manifest["multiview_parameters"]["linear"].items()
        )
        or type(classifier.histogram_) is not NliHistogramClassifier
        or classifier.histogram_.configuration() != manifest["multiview_parameters"]["histogram"]
        or list(classifier.classes_) != [0, 1]
        or list(classifier.linear_.classes_) != [0, 1]
        or list(classifier.histogram_.classes_) != [0, 1]
    ):
        raise ValueError("Fitted multiview classifier or provenance changed")
