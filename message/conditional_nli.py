"""Version-bound lexical and frozen-NLI interaction classifier for .25."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

VERSION = "message-0.25.0"
EXPERIMENT = "conditional_lexical_nli_interactions"
FAMILY = "lexical_nli_conditional_linear"
POLICY_PATH = Path(__file__).with_name("conditional_nli_policy.json")
POLICY_SHA256 = "448e9083ba374a2620c64388997d637b02f5a52eafa84b72c8a2b813d944be43"
THREAT = (0, 5, 10, 15)
ROUTINE = (20, 25, 30, 35)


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
        raise ValueError("Conditional NLI committed protocol changed")
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy["model_version"] != VERSION
        or policy["experiment"] != EXPERIMENT
        or policy["representation"]["threat_mean_entailment_indices"] != list(THREAT)
        or policy["representation"]["routine_mean_entailment_indices"] != list(ROUTINE)
        or policy["representation"]["feature_order"] != ["L", "3*NLI", "L*(2*t-1)", "L*(2*r-1)"]
        or policy["budget"]["configurations"] != 1
        or policy["budget"]["linear_fits"] != 1
    ):
        raise ValueError("Conditional NLI fixed protocol mismatch")
    for name, expected in policy["frozen_code"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError("Conditional NLI frozen code changed: " + name)
    return policy


def interaction_matrix(values):
    """The input is original sparse L followed by the original 3*NLI block."""
    values = sparse.csr_matrix(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] <= 40 or not np.isfinite(values.data).all():
        raise ValueError("Expected lexical columns followed by forty finite NLI columns")
    lexical = values[:, :-40]
    scaled = values[:, -40:].toarray()
    nli = scaled / 3.0
    if (
        not np.isfinite(nli).all()
        or (nli < 0).any()
        or (nli > 1).any()
        or not np.allclose(nli.reshape(-1, 8, 5)[:, :, :3].sum(-1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid frozen NLI probabilities")
    threat = nli[:, THREAT].max(axis=1)
    routine = nli[:, ROUTINE].max(axis=1)
    if not np.isfinite(threat).all() or not np.isfinite(routine).all():
        raise ValueError("Invalid frozen NLI summaries")
    result = sparse.hstack(
        [
            lexical,
            values[:, -40:],
            lexical.multiply((2 * threat - 1)[:, None]),
            lexical.multiply((2 * routine - 1)[:, None]),
        ],
        format="csr",
    )
    return result


class ConditionalNliClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=4.0, class_weight=None):
        self.C = C
        self.class_weight = class_weight

    def configuration(self):
        if self.C != 4.0 or self.class_weight is not None:
            raise ValueError("Use the single committed conditional NLI configuration")
        return {"C": 4.0, "class_weight": None, "max_iter": 1000, "random_state": 42}

    def fit(self, values, labels, sample_weight=None):
        configuration = self.configuration()
        original = sparse.csr_matrix(values)
        labels = np.asarray(labels)
        weights = np.ones(original.shape[0]) if sample_weight is None else np.asarray(sample_weight)
        if (
            labels.shape != (original.shape[0],)
            or set(labels.tolist()) != {0, 1}
            or weights.shape != labels.shape
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("Invalid conditional NLI labels or confidence weights")
        interactions = interaction_matrix(original)
        self.linear_ = LogisticRegression(**configuration).fit(
            interactions, labels, sample_weight=weights
        )
        self.classes_ = self.linear_.classes_
        self.n_features_in_ = original.shape[1]
        self.interaction_features_ = interactions.shape[1]
        self.fit_evidence_ = {
            "original_rows": len(labels),
            "original_class_counts": [int((labels == value).sum()) for value in (0, 1)],
            "original_total_weight": float(weights.sum()),
            "original_weight_sha256": hashlib.sha256(
                np.asarray(weights, dtype="<f8").tobytes()
            ).hexdigest(),
            "original_features": self.n_features_in_,
            "interaction_features": self.interaction_features_,
        }
        return self

    def predict_proba(self, values):
        check_is_fitted(self, ["linear_", "n_features_in_"])
        values = sparse.csr_matrix(values)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Conditional NLI feature dimensions changed")
        return self.linear_.predict_proba(interaction_matrix(values))

    def predict(self, values):
        return self.classes_[np.argmax(self.predict_proba(values), axis=1)]


def code_bindings():
    return {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "conditional_nli.py",
            "conditional_nli_train.py",
            "multiview_train.py",
            "model.py",
            "train.py",
        )
    }


def validate_manifest(manifest, device):
    """Reject a foreign or altered artifact before joblib deserialization."""
    policy = load_policy()
    snapshot = policy["input_snapshot"]
    evidence = manifest.get("fit_evidence", {})
    selection = manifest.get("channel_stability", {})
    worst = manifest.get("worst_channel_f1", -1)
    if (
        device != "cpu"
        or manifest.get("model_version") != VERSION
        or manifest.get("classifier_family") != FAMILY
        or manifest.get("training_objective_experiment") != EXPERIMENT
        or manifest.get("experiment_protocol_sha256") != POLICY_SHA256
        or manifest.get("conditional_code") != code_bindings()
        or manifest.get("frozen_code") != policy["frozen_code"]
        or manifest.get("input_snapshot") != snapshot
        or manifest.get("input_snapshot_sha256") != canonical_sha256(snapshot)
        or manifest.get("dataset_sha256") != snapshot["dataset_sha256"]
        or manifest.get("split_manifest_sha256") != snapshot["split_manifest_sha256"]
        or manifest.get("lock_sha256") != policy["dependency_lock"]["sha256"]
        or manifest.get("conditional_parameters") != ConditionalNliClassifier().configuration()
        or manifest.get("fitting_device") != "cpu"
        or selection.get("targets_met") is not True
        or manifest.get("development_targets_met") is not True
        or not isinstance(worst, (int, float))
        or not np.isfinite(worst)
        or not (
            policy["motivation"]["development_control"]["fixed_control_worst_channel_f1"]
            < worst
            <= 1
        )
        or evidence.get("original_rows") != snapshot["populations"]["train"]["rows"]
        or evidence.get("original_class_counts") != [49581, 7775]
        or evidence.get("original_total_weight") != snapshot["original_total_weight"]
        or not isinstance(evidence.get("original_weight_sha256"), str)
        or len(evidence.get("original_weight_sha256", "")) != 64
        or evidence.get("original_features", 0) <= 40
        or evidence.get("interaction_features") != 3 * evidence.get("original_features", 0) - 80
        or manifest.get("fit_evidence_sha256") != canonical_sha256(evidence)
    ):
        raise ValueError("Incompatible conditional NLI CPU protocol or fitted evidence")


def validate_fitted(pipeline, manifest):
    from message.nli_statements import StatementNliFeatures

    classifier = pipeline.named_steps["classifier"]
    features = pipeline.named_steps.get("tfidf")
    if (
        type(classifier) is not ConditionalNliClassifier
        or type(features) is not StatementNliFeatures
        or features.lexical is not True
        or classifier.configuration() != manifest["conditional_parameters"]
        or classifier.fit_evidence_ != manifest["fit_evidence"]
        or classifier.input_snapshot_ != manifest["input_snapshot"]
        or classifier.channel_stability_ != manifest["channel_stability"]
        or type(classifier.linear_) is not LogisticRegression
        or classifier.n_features_in_ != manifest["fit_evidence"]["original_features"]
        or classifier.linear_.n_features_in_ != manifest["fit_evidence"]["interaction_features"]
        or any(
            classifier.linear_.get_params()[key] != value
            for key, value in manifest["conditional_parameters"].items()
        )
        or list(classifier.classes_) != [0, 1]
        or list(classifier.linear_.classes_) != [0, 1]
    ):
        raise ValueError("Fitted conditional NLI classifier or provenance changed")
