"""CPU histogram classifiers for the unchanged forty NLI relation features."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.validation import check_is_fitted

POLICY_PATH = Path(__file__).with_name("nli_histogram_policy.json")
FIXED_PARAMETERS = {
    "learning_rate": 0.1,
    "max_iter": 200,
    "min_samples_leaf": 30,
    "max_bins": 63,
    "early_stopping": False,
    "random_state": 43,
}


def load_policy(version):
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy["model_version"] != version
        or policy["fixed_parameters"] != FIXED_PARAMETERS
        or policy["max_depth"] != [2, 3, 4]
        or policy["l2_regularization"] != [1.0, 10.0]
        or policy["class_weight"] != [None, "balanced"]
        or policy["feature_columns"] != 40
        or policy["candidate_count"] != 12
    ):
        raise ValueError("Histogram experiment does not match its committed protocol")
    return policy


class NliHistogramClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, max_depth=3, l2_regularization=1.0, class_weight=None):
        self.max_depth = max_depth
        self.l2_regularization = l2_regularization
        self.class_weight = class_weight

    @staticmethod
    def _matrix(values):
        if sparse.issparse(values):
            if values.ndim != 2 or values.shape[1] != 40:
                raise ValueError("Histogram classifier requires forty NLI columns")
            values = values.toarray()
        values = np.asarray(values, dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[1] != 40
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 3).any()
        ):
            raise ValueError("Histogram classifier requires finite scaled NLI probabilities")
        return values

    def configuration(self):
        if (
            self.max_depth not in {2, 3, 4}
            or self.l2_regularization not in {1.0, 10.0}
            or self.class_weight not in (None, "balanced")
        ):
            raise ValueError("Choose histogram parameters from the committed candidate grid")
        return {
            **FIXED_PARAMETERS,
            "max_depth": self.max_depth,
            "max_leaf_nodes": 2**self.max_depth,
            "l2_regularization": self.l2_regularization,
            "class_weight": self.class_weight,
            "categorical_features": None,
        }

    def fit(self, values, labels, sample_weight=None):
        values = self._matrix(values)
        if set(np.asarray(labels).tolist()) != {0, 1}:
            raise ValueError("Histogram fitting requires both explicit classes")
        self.estimator_ = HistGradientBoostingClassifier(**self.configuration())
        self.estimator_.fit(values, labels, sample_weight=sample_weight)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict_proba(self, values):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._matrix(values))

    def predict(self, values):
        probabilities = self.predict_proba(values)
        return self.classes_[np.argmax(probabilities, axis=1)]
