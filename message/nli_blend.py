"""A development-selected convex blend of lexical and frozen NLI classifiers."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from message.nli_histogram import NliHistogramClassifier

POLICY_PATH = Path(__file__).with_name("nli_blend_policy.json")
TREE_PARAMETERS = {"max_depth": 3, "l2_regularization": 10.0}


def load_policy(version):
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy["model_version"] != version
        or policy["histogram_weight"] != [0.1, 0.25, 0.5]
        or policy["linear_C"] != [1.0, 4.0]
        or policy["class_weight"] != [None, "balanced"]
        or policy["tree_parameters"] != TREE_PARAMETERS
        or policy["candidate_count"] != 12
        or policy["nli_columns"] != 40
    ):
        raise ValueError("Blend experiment does not match its committed protocol")
    return policy


class NliBlendClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=4.0, histogram_weight=0.25, class_weight=None):
        self.C = C
        self.histogram_weight = histogram_weight
        self.class_weight = class_weight

    @staticmethod
    def _matrix(values):
        values = sparse.csr_matrix(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] <= 40 or not np.isfinite(values.data).all():
            raise ValueError("Blend requires lexical features followed by forty NLI columns")
        nli = NliHistogramClassifier._matrix(values[:, -40:])
        return values, nli

    def configuration(self):
        if (
            self.C not in {1.0, 4.0}
            or self.histogram_weight not in {0.1, 0.25, 0.5}
            or self.class_weight not in (None, "balanced")
        ):
            raise ValueError("Choose blend parameters from the committed candidate grid")
        return {
            "linear": {
                "C": self.C,
                "max_iter": 1000,
                "class_weight": self.class_weight,
                "random_state": 42,
            },
            "histogram": NliHistogramClassifier(
                **TREE_PARAMETERS, class_weight=self.class_weight
            ).configuration(),
            "histogram_weight": self.histogram_weight,
            "nli_columns": 40,
        }

    def fit(self, values, labels, sample_weight=None):
        parameters = self.configuration()
        values, nli = self._matrix(values)
        self.linear_ = LogisticRegression(**parameters["linear"]).fit(
            values, labels, sample_weight=sample_weight
        )
        self.histogram_ = NliHistogramClassifier(
            **TREE_PARAMETERS, class_weight=self.class_weight
        ).fit(nli, labels, sample_weight=sample_weight)
        if not np.array_equal(self.linear_.classes_, self.histogram_.classes_):
            raise ValueError("Blend component classes differ")
        self.classes_ = self.linear_.classes_
        self.n_features_in_ = values.shape[1]
        return self

    def predict_proba(self, values):
        check_is_fitted(self, ["linear_", "histogram_"])
        values, nli = self._matrix(values)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Blend feature dimensions changed")
        return (1 - self.histogram_weight) * self.linear_.predict_proba(
            values
        ) + self.histogram_weight * self.histogram_.predict_proba(nli)

    def predict(self, values):
        return self.classes_[np.argmax(self.predict_proba(values), axis=1)]
