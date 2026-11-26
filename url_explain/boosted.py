"""Offline URL features for the gradient-boosted candidate."""

from urllib.parse import urlsplit

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .data import SEED


def url_shape(urls):
    features = []
    for url in urls:
        parts = urlsplit(url)
        host = parts.hostname or ""
        features.append([
            len(url), len(host), len(parts.path), len(parts.query),
            host.count("."), host.count("-"), parts.path.count("/"),
            parts.query.count("&"), url.count("%"), url.count("-"),
            url.count("_"), sum(char.isdigit() for char in url) / len(url),
            sum(char.isalpha() for char in url) / len(url),
            float(parts.scheme == "https"),
        ])
    return np.asarray(features, dtype=np.float32)


def dense(matrix):
    return matrix.toarray()


def url_features():
    lexical = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=128, lowercase=False, dtype=np.float32)),
        ("dense", FunctionTransformer(dense)),
    ])
    return FeatureUnion([
        ("lexical", lexical),
        ("shape", FunctionTransformer(url_shape)),
    ])


def boosted_pipeline():
    return Pipeline([
        ("features", url_features()),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=180, max_leaf_nodes=31, learning_rate=0.1,
            l2_regularization=1.0, early_stopping=False, random_state=SEED,
        )),
    ])
