"""Compare semantic and lexical URL models at the same warning budget."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .boosted import url_shape
from .compare_deep_link_refits import operating_point, prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links, deep_link_weights
from .compare_url_components import hosts
from .compare_urlbert import FrozenEncoder, MODEL_FILES, MODEL_SOURCE
from .data import SEED, sha256, write_json
from .experiment_warn_only import threshold_for
from .rebuild_dataset import describe
from .validate_training_data import BUDGET, prepare_legitphish, summarize


def logistic():
    return LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=SEED)


def by_source(scores, rows):
    labels = np.array([row[1] for row in rows])
    names = np.array([row[3] for row in rows])
    return {name: (scores[names == name], labels[names == name]) for name in sorted(set(names))}


class HybridCandidates:
    def __init__(self, encoder):
        self.encoder = encoder
        self.scaler = StandardScaler()
        self.host_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2, dtype=np.float32,
        )
        self.embedding_logistic = logistic()
        self.hybrid_logistic = logistic()
        self.hybrid_boosting = HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=31, learning_rate=0.08, min_samples_leaf=35,
            l2_regularization=2.0, early_stopping=False, random_state=SEED,
        )

    def fit(self, urls, labels, weights):
        embedding = self.encoder.embed(urls)
        dense = np.column_stack((embedding, url_shape(urls)))
        scaled = self.scaler.fit_transform(dense)
        lexical = self.host_vectorizer.fit_transform(hosts(urls))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            print("Fitting embedding-only and hostname-fusion linear classifiers", flush=True)
            self.embedding_logistic.fit(scaled[:, :embedding.shape[1]], labels, sample_weight=weights)
            self.hybrid_logistic.fit(sparse.hstack((scaled, lexical), format="csr"), labels, sample_weight=weights)
            del scaled, lexical
            print("Fitting the boosted embedding and URL-structure classifier", flush=True)
            self.hybrid_boosting.fit(dense, labels, sample_weight=weights)

    def predict(self, urls):
        outputs = {name: [] for name in ("embedding_linear", "hostname_fusion_linear", "embedding_structure_boosted", "equal_weight_fusion")}
        for start in range(0, len(urls), 5000):
            batch = urls[start:start + 5000]
            embedding = self.encoder.embed(batch)
            dense = np.column_stack((embedding, url_shape(batch)))
            scaled = self.scaler.transform(dense)
            lexical = self.host_vectorizer.transform(hosts(batch))
            linear = self.hybrid_logistic.predict_proba(sparse.hstack((scaled, lexical), format="csr"))[:, 1]
            boosted = self.hybrid_boosting.predict_proba(dense)[:, 1]
            outputs["embedding_linear"].append(self.embedding_logistic.predict_proba(scaled[:, :embedding.shape[1]])[:, 1])
            outputs["hostname_fusion_linear"].append(linear)
            outputs["embedding_structure_boosted"].append(boosted)
            outputs["equal_weight_fusion"].append((linear + boosted) / 2)
        return {name: np.concatenate(chunks) for name, chunks in outputs.items()}


def choose_on_development(comparisons):
    eligible = [
        name for name, metrics in comparisons.items()
        if all(row.get("false_positive_rate", 0) <= BUDGET for row in metrics.values())
    ]
    return max(
        eligible,
        key=lambda name: np.mean([row["recall"] for row in comparisons[name].values() if "recall" in row]),
        default=None,
    )


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    previous = json.loads(args.control.read_text(encoding="utf-8"))
    model_hashes = {name: sha256(args.checkpoint / name) for name in MODEL_FILES}
    if model_hashes != previous["checkpoint_sha256"]:
        raise ValueError("URLBERT checkpoint differs from the previous benchmark")

    cohorts = {
        "development_test": parts["development_test"], "validation": parts["validation"],
    }
    train = parts["train"]
    print(f"Encoding {len(train):,} URLs from the shared training split", flush=True)
    model = HybridCandidates(FrozenEncoder(args.checkpoint, args.batch_size))
    model.fit([row[0] for row in train], [row[1] for row in train], deep_link_weights(train))
    print("Scoring validation and development test cohorts", flush=True)
    scores = {key: model.predict([row[0] for row in rows]) for key, rows in cohorts.items()}
    thresholds = {}
    development_metrics = {}
    for name, values in scores["validation"].items():
        validation = by_source(values, cohorts["validation"])
        cut = threshold_for({k: pair for k, pair in validation.items() if 0 in pair[1]}, BUDGET)
        development = by_source(scores["development_test"][name], cohorts["development_test"])
        thresholds[name] = validation, development, cut
        development_metrics[name] = summarize(development, cut)
    selected = choose_on_development(development_metrics)
    print(f"Development selection frozen: {selected or 'no model met every benign warning cap'}", flush=True)

    catalog_scores = {}
    for name in CATALOGS:
        urls, _ = catalog_deep_links(getattr(args, name), name, reserved)
        catalog_scores[name] = model.predict(urls)
    rows, audit = prepare_legitphish(args.legitphish, reserved)
    labels = np.array([row[1] for row in rows])
    if audit["population"] != previous["urlbert"]["legitphish"]["population"]:
        raise ValueError("The LegitPhish comparison population differs from the control")
    print(f"Scoring {len(rows):,} previously benchmarked external URLs", flush=True)
    external_scores = model.predict([row[0] for row in rows])
    results = {}
    for name, (validation, development, cut) in thresholds.items():
        catalogs = {key: values[name] for key, values in catalog_scores.items()}
        result = operating_point(cut, validation, development, catalogs, (rows, audit, external_scores[name], labels))
        if not result["validation_passes_each_source"]:
            raise ValueError(f"{name} exceeded the validation budget")
        result["passes_all_observed_benign_cohorts"] = (
            all(row.get("false_positive_rate", 0) <= BUDGET for row in result["development_test"].values())
            and all(row["false_warning_rate"] <= BUDGET for row in result["benign_catalogs"].values())
            and result["legitphish"]["metrics"]["false_positive_rate"] <= BUDGET
        )
        results[name] = result
    return {
        "encoder": MODEL_SOURCE,
        "checkpoint_sha256": model_hashes,
        "scikit_learn_version": sklearn.__version__,
        "sources": sources,
        "partitions": {name: describe(data) for name, data in parts.items()},
        "scope": "Frozen encoder, same domain-disjoint development splits and repeated external cohorts. Encoder pretraining overlap has not been ruled out.",
        "selection_rule": "Validation thresholds enforce the cap per benign source. Development-test selection maximizes mean phishing recall across sources among candidates meeting each benign cap.",
        "selected_on_development": selected,
        "false_warning_budget": BUDGET,
        "models": results,
        "frozen_controls": {key: previous[key] for key in ("urlbert", "host_only_control")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
        "deep_link_audit", "awesome_selfhosted", "dmoz_directory", "legitphish",
        "checkpoint", "control", "report",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    with threadpool_limits(limits=4):
        torch.set_num_threads(4)
        write_json(args.report, run(args))
