"""Train and record the lexical URL baseline."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from .data import SEED, sha256, write_json
from .evaluate import evaluate, read_split
from .model import load_model
from .urls import NORMALIZER_VERSION


def validation_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    candidates = np.flatnonzero((thresholds > 0) & (thresholds < 1))
    if not len(candidates):
        return 0.5
    best = max(candidates, key=lambda index: (f1[index], precision[index], thresholds[index]))
    return float(thresholds[best])


def train(splits, output, source_commit):
    manifest_path = splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["normalizer_version"] != NORMALIZER_VERSION:
        raise ValueError("Incompatible split normalizer")
    train_urls, train_labels = read_split(splits, "train", manifest)
    validation_urls, validation_labels = read_split(splits, "validation", manifest)
    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    pipeline.fit(train_urls, train_labels)
    threshold = validation_threshold(validation_labels, pipeline.predict_proba(validation_urls)[:, 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)
        model_file = root / "model.joblib"
        joblib.dump(pipeline, model_file, compress=3)
        metadata = {
            "model_version": "url-1.0.0",
            "normalizer_version": NORMALIZER_VERSION,
            "suffix_list_version": manifest["suffix_list_version"],
            "scikit_learn_version": sklearn.__version__,
            "dataset_sha256": manifest["source_sha256"],
            "split_manifest_sha256": sha256(manifest_path),
            "dependency_lock_sha256": sha256(Path(__file__).with_name("requirements.lock")),
            "label_mapping": manifest["label_mapping"],
            "positive_class": 1,
            "threshold": threshold,
            "model_sha256": sha256(model_file),
            "source_commit": source_commit,
        }
        write_json(root / "manifest.json", metadata)
        model = load_model(root)
        test = evaluate(model, *read_split(splits, "test", manifest))
        mlflow.set_experiment("threatlens-url")
        with mlflow.start_run() as run:
            metadata["mlflow_run_id"] = run.info.run_id
            mlflow.log_params(metadata | {"seed": SEED, "C": 1.0, "char_ngrams": "3-5"})
            mlflow.log_metrics({
                key: value for key, value in test.items() if isinstance(value, (int, float))
            } | test["confusion_matrix"])
            write_json(root / "manifest.json", metadata)
            write_json(root / "metrics.json", {
                "test": test, "splits": manifest["splits"], "domain_overlap": manifest["domain_overlap"],
            })
            for name in ("manifest.json", "metrics.json"):
                mlflow.log_artifact(str(root / name))
        output.mkdir(exist_ok=False)
        for name in ("model.joblib", "metrics.json", "manifest.json"):
            os.replace(root / name, output / name)
    print(f"MLflow run {metadata['mlflow_run_id']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.source_commit):
        parser.error("--source-commit must be a full lowercase Git SHA")
    if args.output.exists():
        parser.error("Output directory already exists")
    train(args.splits, args.output, args.source_commit)
