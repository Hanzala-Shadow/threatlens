"""Evaluate a frozen URLBERT encoder with a new weighted logistic head."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
import transformers
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from .compare_deep_link_refits import operating_point, prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links, deep_link_weights
from .data import SEED, sha256, write_json
from .experiment_warn_only import threshold_for
from .rebuild_dataset import describe
from .validate_training_data import BUDGET, prepare_legitphish

MODEL_SOURCE = "https://huggingface.co/CrabInHoney/urlbert-tiny-v6"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


class FrozenEncoder:
    def __init__(self, directory, batch_size):
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32, attn_implementation="sdpa",
        ).eval()
        self.batch_size = batch_size

    @torch.inference_mode()
    def embed(self, urls):
        order = sorted(range(len(urls)), key=lambda index: len(urls[index]))
        embeddings = np.empty((len(urls), 2 * self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            indices = order[start:start + self.batch_size]
            encoded = self.tokenizer(
                [urls[index] for index in indices],
                padding=True, truncation=False, return_tensors="pt",
            )
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            embeddings[indices] = torch.cat((hidden[:, 0], means), dim=1).numpy()
        if not np.isfinite(embeddings).all():
            raise ValueError("The encoder produced non-finite embeddings")
        return embeddings


def by_source(head, rows, features):
    scores = head.predict_proba(features)[:, 1]
    labels = np.array([row[1] for row in rows])
    sources = np.array([row[3] for row in rows])
    return {source: (scores[sources == source], labels[sources == source]) for source in sorted(set(sources))}


def fit_head(encoder, train):
    print(f"Encoding {len(train):,} training URLs", flush=True)
    train_features = encoder.embed([row[0] for row in train])
    logistic = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    head = make_pipeline(StandardScaler(), logistic)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        head.fit(train_features, [row[1] for row in train], logisticregression__sample_weight=deep_link_weights(train))
    return head


def run(args):
    model_hashes = {name: sha256(args.checkpoint / name) for name in MODEL_FILES}
    encoder = FrozenEncoder(args.checkpoint, args.batch_size)
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    if baseline["partitions"] != {name: describe(rows) for name, rows in parts.items()}:
        raise ValueError("The development splits differ from the host-only comparison")
    train = parts["train"]
    head = fit_head(encoder, train)
    validation_rows = parts["validation"]
    print("Encoding validation URLs and setting the threshold", flush=True)
    validation = by_source(head, validation_rows, encoder.embed([row[0] for row in validation_rows]))
    threshold = threshold_for({name: pair for name, pair in validation.items() if 0 in pair[1]}, BUDGET)
    print("Threshold frozen; encoding comparison sets", flush=True)
    development_rows = parts["development_test"]
    development = by_source(head, development_rows, encoder.embed([row[0] for row in development_rows]))
    catalogs = {}
    for name in CATALOGS:
        urls, _ = catalog_deep_links(getattr(args, name), name, reserved)
        catalogs[name] = head.predict_proba(encoder.embed(urls))[:, 1]
    phishing_rows, audit = prepare_legitphish(args.legitphish, reserved)
    phishing_scores = head.predict_proba(encoder.embed([row[0] for row in phishing_rows]))[:, 1]
    phishing_labels = np.array([row[1] for row in phishing_rows])
    result = operating_point(threshold, validation, development, catalogs, (phishing_rows, audit, phishing_scores, phishing_labels))
    if not result["validation_passes_each_source"]:
        raise ValueError("The threshold exceeded the validation warning budget")
    control = baseline["models"]["host_only"]
    if control["legitphish"]["population"] != result["legitphish"]["population"]:
        raise ValueError("The external comparison populations differ")
    return {
        "encoder": MODEL_SOURCE,
        "checkpoint_sha256": model_hashes,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "scikit_learn": sklearn.__version__},
        "head": "Standardized CLS and masked-mean embeddings with a new L2 logistic classifier",
        "sources": sources,
        "train_urls": len(train),
        "validation_false_warning_budget_per_source": BUDGET,
        "scope": "Repeated comparison cohorts. Pretraining overlap has not been ruled out.",
        "urlbert": result,
        "host_only_control": control,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
        "deep_link_audit", "awesome_selfhosted", "dmoz_directory", "legitphish",
        "baseline_report", "checkpoint", "report",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    with threadpool_limits(limits=4):
        torch.set_num_threads(4)
        write_json(args.report, run(args))
