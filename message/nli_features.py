"""Frozen multilingual inference features for message requests and routine notices."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from message.data import write_json
from message.intent_features import contact_independent_text, intent_vectorizer
from message.model import sha256

ENCODER = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
REVISION = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "README.md",
]
HYPOTHESES = [
    "This message asks the recipient to disclose a password, PIN, or one-time security code.",
    (
        "This message asks the recipient to pay or transfer money to receive a reward, "
        "refund, loan, job, or prize."
    ),
    (
        "This message pressures the recipient to open a link or contact someone "
        "to prevent an account suspension or another penalty."
    ),
    "This message confirms a completed transaction or gives routine account information.",
    "This message warns the recipient not to disclose security codes or pay unknown people.",
    "This message is an ordinary conversation or a routine work update.",
]
LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def window_owners(lengths):
    return [
        ("head", list(range(len(lengths)))),
        ("tail", [i for i, n in enumerate(lengths) if n > 192]),
    ]


def validate_provider(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("repository") != ENCODER
        or manifest.get("revision") != REVISION
        or set(manifest.get("files", {})) != set(FILES)
        or manifest.get("hypotheses") != HYPOTHESES
        or manifest.get("feature_code_sha256") != sha256(Path(__file__))
    ):
        raise ValueError("Unexpected NLI provider or feature definition")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError("NLI provider asset changed")
    config = json.loads((directory / "config.json").read_text())
    if {int(k): v.lower() for k, v in config["id2label"].items()} != LABELS:
        raise ValueError("Unexpected NLI label order")
    return manifest


def provision(output):
    from huggingface_hub import snapshot_download

    output = Path(output)
    if output.exists():
        raise ValueError("Preserve the previous NLI provider")
    snapshot = Path(snapshot_download(ENCODER, revision=REVISION, allow_patterns=FILES))
    output.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(snapshot / name, output / name)
    manifest = {
        "repository": ENCODER,
        "revision": REVISION,
        "licence": "MIT (publisher model card)",
        "files": {name: sha256(output / name) for name in FILES},
        "hypotheses": HYPOTHESES,
        "feature_code_sha256": sha256(Path(__file__)),
        "kind": "frozen_nli_message_intent",
        "use": "Frozen MNLI/XNLI model; ThreatLens labels fit only the downstream classifier.",
        "window_policy": "256-token pairs; head and tail for premises over 192 tokens.",
        "aggregation": "Mean three-class probabilities, max entailment, min contradiction.",
        "limitations": [
            "Publisher pretraining and source overlap have not been independently audited.",
            "NLI probabilities are input features, not phishing probabilities or safety claims.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    validate_provider(output)
    return manifest


def aggregate(probabilities):
    """Keep tail evidence without counting windows as independent observations."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 3 or probabilities.shape[1:] != (len(HYPOTHESES), 3):
        raise ValueError("Unexpected NLI probability dimensions")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid NLI probabilities")
    if not np.allclose(probabilities.sum(axis=-1), 1, atol=0.00001):
        raise ValueError("NLI probabilities must sum to one")
    return np.concatenate(
        [
            probabilities.mean(axis=0),
            probabilities[:, :, 0].max(axis=0)[:, None],
            probabilities[:, :, 2].min(axis=0)[:, None],
        ],
        axis=1,
    ).ravel()


class NliFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, encoder_dir=None, lexical=False, device="cpu", batch_size=32):
        self.encoder_dir, self.lexical = encoder_dir, lexical
        self.device, self.batch_size = device, batch_size
        self._encoder = self._tokenizer = self._tail_tokenizer = None

    def __getstate__(self):
        return {
            **self.__dict__,
            "encoder_dir": None,
            "device": "cpu",
            "_encoder": None,
            "_tokenizer": None,
            "_tail_tokenizer": None,
        }

    def configure(self, directory, device="cpu"):
        self.encoder_dir, self.device = str(directory), device
        self._encoder = self._tokenizer = self._tail_tokenizer = None

    def _load(self):
        if self._encoder is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if not self.encoder_dir:
                raise ValueError("Configure the verified local NLI provider")
            validate_provider(self.encoder_dir)
            torch.set_num_threads(2)
            options = {"local_files_only": True, "trust_remote_code": False}
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir, truncation_side="right", **options
            )
            self._tail_tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir, truncation_side="left", **options
            )
            if max(len(ids) for ids in self._tokenizer(HYPOTHESES)["input_ids"]) > 60:
                raise ValueError("NLI hypotheses exceed the reserved pair capacity")
            self._encoder = (
                AutoModelForSequenceClassification.from_pretrained(
                    self.encoder_dir, use_safetensors=True, **options
                )
                .to(self.device)
                .eval()
            )

    def fit(self, texts, y=None):
        if self.lexical:
            self.lexical_ = intent_vectorizer().fit(texts)
        return self

    def embeddings(self, texts):
        import torch

        self._load()
        results = []
        for start in range(0, len(texts), self.batch_size):
            premises = [
                contact_independent_text(text) for text in texts[start : start + self.batch_size]
            ]
            lengths = self._tokenizer(
                premises, add_special_tokens=False, truncation=False, verbose=False
            )["input_ids"]
            windows = [[] for _ in premises]
            for side, owners in window_owners([len(ids) for ids in lengths]):
                tokenizer = self._tokenizer if side == "head" else self._tail_tokenizer
                pairs = [(i, hypothesis) for i in owners for hypothesis in HYPOTHESES]
                probabilities = []
                for offset in range(0, len(pairs), self.batch_size):
                    chunk = pairs[offset : offset + self.batch_size]
                    inputs = tokenizer(
                        [premises[i] for i, _ in chunk],
                        [hypothesis for _, hypothesis in chunk],
                        padding=True,
                        truncation="only_first",
                        max_length=256,
                        return_tensors="pt",
                    )
                    with torch.inference_mode():
                        logits = self._encoder(
                            **{k: v.to(self.device) for k, v in inputs.items()}
                        ).logits
                        probabilities.extend(logits.float().softmax(dim=-1).cpu().numpy())
                for index, owner in enumerate(owners):
                    windows[owner].append(
                        probabilities[index * len(HYPOTHESES) : (index + 1) * len(HYPOTHESES)]
                    )
            results.extend(aggregate(values) for values in windows)
            if self.device == "cuda" and (start + self.batch_size) % 1024 == 0:
                print(
                    json.dumps(
                        {"nli_feature_rows_completed": start + self.batch_size, "total": len(texts)}
                    ),
                    flush=True,
                )
        return np.asarray(results, dtype=np.float32).reshape(len(texts), 5 * len(HYPOTHESES))

    def transform(self, texts):
        dense = sparse.csr_matrix(self.embeddings(texts) * 3)
        return (
            sparse.hstack([self.lexical_.transform(texts), dense], format="csr")
            if self.lexical
            else dense
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(provision(parser.parse_args().output), indent=2))
