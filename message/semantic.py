"""Offline multilingual embeddings combined with full-message lexical features."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from message.data import write_json
from message.financial_features import financial_canonicalize, financial_vectorizer
from message.model import sha256

ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "README.md",
]


def provision(output):
    from huggingface_hub import snapshot_download

    output = Path(output)
    if output.exists():
        raise ValueError("Use a new directory for the pinned encoder")
    snapshot = Path(snapshot_download(ENCODER, revision=REVISION, allow_patterns=FILES))
    output.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(snapshot / name, output / name)
    manifest = {
        "repository": ENCODER,
        "revision": REVISION,
        "licence": "Apache-2.0",
        "files": {name: sha256(output / name) for name in FILES},
        "use": "Frozen pretrained encoder; no external evaluation examples used for fitting.",
        "pooling": "Attention-mask mean, head/tail window mean, L2 normalization",
        "window_policy": "First and last 126 wordpieces; lexical features retain the full text.",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def window_plan(lengths, capacity=126):
    result = [("right", list(range(len(lengths))))]
    tails = [i for i, length in enumerate(lengths) if length > capacity]
    return result + [("left", tails)] if tails else result


def semantic_text(text):
    value = financial_canonicalize(text)
    for token, word in [
        ("numbertoken", "number"),
        ("urltoken", "website"),
        ("phonetoken", "phone number"),
        ("emailtoken", "email address"),
    ]:
        value = value.replace(token, word)
    return value


class SemanticFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, encoder_dir=None, semantic_scale=3.0, device="cpu", batch_size=64):
        self.encoder_dir = encoder_dir
        self.semantic_scale = semantic_scale
        self.device = device
        self.batch_size = batch_size
        self._encoder = None
        self._tokenizer = None
        self._tail_tokenizer = None

    def __getstate__(self):
        return {
            **self.__dict__,
            "_encoder": None,
            "_tokenizer": None,
            "_tail_tokenizer": None,
            "encoder_dir": None,
            "device": "cpu",
        }

    def configure(self, directory, device="cpu"):
        self.encoder_dir, self.device = str(directory), device
        self._encoder = self._tokenizer = self._tail_tokenizer = None

    def _load(self):
        if self._encoder is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            if not self.encoder_dir:
                raise ValueError("Configure the checksum-verified local encoder directory")
            torch.set_num_threads(2)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir,
                local_files_only=True,
                trust_remote_code=False,
                truncation_side="right",
            )
            self._tail_tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir,
                local_files_only=True,
                trust_remote_code=False,
                truncation_side="left",
            )
            self._encoder = (
                AutoModel.from_pretrained(
                    self.encoder_dir,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                )
                .to(self.device)
                .eval()
            )

    def fit(self, texts, y=None):
        self.lexical_ = financial_vectorizer().fit(texts)
        return self

    def embeddings(self, texts):
        import torch

        self._load()
        results = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            clean = [semantic_text(text) for text in batch]
            ids = self._tokenizer(
                clean,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
            combined = np.zeros((len(batch), self._encoder.config.hidden_size), dtype=np.float32)
            counts = np.zeros(len(batch), dtype=np.float32)
            for side, owners in window_plan([len(tokens) for tokens in ids]):
                tokenizer = self._tokenizer if side == "right" else self._tail_tokenizer
                inputs = tokenizer(
                    [clean[i] for i in owners],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                with torch.inference_mode():
                    hidden = self._encoder(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                for owner, value in zip(owners, pooled.float().cpu().numpy(), strict=True):
                    combined[owner] += value
                    counts[owner] += 1
            combined /= counts[:, None]
            combined /= np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-9)
            results.append(combined)
        return np.concatenate(results) if results else np.empty((0, 384), dtype=np.float32)

    def transform(self, texts):
        lexical = self.lexical_.transform(texts)
        dense = self.embeddings(texts) * self.semantic_scale
        return sparse.hstack([lexical, sparse.csr_matrix(dense)], format="csr")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(provision(args.output), indent=2))
