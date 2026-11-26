"""Frozen NLI features from short action and account-information statements."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from message import nli_features
from message.data import write_json
from message.intent_features import contact_independent_text
from message.model import sha256

KIND = "frozen_statement_nli_message_intent"
HYPOTHESES = [
    "You must disclose your password.",
    "You must share your security code.",
    "You must pay a fee before you receive money.",
    "You must open a link to avoid your account being suspended.",
    "A payment has already been completed.",
    "You should not share security codes.",
    "You are being informed about your account.",
    "You are discussing a routine work matter.",
]


def code_bindings():
    return {
        "provider_code_sha256": sha256(Path(__file__)),
        "base_feature_code_sha256": sha256(Path(nli_features.__file__)),
    }


def validate_provider(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("repository") != nli_features.ENCODER
        or manifest.get("revision") != nli_features.REVISION
        or manifest.get("kind") != KIND
        or set(manifest.get("files", {})) != set(nli_features.FILES)
        or manifest.get("hypotheses") != HYPOTHESES
        or any(manifest.get(key) != value for key, value in code_bindings().items())
        or manifest.get("inference_dtype") != "float32"
        or manifest.get("pair_batch_size") != 32
    ):
        raise ValueError("Unexpected statement NLI provider or feature protocol")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError("Atomic NLI provider asset changed")
    config = json.loads((directory / "config.json").read_text())
    if {
        int(key): value.lower() for key, value in config["id2label"].items()
    } != nli_features.LABELS:
        raise ValueError("Unexpected statement NLI label order")
    return manifest


def provision(base, output):
    base, output = Path(base), Path(output)
    if output.exists():
        raise ValueError("Preserve the previous statement NLI provider")
    parent = nli_features.validate_provider(base)
    output.mkdir(parents=True)
    for name in nli_features.FILES:
        shutil.copyfile(base / name, output / name)
    manifest = {
        "repository": parent["repository"],
        "revision": parent["revision"],
        "licence": parent["licence"],
        "files": {name: sha256(output / name) for name in nli_features.FILES},
        "parent_provider_manifest_sha256": sha256(base / "manifest.json"),
        "kind": KIND,
        "hypotheses": HYPOTHESES,
        **code_bindings(),
        "inference_dtype": "float32",
        "pair_batch_size": 32,
        "window_policy": "256-token pairs; head and tail above 192 premise tokens.",
        "aggregation": "Mean relation probabilities, max entailment and min contradiction.",
        "feature_cache": "Score unique projected text in token-length order; restore every row.",
        "use": "Unchanged pretrained weights; downstream training/development fit the classifier.",
        "limitations": [
            "Statements were studied on authored diagnostics, not independent accuracy data.",
            "NLI relation scores can be wrong and are not phishing probabilities.",
            "Encoder pretraining overlap, source labels and transfer remain unaudited.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    validate_provider(output)
    return manifest


def aggregate(probabilities):
    values = np.asarray(probabilities, dtype=np.float32)
    if values.ndim != 3 or not len(values) or values.shape[1:] != (len(HYPOTHESES), 3):
        raise ValueError("Unexpected statement NLI probability dimensions")
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=-1), 1, atol=0.00001)
    ):
        raise ValueError("Invalid statement NLI probabilities")
    return np.concatenate(
        [
            values.mean(axis=0),
            values[:, :, 0].max(axis=0)[:, None],
            values[:, :, 2].min(axis=0)[:, None],
        ],
        axis=1,
    ).ravel()


class StatementNliFeatures(nli_features.NliFeatures):
    def __init__(self, encoder_dir=None, lexical=False, device="cpu", batch_size=32):
        super().__init__(encoder_dir, lexical, device, batch_size)

    def _load(self):
        if self._encoder is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if not self.encoder_dir:
                raise ValueError("Configure the verified local statement NLI provider")
            validate_provider(self.encoder_dir)
            if self.batch_size != 32:
                raise ValueError("Use the declared statement NLI pair batch size")
            torch.set_num_threads(2)
            options = {"local_files_only": True, "trust_remote_code": False}
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir, truncation_side="right", **options
            )
            self._tail_tokenizer = AutoTokenizer.from_pretrained(
                self.encoder_dir, truncation_side="left", **options
            )
            if max(len(ids) for ids in self._tokenizer(HYPOTHESES)["input_ids"]) > 60:
                raise ValueError("Atomic NLI statements exceed the reserved pair capacity")
            self._encoder = (
                AutoModelForSequenceClassification.from_pretrained(
                    self.encoder_dir, use_safetensors=True, dtype=torch.float32, **options
                )
                .to(self.device)
                .eval()
            )

    def _score_projected(self, premises, lengths):
        import torch

        results = []
        for start in range(0, len(premises), self.batch_size):
            group = premises[start : start + self.batch_size]
            sizes = lengths[start : start + self.batch_size]
            windows = [[] for _ in group]
            for side, owners in nli_features.window_owners(sizes):
                tokenizer = self._tokenizer if side == "head" else self._tail_tokenizer
                pairs = [(owner, hypothesis) for owner in owners for hypothesis in HYPOTHESES]
                probabilities = []
                for offset in range(0, len(pairs), self.batch_size):
                    chunk = pairs[offset : offset + self.batch_size]
                    encoded = tokenizer(
                        [group[owner] for owner, _ in chunk],
                        [hypothesis for _, hypothesis in chunk],
                        padding=True,
                        truncation="only_first",
                        max_length=256,
                        return_tensors="pt",
                    )
                    with torch.inference_mode():
                        logits = self._encoder(
                            **{key: value.to(self.device) for key, value in encoded.items()}
                        ).logits
                        probabilities.extend(logits.float().softmax(dim=-1).cpu().numpy())
                for index, owner in enumerate(owners):
                    windows[owner].append(
                        probabilities[index * len(HYPOTHESES) : (index + 1) * len(HYPOTHESES)]
                    )
            results.extend(aggregate(values) for values in windows)
            completed = min(start + self.batch_size, len(premises))
            if self.device == "cuda" and (completed % 1024 == 0 or completed == len(premises)):
                print(
                    json.dumps({"nli_feature_rows_completed": completed, "total": len(premises)}),
                    flush=True,
                )
        return np.asarray(results, dtype=np.float32)

    def embeddings(self, texts):
        if not len(texts):
            return np.empty((0, 5 * len(HYPOTHESES)), dtype=np.float32)
        self._load()
        projected = [contact_independent_text(text) for text in texts]
        unique = list(dict.fromkeys(projected))
        tokens = self._tokenizer(unique, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        order = sorted(range(len(unique)), key=lambda index: len(tokens[index]))
        if self.device == "cuda":
            print(
                json.dumps({"nli_input_rows": len(texts), "unique_projected_inputs": len(unique)}),
                flush=True,
            )
        values = self._score_projected(
            [unique[index] for index in order], [len(tokens[index]) for index in order]
        )
        by_text = {unique[index]: value for index, value in zip(order, values, strict=True)}
        return np.asarray([by_text[text] for text in projected], dtype=np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(provision(args.base, args.output), indent=2))
