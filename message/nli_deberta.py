"""Pinned larger NLI provider using the unchanged message feature protocol."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from message.data import write_json
from message.intent_features import contact_independent_text
from message.model import sha256
from message.nli_features import HYPOTHESES, LABELS, NliFeatures

ENCODER = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "README.md",
]


def validate_provider(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("repository") != ENCODER
        or manifest.get("revision") != REVISION
        or set(manifest.get("files", {})) != set(FILES)
        or manifest.get("hypotheses") != HYPOTHESES
        or manifest.get("feature_code_sha256")
        != sha256(Path(__file__).with_name("nli_features.py"))
        or manifest.get("provider_code_sha256") != sha256(Path(__file__))
        or manifest.get("inference_dtype") != "float32"
        or manifest.get("pair_batch_size") != 16
    ):
        raise ValueError("Unexpected DeBERTa NLI provider or feature protocol")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError("DeBERTa NLI provider asset changed")
    config = json.loads((directory / "config.json").read_text())
    if {int(k): v.lower() for k, v in config["id2label"].items()} != LABELS:
        raise ValueError("Unexpected DeBERTa NLI label order")
    return manifest


def provision(output):
    from huggingface_hub import snapshot_download

    output = Path(output)
    if output.exists():
        raise ValueError("Preserve the previous DeBERTa provider")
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
        "feature_code_sha256": sha256(Path(__file__).with_name("nli_features.py")),
        "provider_code_sha256": sha256(Path(__file__)),
        "kind": "frozen_deberta_nli_message_intent",
        "inference_dtype": "float32",
        "pair_batch_size": 16,
        "window_policy": "Unchanged 256-token pairs; head/tail above 192 premise tokens.",
        "aggregation": "Unchanged mean relation probabilities, max entailment, min contradiction.",
        "feature_cache": (
            "Score unique contact-independent inputs in token-length order; restore every row."
        ),
        "use": "Frozen provider; only training labels fit the downstream classifier.",
        "limitations": [
            "Provider pretraining overlap and multilingual transfer are not independently audited.",
            "Larger CPU inference cost must be measured before any handoff.",
            "NLI features and publisher labels do not establish message authenticity.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    validate_provider(output)
    return manifest


class DebertaNliFeatures(NliFeatures):
    def __init__(self, encoder_dir=None, lexical=False, device="cpu", batch_size=16):
        super().__init__(encoder_dir, lexical, device, batch_size)

    def _load(self):
        if self._encoder is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if not self.encoder_dir:
                raise ValueError("Configure the verified local DeBERTa provider")
            validate_provider(self.encoder_dir)
            if self.batch_size != 16:
                raise ValueError("Use the declared DeBERTa pair batch size")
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
                    self.encoder_dir, use_safetensors=True, dtype=torch.float32, **options
                )
                .to(self.device)
                .eval()
            )

    def embeddings(self, texts):
        if not len(texts):
            return np.empty((0, 5 * len(HYPOTHESES)), dtype=np.float32)
        self._load()
        projected = [contact_independent_text(text) for text in texts]
        first = {}
        for index, text in enumerate(projected):
            first.setdefault(text, index)
        unique = list(first)
        tokens = self._tokenizer(unique, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        order = sorted(range(len(unique)), key=lambda index: len(tokens[index]))
        if self.device == "cuda":
            print(
                json.dumps({"nli_input_rows": len(texts), "unique_projected_inputs": len(unique)}),
                flush=True,
            )
        values = super().embeddings([texts[first[unique[index]]] for index in order])
        by_text = {unique[index]: value for index, value in zip(order, values, strict=True)}
        return np.asarray([by_text[text] for text in projected], dtype=np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(provision(parser.parse_args().output), indent=2))
