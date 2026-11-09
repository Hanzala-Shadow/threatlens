"""Prepare resumable private NLI features for training and development only."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import numpy as np

from message.data import read_csv
from message.finetune import validated_data
from message.intent_features import contact_independent_text
from message.model import sha256
from message.nli_statements import HYPOTHESES, StatementNliFeatures, validate_provider


def write_state(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def valid_matrix(values, rows):
    if (
        values.dtype != np.float32
        or values.shape != (rows, 5 * len(HYPOTHESES))
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.reshape(rows, len(HYPOTHESES), 5)[:, :, :3].sum(-1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid cached NLI feature matrix")


def populations(data):
    manifest, training, development = validated_data(data)
    weak = (
        read_csv(data / "development-conversations.csv")
        if manifest.get("conversation_development", {}).get("rows")
        else []
    )
    return manifest, {"train": training, "validation": development, "weak": weak}


def runtime_versions():
    return {
        name: importlib.metadata.version(name)
        for name in ["numpy", "torch", "transformers", "tokenizers", "safetensors"]
    }


def fingerprint(data, encoder, device):
    manifest, rows = populations(data)
    validate_provider(encoder)
    sources = {
        name: {
            "rows": len(values),
            "input_sha256": sha256(
                data / ("development-conversations.csv" if name == "weak" else f"splits/{name}.csv")
            )
            if values
            else None,
        }
        for name, values in rows.items()
    }
    return rows, {
        "format_version": 1,
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "provider_manifest_sha256": sha256(encoder / "manifest.json"),
        "cache_code_sha256": sha256(Path(__file__)),
        "preprocessing_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ["intent_features.py", "financial_features.py", "features.py"]
        },
        "runtime_versions": runtime_versions(),
        "device": device,
        "sources": sources,
    }


def write_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    temporary.replace(path)


def prepare(data, encoder, output, device="cpu", chunk_size=1024, checkpoint=None):
    data, encoder, output = map(Path, [data, encoder, output])
    if device not in {"cpu", "cuda"} or chunk_size < 32 or chunk_size % 32:
        raise ValueError("Use CPU/CUDA and chunks aligned to the frozen 32-pair batch")
    rows, expected = fingerprint(data, encoder, device)
    expected["chunk_size"] = chunk_size
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text())
        if state["fingerprint"] != expected:
            raise ValueError("Cached feature inputs or protocol changed")
        if state["status"] == "complete":
            load(output, data, encoder, device)
            return state
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Preserve an existing unversioned feature directory")
        output.mkdir(parents=True, exist_ok=True)
        state = {
            "fingerprint": expected,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "status": "preparing",
            "role": "Frozen features only; no test/external embeddings or classifier fitting.",
            "populations": {},
        }
        write_state(manifest_path, state)
    features = StatementNliFeatures(str(encoder), device=device)
    features._load()
    for name, examples in rows.items():
        entry = state["populations"].setdefault(name, {"shards": {}})
        if entry.get("matrix_sha256"):
            matrix = output / f"{name}.npy"
            if sha256(matrix) != entry["matrix_sha256"]:
                raise ValueError("Completed NLI feature matrix changed")
            valid_matrix(np.load(matrix, allow_pickle=False), len(examples))
            continue
        projected = [contact_independent_text(row["text"]) for row in examples]
        unique = list(dict.fromkeys(projected))
        tokens = (
            features._tokenizer(unique, add_special_tokens=False, truncation=False, verbose=False)[
                "input_ids"
            ]
            if unique
            else []
        )
        order = sorted(range(len(unique)), key=lambda i: len(tokens[i]))
        digest = hashlib.sha256(json.dumps(unique, ensure_ascii=False).encode()).hexdigest()
        if entry.get("projection_sha256", digest) != digest:
            raise ValueError("NLI feature projection order changed")
        entry.update(projection_sha256=digest, unique_inputs=len(unique), rows=len(examples))
        matrices = []
        for start in range(0, len(order), chunk_size):
            end = min(start + chunk_size, len(order))
            path = output / name / f"{start:08d}.npy"
            key = str(start)
            if key in entry["shards"]:
                if sha256(path) != entry["shards"][key]:
                    raise ValueError("Cached NLI shard changed")
                values = np.load(path, allow_pickle=False)
            else:
                indices = order[start:end]
                values = features._score_projected(
                    [unique[i] for i in indices], [len(tokens[i]) for i in indices]
                )
                valid_matrix(values, len(indices))
                if path.exists():
                    if not np.array_equal(np.load(path, allow_pickle=False), values):
                        raise ValueError("Unregistered NLI shard differs from recomputation")
                else:
                    write_array(path, values)
                entry["shards"][key] = sha256(path)
            valid_matrix(values, end - start)
            matrices.append(values)
            entry["completed_unique_inputs"] = end
            write_state(manifest_path, state)
            print(
                json.dumps(
                    {"cache_population": name, "completed_unique": end, "total_unique": len(unique)}
                ),
                flush=True,
            )
            if checkpoint and (end == len(order) or end % (8 * chunk_size) == 0):
                checkpoint(output, state)
        if unique:
            inverse = np.empty(len(order), dtype=np.int64)
            inverse[order] = np.arange(len(order))
            lookup = {text: i for i, text in enumerate(unique)}
            indices = [inverse[lookup[text]] for text in projected]
            values = np.concatenate(matrices)[indices]
        else:
            values = np.empty((0, 5 * len(HYPOTHESES)), dtype=np.float32)
        valid_matrix(values, len(examples))
        write_array(output / f"{name}.npy", values)
        entry["matrix_sha256"] = sha256(output / f"{name}.npy")
        write_state(manifest_path, state)
        if checkpoint:
            checkpoint(output, state)
    state["status"] = "complete"
    write_state(manifest_path, state)
    if checkpoint:
        checkpoint(output, state)
    return state


def load(output, data, encoder, device="cpu"):
    output, data, encoder = map(Path, [output, data, encoder])
    rows, expected = fingerprint(data, encoder, device)
    state = json.loads((output / "manifest.json").read_text())
    expected["chunk_size"] = state["fingerprint"]["chunk_size"]
    if state["status"] != "complete" or state["fingerprint"] != expected:
        raise ValueError("Incomplete NLI cache or changed inputs/protocol")
    result = {}
    for name, examples in rows.items():
        path = output / f"{name}.npy"
        if sha256(path) != state["populations"][name]["matrix_sha256"]:
            raise ValueError("Cached NLI feature matrix changed")
        result[name] = np.load(path, allow_pickle=False)
        valid_matrix(result[name], len(examples))
    return result, {"manifest_sha256": sha256(output / "manifest.json"), **state["fingerprint"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.encoder, args.output, args.device), indent=2))
