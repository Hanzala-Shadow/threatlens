"""Check frozen-provider CPU/GPU parity on fixed authored inputs, without a model fit."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "message/gpu_preparation_policy.json"
POLICY_SHA256 = "c008a41b07e4ade232ce454c44d2045cd2449e87237db978815ed4ccfbbaf00a"


class GpuUnavailableError(RuntimeError):
    pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_policy(root=ROOT):
    path = root / "message/gpu_preparation_policy.json"
    if path.is_symlink() or digest(path) != POLICY_SHA256:
        raise ValueError("The precommitted GPU preparation policy changed")
    policy = json.loads(path.read_text())
    bindings = {"message/" + name: expected for name, expected in policy["frozen_code"].items()}
    for key in ["dependency_lock", "motivation_evidence"]:
        entry = policy[key]
        bindings[entry["path"]] = entry["sha256"]
    bindings[policy["provider"]["pointer"]] = policy["provider"]["pointer_sha256"]
    for name, expected in bindings.items():
        path = root / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Pinned preparation input changed: {name}")
    return policy


def authored_inputs(policy):
    long = policy["long_input"]
    rows = policy["synthetic_inputs"] + [long["prefix"] * long["repetitions"] + long["tail"]]
    rows += [rows[index] for index in policy["duplicates"]]
    if len(rows) != policy["row_count"]:
        raise ValueError("Authored input count changed")
    return rows


def runtime_environment(root, policy):
    if root.parent != Path("/content") or not root.name.startswith("threatlens-gpu-preparation-"):
        raise ValueError("Real provider execution requires a separate cloud preparation root")
    if platform.python_version() != policy["python_version"]:
        raise ValueError("Use the exact pinned Python version")
    versions = {}
    for line in (root / policy["dependency_lock"]["path"]).read_text().splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        # PEP 440 equality permits the wheel's local CUDA build suffix.
        if actual.split("+")[0] != expected:
            raise ValueError(f"Pinned dependency mismatch: {name}")
        versions[name] = actual
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if not torch.cuda.is_available():
        raise GpuUnavailableError("CUDA unavailable; no provider feature calls performed")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    return {
        "python": platform.python_version(),
        "dependencies": versions,
        "torch_cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "source_commit": source,
        "tf32": False,
        "autocast": False,
    }


def checked_provider(encoder, policy):
    from message.nli_statements import validate_provider

    if digest(encoder / "manifest.json") != policy["provider"]["manifest_sha256"]:
        raise ValueError("Original provider manifest changed")
    return validate_provider(encoder)


def feature_provider(encoder, device):
    from message.nli_statements import StatementNliFeatures

    return StatementNliFeatures(str(encoder), device=device, batch_size=32)


def valid_features(values, policy):
    if (
        values.dtype != np.float32
        or values.shape != (policy["row_count"], policy["feature_columns"])
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(
            values.reshape(len(values), 8, 5)[:, :, :3].sum(-1),
            1,
            atol=policy["probability_sum_tolerance"],
            rtol=0,
        )
    ):
        raise ValueError("Invalid authored provider features")


def compare(left, right, policy):
    return {
        "max_absolute_difference": float(np.max(np.abs(left - right))),
        "passed": bool(
            np.allclose(
                left,
                right,
                atol=policy["absolute_tolerance"],
                rtol=policy["relative_tolerance"],
            )
        ),
    }


def run(encoder, output, root=ROOT):
    encoder, output, root = map(lambda p: Path(p).resolve(), [encoder, output, root])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "stage": "gpu-preparation-2026-11-10",
        "policy_sha256": POLICY_SHA256,
        "status": "failed",
        "provider_feature_calls": 0,
        "classifier_fits": 0,
        "accuracy_evaluations": 0,
        "dataset_rows_read": 0,
        "threshold_searches": 0,
        "model_runs": 0,
        "use": "Authored feature parity only; no model or dataset acceptance established.",
    }
    try:
        policy = load_policy(root)
        report["runtime"] = runtime_environment(root, policy)
        checked_provider(encoder, policy)
        report["provider_manifest_sha256"] = policy["provider"]["manifest_sha256"]
        rows = authored_inputs(policy)
        report["authored_input_sha256"] = hashlib.sha256(
            json.dumps(rows, ensure_ascii=False).encode()
        ).hexdigest()
        arrays = {}
        report["elapsed_seconds"] = {}
        for device in ["cpu", "cuda"]:
            provider = feature_provider(encoder, device)
            provider._load()
            from message.intent_features import contact_independent_text

            long_length = len(
                provider._tokenizer(
                    [contact_independent_text(rows[12])],
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False,
                )["input_ids"][0]
            )
            if long_length <= 192:
                raise ValueError("Fixed authored probe did not exercise the tail window")
            report["long_probe_premise_tokens"] = long_length
            for order, inputs in [("original", rows), ("reversed", rows[::-1])]:
                key = f"{device}_{order}"
                start = time.perf_counter()
                report["provider_feature_calls"] += 1
                values = provider.embeddings(inputs)
                report["elapsed_seconds"][key] = time.perf_counter() - start
                valid_features(values, policy)
                arrays[key] = values if order == "original" else values[::-1].copy()
            del provider
        report["comparisons"] = {
            "cpu_order": compare(arrays["cpu_original"], arrays["cpu_reversed"], policy),
            "cuda_order": compare(arrays["cuda_original"], arrays["cuda_reversed"], policy),
            "cpu_cuda": compare(arrays["cpu_original"], arrays["cuda_original"], policy),
        }
        report["feature_sha256"] = {
            key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()
        }
        report["feature_shape"] = [len(rows), 40]
        report["status"] = (
            "passed" if all(item["passed"] for item in report["comparisons"].values()) else "failed"
        )
        report["limitations"] = policy["limitations"]
    except Exception as exc:
        report["status"] = "unavailable" if isinstance(exc, GpuUnavailableError) else "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    path = output / "gpu-preparation.json"
    with path.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.encoder, args.output)
    print(
        json.dumps(
            {"status": result["status"], "provider_feature_calls": result["provider_feature_calls"]}
        )
    )
    raise SystemExit(0 if result["status"] == "passed" else 1)
