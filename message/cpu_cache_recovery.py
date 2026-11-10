"""Verify restored TRAIN/DEV feature bytes without opening any dataset CSV."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICY_SHA256 = "80440ec6ec7cdae7b543e61270d4dd165e17297760376f3f25746ef46a968c4e"


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_policy(root=ROOT):
    path = root / "message/cpu_training_preparation_policy.json"
    if path.is_symlink() or digest(path) != POLICY_SHA256:
        raise ValueError("CPU preparation policy changed")
    policy = json.loads(path.read_text())
    bindings = {"message/" + name: value for name, value in policy["frozen_code"].items()}
    lock = policy["dependency_lock"]
    bindings[lock["path"]] = lock["sha256"]
    info = policy["motivation"]
    bindings[info["runtime_inventory"]] = info["runtime_inventory_sha256"]
    bindings[info["cache_metadata"]] = info["cache_manifest_sha256"]
    bindings["message/finetune.py"] = info["inspected_finetune_code_sha256"]
    for entry in policy["objects"].values():
        bindings[entry["pointer"]] = entry["pointer_sha256"]
    for name, expected in bindings.items():
        path = root / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Pinned CPU preparation input changed: {name}")
    return policy


def runtime(root, policy):
    if root.parent != Path("/content") or not root.name.startswith("threatlens-cpu-training-"):
        raise ValueError("Use a fresh isolated cloud CPU training workspace")
    if platform.python_version() != policy["python_version"]:
        raise ValueError("Pinned Python version required")
    versions = {}
    for line in (root / policy["dependency_lock"]["path"]).read_text().splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != expected:
            raise ValueError(f"Pinned dependency changed: {name}")
        versions[name] = actual
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    return {"python": platform.python_version(), "source_commit": source, "versions": versions}


def object_inventory(root, entry):
    key = entry["md5"]
    stored = root / ".dvc/cache/files/md5" / key[:2] / key[2:]
    if stored.is_symlink() or digest(stored, "md5") != key.removesuffix(".dir"):
        raise ValueError("Original DVC directory object changed")
    directory = root / entry["directory"]
    if directory.is_symlink():
        raise ValueError("Refuse symlinked artifact directory")
    objects = json.loads(stored.read_text())
    result = {}
    for item in objects:
        name = item["relpath"]
        path_name = PurePosixPath(name)
        if path_name.is_absolute() or ".." in path_name.parts or str(path_name) != name:
            raise ValueError("Unsafe DVC object path")
        if name in result:
            raise ValueError("Duplicate DVC object path")
        path = directory / name
        if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
            raise ValueError("Refuse symlinked artifact asset")
        if digest(path, "md5") != item["md5"]:
            raise ValueError("Restored original asset differs from DVC")
        result[name] = {"md5": item["md5"], "sha256": digest(path), "bytes": path.stat().st_size}
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if (
        set(result) != actual
        or len(result) != entry["files"]
        or sum(item["bytes"] for item in result.values()) != entry["bytes"]
    ):
        raise ValueError("Original artifact membership, count or size changed")
    if digest(directory / "manifest.json") != entry["manifest_sha256"]:
        raise ValueError("Original artifact manifest changed")
    return result


def valid_matrix(path, rows, tolerance):
    values = np.load(path, allow_pickle=False)
    if (
        values.shape != (rows, 40)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.reshape(rows, 8, 5)[:, :, :3].sum(-1), 1, atol=tolerance, rtol=0)
    ):
        raise ValueError("Original cached probability matrix is invalid")


def cache_integrity(directory, policy):
    state = json.loads((directory / "manifest.json").read_text())
    fingerprint = state["fingerprint"]
    expected = policy["cache_populations"]
    if (
        state["status"] != "complete"
        or set(state["populations"]) != set(expected)
        or set(fingerprint["sources"]) != set(expected)
        or fingerprint["device"] != "cpu"
        or fingerprint["chunk_size"] != policy["chunk_size"]
        or fingerprint["runtime_versions"] != policy["cache_runtime_versions"]
        or fingerprint["provider_manifest_sha256"]
        != policy["objects"]["provider"]["manifest_sha256"]
        or fingerprint["cache_code_sha256"] != policy["frozen_code"]["nli_cache.py"]
        or fingerprint["preprocessing_sha256"]
        != {
            name: policy["frozen_code"][name]
            for name in ["intent_features.py", "financial_features.py", "features.py"]
        }
    ):
        raise ValueError("Original cache population or fingerprint changed")
    verified = {}
    for name, limits in expected.items():
        entry = state["populations"][name]
        keys = [str(i) for i in range(0, limits["unique_inputs"], policy["chunk_size"])]
        if (
            entry["rows"] != limits["rows"]
            or entry["unique_inputs"] != entry["completed_unique_inputs"]
            or entry["unique_inputs"] != limits["unique_inputs"]
            or set(entry["shards"]) != set(keys)
            or len(keys) != limits["shards"]
            or fingerprint["sources"][name]["rows"] != limits["rows"]
        ):
            raise ValueError("Original cache row or shard inventory changed")
        path = directory / f"{name}.npy"
        if (
            digest(path) != entry["matrix_sha256"]
            or entry["matrix_sha256"] != limits["matrix_sha256"]
        ):
            raise ValueError("Original consolidated cache bytes changed")
        valid_matrix(path, limits["rows"], policy["probability_sum_tolerance"])
        for start in keys:
            path = directory / name / f"{int(start):08d}.npy"
            if digest(path) != entry["shards"][start]:
                raise ValueError("Original shard bytes changed")
            rows = min(policy["chunk_size"], limits["unique_inputs"] - int(start))
            valid_matrix(path, rows, policy["probability_sum_tolerance"])
        verified[name] = {**limits, "probability_invariants_verified": True}
    return verified


def provider_integrity(directory, policy):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["inference_dtype"] != "float32"
        or manifest["pair_batch_size"] != 32
        or manifest["provider_code_sha256"] != policy["frozen_code"]["nli_statements.py"]
        or manifest["base_feature_code_sha256"] != policy["frozen_code"]["nli_features.py"]
    ):
        raise ValueError("Original provider protocol changed")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError("Original provider asset changed")
    return {"files_bound_by_manifest": len(manifest["files"]), "encoder_constructed": False}


def run(root, output, retrieval):
    root, output, retrieval = map(lambda p: Path(p).resolve(), [root, output, retrieval])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "stage": "cpu-training-preparation-2026-11-11",
        "status": "failed",
        "policy_sha256": POLICY_SHA256,
        "dataset_csv_reads": 0,
        "provider_feature_calls": 0,
        "classifier_fits": 0,
        "accuracy_evaluations": 0,
        "threshold_searches": 0,
        "model_runs": 0,
        "use": "Byte integrity of original TRAIN/DEV cache/provider only; no model acceptance.",
    }
    try:
        policy = load_policy(root)
        report["runtime"] = runtime(root, policy)
        evidence = json.loads(retrieval.read_text())
        if (
            evidence["stage"] != report["stage"]
            or evidence["source_commit"] != report["runtime"]["source_commit"]
            or evidence["empty_cache_before_pull"] is not True
            or evidence["objects"]
            != {name: item["md5"] for name, item in policy["objects"].items()}
        ):
            raise ValueError("Fresh retrieval evidence changed")
        report["retrieval_evidence_sha256"] = digest(retrieval)
        report["empty_cache_before_pull"] = True
        report["original_files"] = {
            name: object_inventory(root, item) for name, item in policy["objects"].items()
        }
        report["cache_populations"] = cache_integrity(
            root / policy["objects"]["cache"]["directory"], policy
        )
        report["provider"] = provider_integrity(
            root / policy["objects"]["provider"]["directory"], policy
        )
        report["verified_files"] = sum(len(v) for v in report["original_files"].values())
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    with (output / "integrity.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieval-evidence", type=Path, required=True)
    args = parser.parse_args()
    result = run(ROOT, args.output, args.retrieval_evidence)
    print(
        json.dumps({"status": result["status"], "verified_files": result.get("verified_files", 0)})
    )
    raise SystemExit(0 if result["status"] == "passed" else 1)
