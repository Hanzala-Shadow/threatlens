import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from message import cpu_cache_recovery as recovery


def store_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def inventory(root, folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    entries = [
        {"relpath": str(p.relative_to(folder)), "md5": recovery.digest(p, "md5")} for p in files
    ]
    data = json.dumps(entries, sort_keys=True).encode()
    key = hashlib.md5(data).hexdigest() + ".dir"
    path = root / ".dvc/cache/files/md5" / key[:2] / key[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "directory": str(folder.relative_to(root)),
        "md5": key,
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "manifest_sha256": recovery.digest(folder / "manifest.json"),
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    policy = copy.deepcopy(recovery.load_policy())
    provider = tmp_path / "provider"
    provider.mkdir()
    (provider / "weights.bin").write_bytes(b"synthetic provider fixture; no model weights")
    store_json(
        provider / "manifest.json",
        {
            "inference_dtype": "float32",
            "pair_batch_size": 32,
            "provider_code_sha256": policy["frozen_code"]["nli_statements.py"],
            "base_feature_code_sha256": policy["frozen_code"]["nli_features.py"],
            "files": {"weights.bin": recovery.digest(provider / "weights.bin")},
        },
    )
    policy["objects"]["provider"] = inventory(tmp_path, provider)
    cache = tmp_path / "cache"
    cache.mkdir()
    populations = {}
    for name in ["train", "validation", "weak"]:
        values = np.tile([0.2, 0.5, 0.3, 0.2, 0.3], (2, 8)).astype(np.float32)
        np.save(cache / f"{name}.npy", values, allow_pickle=False)
        (cache / name).mkdir()
        np.save(cache / name / "00000000.npy", values, allow_pickle=False)
        h = recovery.digest(cache / f"{name}.npy")
        populations[name] = {
            "rows": 2,
            "unique_inputs": 2,
            "completed_unique_inputs": 2,
            "matrix_sha256": h,
            "shards": {"0": h},
        }
        policy["cache_populations"][name] = {
            "rows": 2,
            "unique_inputs": 2,
            "shards": 1,
            "matrix_sha256": h,
        }
    store_json(
        cache / "manifest.json",
        {
            "status": "complete",
            "populations": populations,
            "fingerprint": {
                "device": "cpu",
                "chunk_size": 1024,
                "sources": {name: {"rows": 2} for name in populations},
                "runtime_versions": policy["cache_runtime_versions"],
                "provider_manifest_sha256": policy["objects"]["provider"]["manifest_sha256"],
                "cache_code_sha256": policy["frozen_code"]["nli_cache.py"],
                "preprocessing_sha256": {
                    n: policy["frozen_code"][n]
                    for n in ["intent_features.py", "financial_features.py", "features.py"]
                },
            },
        },
    )
    policy["objects"]["cache"] = inventory(tmp_path, cache)
    retrieval = tmp_path / "retrieval.json"
    store_json(
        retrieval,
        {
            "stage": policy["stage"],
            "source_commit": "fixture",
            "empty_cache_before_pull": True,
            "objects": {n: e["md5"] for n, e in policy["objects"].items()},
        },
    )
    monkeypatch.setattr(recovery, "load_policy", lambda *a: policy)
    monkeypatch.setattr(recovery, "runtime", lambda *a: {"source_commit": "fixture"})
    return tmp_path, cache, provider, policy, retrieval


def test_committed_policy_bindings_are_unchanged():
    policy = recovery.load_policy()
    assert sum(p["files"] for p in policy["objects"].values()) == 83
    assert policy["execution_budget"]["dataset_csv_reads"] == 0


def test_no_dataset_csv_reads_and_first_evidence_is_immutable(workspace, monkeypatch):
    root, _, _, _, retrieval = workspace
    sentinel = root / "data/splits/test.csv"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("test labels must remain unopened")
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.suffix == ".csv":
            pytest.fail("Integrity recovery attempted a dataset CSV read")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = recovery.run(root, root / "output", retrieval)
    assert report["status"] == "passed" and report["verified_files"] == 9
    assert report["dataset_csv_reads"] == report["provider_feature_calls"] == 0
    first = (root / "output/integrity.json").read_bytes()
    with pytest.raises(FileExistsError):
        recovery.run(root, root / "output", retrieval)
    assert (root / "output/integrity.json").read_bytes() == first


def test_changed_original_asset_fails_without_regeneration(workspace):
    root, cache, _, _, retrieval = workspace
    changed = cache / "train.npy"
    changed.write_bytes(b"corrupted first bytes")
    report = recovery.run(root, root / "failed", retrieval)
    assert report["status"] == "failed"
    assert changed.read_bytes() == b"corrupted first bytes"
    assert report["accuracy_evaluations"] == report["classifier_fits"] == 0


def test_unexpected_artifact_member_is_rejected(workspace):
    root, cache, _, policy, _ = workspace
    (cache / "extra.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="membership"):
        recovery.object_inventory(root, policy["objects"]["cache"])


def test_symlinked_asset_is_rejected(workspace):
    root, cache, _, policy, _ = workspace
    original = cache / "train.npy"
    target = root / "copied.npy"
    target.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(target)
    with pytest.raises(ValueError, match="symlinked"):
        recovery.object_inventory(root, policy["objects"]["cache"])


def test_missing_empty_cache_proof_stops_stage(workspace):
    root, _, _, _, retrieval = workspace
    value = json.loads(retrieval.read_text())
    value["empty_cache_before_pull"] = False
    store_json(retrieval, value)
    report = recovery.run(root, root / "failed", retrieval)
    assert report["status"] == "failed" and "Fresh retrieval" in report["error"]["message"]


def test_test_population_injection_is_rejected(workspace):
    _, cache, _, policy, _ = workspace
    value = json.loads((cache / "manifest.json").read_text())
    value["populations"]["test"] = value["populations"]["train"]
    store_json(cache / "manifest.json", value)
    with pytest.raises(ValueError, match="fingerprint"):
        recovery.cache_integrity(cache, policy)


@pytest.mark.parametrize("problem", ["dtype", "shape", "nan", "range", "probability_sum"])
def test_invalid_probability_data_is_rejected(tmp_path, problem):
    values = np.tile([0.2, 0.5, 0.3, 0.2, 0.3], (2, 8)).astype(np.float32)
    if problem == "dtype":
        values = values.astype(np.float64)
    elif problem == "shape":
        values = values[:, :-1]
    elif problem == "nan":
        values[0, 0] = np.nan
    elif problem == "range":
        values[0, 4] = 1.2
    else:
        values[0, 0] += 0.1
    p = tmp_path / "synthetic.npy"
    np.save(p, values, allow_pickle=False)
    with pytest.raises(ValueError, match="invalid"):
        recovery.valid_matrix(p, 2, 1e-5)


def test_real_execution_requires_fresh_cloud_workspace():
    with pytest.raises(ValueError, match="fresh isolated"):
        recovery.runtime(Path("/tmp/local"), recovery.load_policy())
