import hashlib
import json

import pytest

from scanner.deployment import verify_snapshots


@pytest.fixture
def databases(tmp_path, monkeypatch):
    osv, clam = tmp_path / "osv", tmp_path / "clam"
    osv.mkdir()
    clam.mkdir()
    records = []
    for ecosystem in ["PyPI", "npm", "crates.io", "Go", "RubyGems"]:
        relative = "osv-scanner/" + ecosystem + "/all.zip"
        path = osv / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(ecosystem.encode())
        records.append({"ecosystem": ecosystem, "path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    identity = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    revision = "sha256-" + hashlib.sha256(identity).hexdigest()
    (osv / "snapshot.json").write_text(json.dumps({"archives": records, "revision": revision}))
    hashes = {}
    for name in ["main.cvd", "daily.cvd", "bytecode.cvd"]:
        (clam / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    metadata = tmp_path / "versions.json"
    metadata.write_text(json.dumps({"clamav": {"database_daily_revision": "123", "database_files": hashes}}))
    for key, value in {"OSV_DATABASE_DIR": str(osv), "CLAMAV_DATABASE_DIR": str(clam),
            "OSV_DATABASE_REVISION": revision, "CLAMAV_DATABASE_REVISION": "123"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("OSV_ALLOW_ONLINE", raising=False)
    return osv, clam, metadata


def test_complete_snapshot_verification(databases):
    _, _, metadata = databases
    verify_snapshots(metadata)


@pytest.mark.parametrize("failure", ["osv-bytes", "clam-bytes", "revision", "missing", "online", "symlink"])
def test_unverified_snapshots_block_startup(databases, monkeypatch, failure):
    osv, clam, metadata = databases
    if failure == "osv-bytes":
        (osv / "osv-scanner/PyPI/all.zip").write_bytes(b"changed")
    elif failure == "clam-bytes":
        (clam / "daily.cvd").write_bytes(b"changed")
    elif failure == "revision":
        monkeypatch.setenv("CLAMAV_DATABASE_REVISION", "124")
    elif failure == "missing":
        (osv / "osv-scanner/npm/all.zip").unlink()
    elif failure == "online":
        monkeypatch.setenv("OSV_ALLOW_ONLINE", "1")
    else:
        target = clam / "outside"
        target.write_bytes(b"daily.cvd")
        (clam / "daily.cvd").unlink()
        (clam / "daily.cvd").symlink_to(target)
    with pytest.raises(ValueError):
        verify_snapshots(metadata)
