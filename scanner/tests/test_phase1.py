import hashlib
import os
import stat
import zipfile

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scanner.app import app
from scanner.schemas import ScanRequest, ScanResponse
from scanner.file_validator import ScanError, copy_artifact
from scanner.zip_handler import extract_archive

JOB = "11111111-1111-4111-8111-111111111111"
ARTIFACT = "b" * 32

def payload(kind="file"):
    value = {"schema_version": "1.0", "job_id": JOB,
        "request_id": "22222222-2222-4222-8222-222222222222",
        "input": {"kind": kind, "artifact_id": ARTIFACT}}
    if kind == "repo_zip":
        value["input"]["commit_sha"] = None
    return value

@pytest.fixture
def artifact(tmp_path, monkeypatch):
    from scanner import app as scanner_app
    async def in_process(request, deadline):
        return scanner_app.scan_sync(request)
    monkeypatch.setattr(scanner_app, "supervise", in_process)
    root = tmp_path / "jobs"
    folder = root / JOB
    folder.mkdir(parents=True)
    path = folder / ARTIFACT
    path.write_bytes(b"benign fixture")
    monkeypatch.setenv("JOBS_ROOT", str(root))
    return root, path

@pytest.mark.parametrize("change", [
    lambda p: p.update(extra=True),
    lambda p: p.update(job_id=JOB.upper().replace("11111111", "AAAAAAAA")),
    lambda p: p["input"].update(artifact_id="../file"),
    lambda p: p["input"].update(path="/etc/passwd"),
    lambda p: p["input"].update(kind="url"),
    lambda p: p.update(schema_version=1),
])
def test_invalid_requests(change):
    body = payload()
    change(body)
    response = TestClient(app).post("/v1/scanner/scan", json=body)
    assert response.status_code == 422
    result = ScanResponse.model_validate(response.json())
    assert result.status == "error"
    assert "benign fixture" not in response.text

def test_repo_requires_provenance():
    body = payload("repo_zip")
    del body["input"]["commit_sha"]
    with pytest.raises(ValidationError):
        ScanRequest.model_validate(body)

def test_hash_private_copy(artifact, tmp_path):
    root, source = artifact
    output = tmp_path / "copy"
    digest = copy_artifact(root, ScanRequest.model_validate(payload()), output)
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest()
    assert output.read_bytes() == source.read_bytes()

@pytest.mark.parametrize("target", ["artifact", "job", "root"])
def test_reject_symlinks(artifact, tmp_path, target):
    root, source = artifact
    if target == "artifact":
        other = tmp_path / "other"
        other.write_bytes(b"private")
        source.unlink()
        source.symlink_to(other)
    elif target == "job":
        moved = tmp_path / "moved"
        source.parent.rename(moved)
        (root / JOB).symlink_to(moved, target_is_directory=True)
    else:
        link = tmp_path / "link"
        link.symlink_to(root, target_is_directory=True)
        root = link
    with pytest.raises(ScanError):
        copy_artifact(root, ScanRequest.model_validate(payload()), tmp_path / "copy")

def archive(tmp_path, entries):
    source = tmp_path / "input.zip"
    with zipfile.ZipFile(source, "w") as z:
        for name, value in entries:
            z.writestr(name, value)
    output = tmp_path / "extracted"
    output.mkdir()
    return source, output

@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/file", "a/../../x", "a\\b", "a//b", "./file", "a:stream"])
def test_unsafe_paths(tmp_path, name):
    source, output = archive(tmp_path, [(name, "test")])
    with pytest.raises(ScanError) as exc:
        extract_archive(source, output)
    assert exc.value.http == 422

def test_zip_symlink(tmp_path):
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    source, output = archive(tmp_path, [(info, "../target")])
    with pytest.raises(ScanError):
        extract_archive(source, output)

def test_duplicate_casefold(tmp_path):
    source, output = archive(tmp_path, [("A.py", "a"), ("a.py", "b")])
    with pytest.raises(ScanError):
        extract_archive(source, output)

@pytest.mark.parametrize("limits", [{"max_bytes": 2}, {"max_entries": 0}])
def test_zip_limits(tmp_path, limits):
    source, output = archive(tmp_path, [("app.py", "hello")])
    with pytest.raises(ScanError) as exc:
        extract_archive(source, output, **limits)
    assert exc.value.http == 413

def test_valid_zip(tmp_path):
    source, output = archive(tmp_path, [("src/app.py", "print(1)"), ("nested.zip", "not extracted")])
    extract_archive(source, output)
    assert (output / "src/app.py").read_text() == "print(1)"
    assert (output / "nested.zip").is_file()

def test_missing_artifact(artifact):
    _, source = artifact
    source.unlink()
    response = TestClient(app).post("/v1/scanner/scan", json=payload())
    assert response.status_code == 200
    assert response.json()["error"]["code"] == "ARTIFACT_NOT_FOUND"

def test_no_fake_scan_success(artifact, monkeypatch):
    monkeypatch.setenv("CLAMSCAN_BIN", "/nonexistent/clamscan")
    response = TestClient(app).post("/v1/scanner/scan", json=payload())
    result = ScanResponse.model_validate(response.json())
    assert result.error.code == "NO_CHECKS_COMPLETED"
    assert result.result is None
    assert TestClient(app).get("/healthz").status_code == 503

def test_corrupt_archive(artifact):
    response = TestClient(app).post("/v1/scanner/scan", json=payload("repo_zip"))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_INPUT"

def test_oversized_artifact(artifact):
    _, source = artifact
    with source.open("wb") as stream:
        stream.truncate(25 * 1024**2 + 1)
    response = TestClient(app).post("/v1/scanner/scan", json=payload())
    assert response.status_code == 413


def test_health_matches_contract_after_verified_startup(monkeypatch):
    monkeypatch.setenv("SCANNER_DEPLOYMENT_READY", "1")
    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_encrypted_zip_rejected_before_extraction(tmp_path):
    source, output = archive(tmp_path, [("private.txt", "controlled fixture")])
    data = bytearray(source.read_bytes())
    # Set the encrypted bit in both ZIP headers; no actual secret is used.
    local, central = data.index(b"PK\x03\x04"), data.index(b"PK\x01\x02")
    data[local + 6] |= 1
    data[central + 8] |= 1
    source.write_bytes(data)
    with pytest.raises(ScanError) as exc:
        extract_archive(source, output)
    assert exc.value.http == 422 and not any(output.iterdir())


def test_apk_requires_manifest(tmp_path):
    source, output = archive(tmp_path, [("ordinary.txt", "not an APK")])
    with pytest.raises(ScanError) as exc:
        extract_archive(source, output, apk=True)
    assert exc.value.http == 422


def test_irregular_artifact_is_rejected_without_blocking(artifact, tmp_path):
    root, source = artifact
    source.unlink()
    os.mkfifo(source)
    with pytest.raises(ScanError) as exc:
        copy_artifact(root, ScanRequest.model_validate(payload()), tmp_path / "copy")
    assert exc.value.http == 422
