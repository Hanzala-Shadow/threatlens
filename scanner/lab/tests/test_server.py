import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from scanner.lab.server import create_app, jobs_from_env
from scanner.schemas import TOOLS

BASE = "http://127.0.0.1:8014"
HEADERS = {"content-type": "application/octet-stream", "x-threatlens-lab": "1"}


def client(tmp_path, handler):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    app = create_app(jobs, transport=httpx.MockTransport(handler))
    return TestClient(app, base_url=BASE), jobs, app


def report(request, kind):
    data = json.loads(request.content)
    return {"schema_version": "1.0", "job_id": data["job_id"], "request_id": data["request_id"],
        "operation": "scanner.scan", "status": "ok", "duration_ms": 12, "warnings": [], "error": None,
        "result": {"kind": kind, "artifact_sha256": "a" * 64, "commit_sha": None,
            "checks": [{"tool": tool, "version": "fixture", "status": "ok", "message": None} for tool in TOOLS[kind]], "findings": []}}


@pytest.mark.parametrize("kind", ["file", "repo_zip", "apk"])
def test_real_upload_bytes_forward_as_opaque_artifact_and_are_removed(tmp_path, kind):
    captured = []
    def handler(request):
        assert str(request.url) == "http://127.0.0.1:8012/v1/scanner/scan"
        data = json.loads(request.content)
        path = jobs / data["job_id"] / data["input"]["artifact_id"]
        captured.append(path)
        assert path.read_bytes() == b"controlled test input"
        assert len(path.name) == 32
        assert data["input"]["kind"] == kind
        assert "commit_sha" in data["input"] if kind == "repo_zip" else "commit_sha" not in data["input"]
        assert path.stat().st_mode & 0o777 == 0o644
        return httpx.Response(200, json=report(request, kind))
    browser, jobs, _ = client(tmp_path, handler)
    response = browser.post("/api/scan?kind=" + kind, content=b"controlled test input", headers=HEADERS)
    assert response.status_code == 200 and response.json()["operation"] == "scanner.scan"
    assert captured and not any(jobs.iterdir())


@pytest.mark.parametrize("failure,code", [("unavailable", 503), ("timeout", 504), ("invalid", 502), ("identity", 502)])
def test_failure_cleanup_and_safe_messages(tmp_path, failure, code):
    def handler(request):
        if failure == "unavailable":
            raise httpx.ConnectError("private backend details")
        if failure == "timeout":
            raise httpx.ReadTimeout("private backend details")
        data = {} if failure == "invalid" else report(request, "file")
        if failure == "identity":
            data["job_id"] = "11111111-1111-4111-8111-111111111111"
        return httpx.Response(200, json=data)
    browser, jobs, _ = client(tmp_path, handler)
    response = browser.post("/api/scan?kind=file", content=b"test", headers=HEADERS)
    assert response.status_code == code
    assert "private" not in response.text and str(jobs) not in response.text
    assert not any(jobs.iterdir())


@pytest.mark.parametrize("headers", [
    {"host": "attacker.example:8014", **HEADERS},
    {"origin": "https://attacker.example", **HEADERS},
    {"origin": "null", **HEADERS},
    {"content-type": "application/octet-stream"},
])
def test_reject_foreign_websites_and_missing_test_header(tmp_path, headers):
    browser, jobs, _ = client(tmp_path, lambda _: pytest.fail("Forbidden requests must not call scanner"))
    assert browser.post("/api/scan?kind=file", content=b"test", headers=headers).status_code == 403
    assert not any(jobs.iterdir())


def test_status_and_static_page(tmp_path):
    browser, _, _ = client(tmp_path, lambda request: httpx.Response(200, json={"status": "ok"}))
    assert browser.get("/api/status").json() == {"ready": True}
    page = browser.get("/")
    assert page.status_code == 200 and "Scanner Lab" in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store"
    assert browser.get("/app.js").status_code == 200
    assert browser.get("/style.css").status_code == 200


def test_status_unavailable(tmp_path):
    browser, _, _ = client(tmp_path, lambda _: httpx.Response(503, json={"status": "unavailable"}))
    assert browser.get("/api/status").json() == {"ready": False}


def test_upload_limits_empty_and_unsupported_kind(tmp_path, monkeypatch):
    from scanner.lab import server
    monkeypatch.setitem(server.LIMITS, "file", 3)
    browser, jobs, _ = client(tmp_path, lambda _: pytest.fail("Invalid upload must not call scanner"))
    assert browser.post("/api/scan?kind=file", content=b"four", headers=HEADERS).status_code == 413
    assert browser.post("/api/scan?kind=file", content=iter([b"ab", b"cd"]), headers=HEADERS).status_code == 413
    assert browser.post("/api/scan?kind=file", content=b"", headers=HEADERS).status_code == 422
    assert browser.post("/api/scan?kind=url", content=b"x", headers=HEADERS).status_code == 422
    assert not any(jobs.iterdir())


def test_busy_request_does_not_create_artifact(tmp_path):
    browser, jobs, app = client(tmp_path, lambda _: pytest.fail("Busy requests must not call scanner"))
    asyncio.run(app.state.scan_lock.acquire())
    try:
        assert browser.post("/api/scan?kind=file", content=b"test", headers=HEADERS).status_code == 409
    finally:
        app.state.scan_lock.release()
    assert not any(jobs.iterdir())


def test_private_settings_select_only_job_directory(tmp_path):
    config = tmp_path / "stack.env"
    config.write_text("MOBSF_API_KEY=private-not-returned\nJOBS_DIRECTORY=" + str(tmp_path) + "\n")
    assert jobs_from_env(config) == tmp_path
    config.write_text("JOBS_DIRECTORY=relative\n")
    with pytest.raises(ValueError):
        jobs_from_env(config)
