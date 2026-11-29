import hashlib
import json
import os
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from scanner.adapters import mobsf
from scanner.runner import RunResult


@pytest.fixture
def artifact(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"controlled adapter fixture, not a real APK")
    return artifact


def server(monkeypatch, artifact, failure=None, dangerous=True, unknown=False):
    digest = hashlib.md5(artifact.read_bytes()).hexdigest()
    monkeypatch.setenv("MOBSF_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("MOBSF_API_KEY", "private-api-key")
    calls = []
    original = httpx.Client
    def handler(request):
        calls.append(request.url.path)
        assert request.headers["Authorization"] == "private-api-key"
        path = request.url.path.rsplit("/", 1)[-1]
        if path == "scan":
            assert parse_qs(request.content.decode()) == {"hash": [digest]}
        if failure == "timeout" and path == "scan":
            raise httpx.ReadTimeout("private traceback")
        if failure == "http" and path == "report_json":
            return httpx.Response(500, text="private traceback")
        if failure == "redirect" and path == "upload":
            return httpx.Response(302, headers={"Location": "http://public.example"})
        data = {
            "upload": {"hash": digest, "scan_type": "apk"},
            "scan": {"status": "success"},
            "report_json": {"md5": digest, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "version": "v" + mobsf.VERSION,
                "permissions": {"android.permission.READ_SMS": {"status": "dangerous" if dangerous else "normal", "description": "private source text"}}},
            "delete_scan": {"deleted": "yes"},
        }[path]
        if path == "report_json" and unknown:
            data["permissions"]["android.permission.READ_CELL_BROADCASTS"] = {"status": "unknown"}
        if path == "report_json":
            if failure == "version":
                data["version"] = "0.0.0"
            elif failure == "hash":
                data["md5"] = "0" * 32
            elif failure == "permissions":
                data["permissions"] = []
            elif failure == "oversized":
                return httpx.Response(200, content=b"x" * (mobsf.MAX_REPORT + 1))
            elif failure == "malformed":
                return httpx.Response(200, text="private source text")
        if path == "delete_scan" and failure == "cleanup":
            data["deleted"] = "no"
        return httpx.Response(200, json=data)
    monkeypatch.setattr(mobsf.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    return calls


@pytest.mark.parametrize("dangerous", [True, False])
def test_permission_and_benign(artifact, tmp_path, monkeypatch, dangerous):
    calls = server(monkeypatch, artifact, dangerous=dangerous)
    check, findings = mobsf.scan_api(artifact, tmp_path)
    assert check.status == "ok" and check.version == mobsf.VERSION
    assert len(findings) == int(dangerous)
    if dangerous:
        assert findings[0].evidence.value == "android.permission.READ_SMS"
        assert findings[0].evidence.path == "AndroidManifest.xml"
    assert "private" not in str((check, findings))
    assert calls == ["/api/v1/upload", "/api/v1/scan", "/api/v1/report_json", "/api/v1/delete_scan"]


def test_unknown_permission_does_not_discard_confirmed_finding(artifact, tmp_path, monkeypatch):
    calls = server(monkeypatch, artifact, unknown=True)
    check, findings = mobsf.scan_api(artifact, tmp_path)
    assert check.status == "ok"
    assert {(f.rule_id, f.severity) for f in findings} == {
        ("android.permission.READ_SMS", "medium"),
        ("android.permission.READ_CELL_BROADCASTS", "unknown"),
    }
    assert calls[-1] == "/api/v1/delete_scan"


@pytest.mark.parametrize("failure", ["timeout", "http", "redirect", "version", "hash", "permissions", "oversized", "malformed", "cleanup"])
def test_failures_and_cleanup(artifact, tmp_path, monkeypatch, failure):
    calls = server(monkeypatch, artifact, failure)
    check, findings = mobsf.scan_api(artifact, tmp_path)
    assert check.status == ("timeout" if failure == "timeout" else "error")
    assert not findings
    assert "private" not in str(check)
    assert calls[-1] == "/api/v1/delete_scan"


@pytest.mark.parametrize("url", ["https://example.com", "http://169.254.169.254", "http://8.8.8.8", "http://user:pass@localhost", "http://localhost/path", "http://localhost?query=1", "http://localhost:bad"])
def test_reject_external_or_invalid_endpoint(url):
    with pytest.raises(ValueError):
        mobsf.private_url(url)


def test_missing_configuration(artifact, tmp_path, monkeypatch):
    monkeypatch.delenv("MOBSF_URL", raising=False)
    assert mobsf.scan(artifact, tmp_path)[0].status == "error"


@pytest.mark.parametrize("result,expected", [(RunResult("timeout"), "timeout"),
    (RunResult("output_limit"), "error"), (RunResult("ok", 0, "{}"), "error"),
    (RunResult("ok", 0, '{"check":{"tool":"mobsf","version":"4.4.2","status":"ok","message":null},"findings":[]}'), "ok")])
def test_worker_deadline_and_output_validation(artifact, tmp_path, monkeypatch, result, expected):
    monkeypatch.setenv("MOBSF_API_KEY", "private-api-key")
    def run(args, **kwargs):
        assert "private-api-key" not in str(args)
        assert kwargs["env"]["MOBSF_API_KEY"] == "private-api-key"
        assert kwargs["timeout"] == 185
        assert kwargs["include_stderr"] is False
        return result
    monkeypatch.setattr(mobsf, "run_tool", run)
    check, findings = mobsf.scan(artifact, tmp_path)
    assert check.status == expected
    assert not findings


def test_live_team_apk(tmp_path):
    path = os.environ.get("MOBSF_TEST_APK")
    if not path or not os.environ.get("MOBSF_URL") or not os.environ.get("MOBSF_API_KEY"):
        pytest.skip("Set MOBSF_TEST_APK, MOBSF_URL and MOBSF_API_KEY for a dedicated instance")
    check, findings = mobsf.scan(Path(path), tmp_path)
    assert check.status == "ok", check.message
    assert any(f.evidence.value == os.environ.get("MOBSF_TEST_PERMISSION", "android.permission.READ_SMS") for f in findings)
