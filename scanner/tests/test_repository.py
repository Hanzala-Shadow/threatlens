import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scanner.adapters import repository as repo
from scanner.app import app
from scanner.runner import RunResult, run_tool
from scanner.schemas import Check, ScanResponse
from scanner.tests.test_phase1 import artifact, payload

SYNTHETIC = "AbCdEf0123456789zYxWvU76543210"


@pytest.fixture(autouse=True)
def default_version_probe(monkeypatch, request):
    if not request.node.name.startswith("test_live"):
        monkeypatch.delenv("SEMGREP_VERSION_BIN", raising=False)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    (path / "app.py").write_text('import os\nos.system(input())\napi_key = "' + SYNTHETIC + '"\n')
    return path


def report(tool, source):
    if tool == "semgrep":
        return {"results": [{"check_id": "threatlens.python-shell-call", "path": str(source / "app.py"),
                            "start": {"line": 2}, "extra": {"lines": SYNTHETIC, "message": SYNTHETIC}}],
                "errors": [], "paths": {"scanned": [str(source / "app.py")]}}
    return [{"RuleID": "threatlens-generic-api-key", "File": str(source / "app.py"),
             "StartLine": 3, "Secret": SYNTHETIC, "Match": SYNTHETIC, "Description": SYNTHETIC}]


def mock_run(monkeypatch, tool, output, code=0, status="ok"):
    monkeypatch.setattr(repo.shutil, "which", lambda _: "/server/bin/" + tool)
    answers = iter([RunResult("ok", 0, repo.VERSIONS[tool] + "\n"), RunResult(status, code, output)])
    calls = []

    def run(args, **kw):
        calls.append((args, kw))
        return next(answers)
    monkeypatch.setattr(repo, "run_tool", run)
    return calls


@pytest.mark.parametrize("tool", ["semgrep", "gitleaks"])
def test_findings_are_sanitized_and_commands_are_local(source, tmp_path, monkeypatch, tool):
    records = report(tool, source)
    if tool == "semgrep":
        records["results"] *= 2
    else:
        records *= 2
    calls = mock_run(monkeypatch, tool, json.dumps(records), 0 if tool == "semgrep" else 10)
    check, findings = repo.scan(tool, source, tmp_path)
    assert check.status == "ok"
    assert len(findings) == 1
    assert findings[0].evidence.path == "app.py"
    assert SYNTHETIC not in str((check, findings))
    args, kwargs = calls[-1]
    assert kwargs["include_stderr"] is False
    assert str(repo.RULES / ("semgrep.json" if tool == "semgrep" else "gitleaks.toml")) in args
    assert "--redact=100" in args if tool == "gitleaks" else "--metrics=off" in args


def test_native_semgrep_version_probe_is_pinned(monkeypatch):
    monkeypatch.setenv("SEMGREP_VERSION_BIN", "/pinned/semgrep-core")
    assert repo.version_command("semgrep", "/pinned/semgrep") == ["/pinned/semgrep-core", "-version"]
    assert repo.version_matches("semgrep", "semgrep-core version: 1.182.1 (6f7d77ede0)\n")
    assert not repo.version_matches("semgrep", "semgrep-core version: 1.182.0 (6f7d77ede0)")
    assert not repo.version_matches("semgrep", "1.182.1")


def test_semgrep_cold_start_uses_the_existing_total_budget(source, tmp_path, monkeypatch):
    calls = mock_run(monkeypatch, "semgrep", json.dumps(report("semgrep", source)))
    clock = iter([0, 20])
    monkeypatch.setattr(repo.time, "monotonic", lambda: next(clock, 20))
    check, _ = repo.scan("semgrep", source, tmp_path)
    assert check.status == "ok"
    assert calls[0][1]["timeout"] == 30
    assert calls[1][1]["timeout"] == 40


@pytest.mark.parametrize("tool", ["semgrep", "gitleaks"])
@pytest.mark.parametrize("failure", ["malformed", "timeout", "output_limit", "exit", "traversal", "line", "unknown_rule", "inconsistent"])
def test_bad_reports_never_complete(source, tmp_path, monkeypatch, tool, failure):
    value = report(tool, source)
    item = value["results"][0] if tool == "semgrep" else value[0]
    code = 0 if tool == "semgrep" else 10
    status = "ok"
    if failure == "traversal":
        item["path" if tool == "semgrep" else "File"] = "../private"
    elif failure == "line":
        if tool == "semgrep":
            item["start"]["line"] = True
        else:
            item["StartLine"] = 0
    elif failure == "unknown_rule":
        item["check_id" if tool == "semgrep" else "RuleID"] = SYNTHETIC
    elif failure == "inconsistent":
        if tool == "semgrep":
            value["errors"] = [{"message": SYNTHETIC}]
        else:
            code = 0
    elif failure in ("timeout", "output_limit"):
        status = failure
    elif failure == "exit":
        code = 2
    output = SYNTHETIC if failure == "malformed" else json.dumps(value)
    mock_run(monkeypatch, tool, output, code, status)
    check, findings = repo.scan(tool, source, tmp_path)
    assert check.status == ("timeout" if failure == "timeout" else "error")
    assert findings == []
    assert SYNTHETIC not in str(check)


@pytest.mark.parametrize("tool", ["semgrep", "gitleaks"])
def test_benign_completed(source, tmp_path, monkeypatch, tool):
    data = {"results": [], "errors": [], "paths": {"scanned": [str(source / "app.py")]}} if tool == "semgrep" else []
    mock_run(monkeypatch, tool, json.dumps(data))
    check, findings = repo.scan(tool, source, tmp_path)
    assert check.status == "ok" and findings == []


def test_unsupported_language_skipped(source, tmp_path, monkeypatch):
    (source / "app.py").rename(source / "app.js")
    mock_run(monkeypatch, "semgrep", "")
    assert repo.scan("semgrep", source, tmp_path)[0].status == "skipped"


def test_pinned_version_enforced(source, tmp_path, monkeypatch):
    monkeypatch.setattr(repo.shutil, "which", lambda _: "/server/bin/semgrep")
    monkeypatch.setattr(repo, "run_tool", lambda *a, **kw: RunResult("ok", 0, "0.0.0\n"))
    assert repo.scan("semgrep", source, tmp_path)[0].status == "error"


def test_runner_separates_but_bounds_stderr(tmp_path):
    result = run_tool([sys.executable, "-c", "import sys; print('{}'); print('private',file=sys.stderr)"], cwd=tmp_path, include_stderr=False)
    assert result.output.strip() == "{}"
    result = run_tool([sys.executable, "-c", "import sys; print('x'*10000,file=sys.stderr)"], cwd=tmp_path, include_stderr=False, max_output=100)
    assert result.status == "output_limit" and result.output == ""


def test_endpoint_keeps_findings_when_another_tool_fails(artifact, monkeypatch):
    _, path = artifact
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("app.py", "print(1)")
    from contracts.models import Finding
    finding = Finding(id="scan-9", source="semgrep", rule_id="rule", severity="medium", title="Review", evidence={"kind":"file", "value":"Review", "path":"app.py", "line":1, "bbox":None})
    called = []

    def repository(tool, *args):
        called.append(tool)
        if tool == "semgrep":
            return Check(tool=tool, version="fixture", status="ok", message=None), [finding, finding]
        return Check(tool=tool, version="fixture", status="timeout", message="Time limit."), []
    monkeypatch.setattr("scanner.app.scan_repository", repository)
    monkeypatch.setattr("scanner.app.scan_clamav", lambda *a: (Check(tool="clamav", version=None, status="error", message="Unavailable."), []))
    response = ScanResponse.model_validate(TestClient(app).post("/v1/scanner/scan", json=payload("repo_zip")).json())
    assert response.status == "partial"
    assert called == ["semgrep", "gitleaks"]
    assert [c.tool for c in response.result.checks] == ["semgrep", "gitleaks", "osv_scanner", "clamav"]
    assert len(response.result.findings) == 1
    assert response.result.findings[0].id == "scan-1"
    assert len(response.warnings) == 3


@pytest.mark.parametrize("tool", ["semgrep", "gitleaks"])
def test_live_repository_detection_and_benign(source, tmp_path, monkeypatch, tool):
    binary = os.environ.get(f"{tool.upper()}_BIN")
    if not binary or not shutil.which(binary):
        pytest.skip(f"Set {tool.upper()}_BIN to run the pinned live tool")
    # Uploaded repository configuration must not override server-owned rules.
    (source / ".semgrepignore").write_text("*.py\n")
    (source / ".gitignore").write_text("*.py\n")
    (source / ".gitleaks.toml").write_text("invalid untrusted config")
    check, findings = repo.scan(tool, source, tmp_path)
    assert check.status == "ok", check.message
    assert findings
    assert SYNTHETIC not in str(findings)
    assert findings[0].evidence.path == "app.py"
    (source / "app.py").write_text('print("ordinary benign fixture")\n')
    clean = tmp_path / "clean"
    clean.mkdir()
    check, findings = repo.scan(tool, source, clean)
    assert check.status == "ok", check.message
    assert findings == []
