import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scanner.adapters import clamav
from scanner.app import app
from scanner.runner import RunResult, run_tool
from scanner.schemas import ScanResponse
from scanner.tests.test_phase1 import artifact, payload


@pytest.mark.parametrize("code,report,status,count", [
    (0, "{path}: OK\n", "ok", 0),
    (1, "{path}: Win.Test.EICAR_HDB-1 FOUND\n", "ok", 1),
    (2, "private secret", "error", 0),
    (0, "", "error", 0),
    (1, "{path}: OK\n", "error", 0),
    (0, "{path}: Fake FOUND\n", "error", 0),
    (1, "{path}: Heuristics.Limits.Exceeded.MaxFileSize FOUND\n", "error", 0),
    (1, "{path}: Heuristics.Encrypted.Zip FOUND\n", "error", 0),
    (1, "{path}: unsafe signature FOUND\n", "error", 0),
])
def test_reports(tmp_path, monkeypatch, code, report, status, count):
    monkeypatch.delenv("CLAMAV_DATABASE_DIR", raising=False)
    monkeypatch.delenv("CLAMAV_DATABASE_REVISION", raising=False)
    path = tmp_path / "artifact"
    monkeypatch.setattr(clamav.shutil, "which", lambda _: "/tool/clamscan")
    answers = iter([RunResult("ok", 0, f"ClamAV {clamav.VERSION}/123/Thu Nov 12 2026\n"),
                    RunResult("ok", code, report.format(path=path))])
    monkeypatch.setattr(clamav, "run_tool", lambda *a, **kw: next(answers))
    check, findings = clamav.scan(path, tmp_path)
    assert check.status == status
    assert len(findings) == count
    assert str(tmp_path) not in str((check, findings))
    assert "private secret" not in str((check, findings))


def test_timeout(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAMAV_DATABASE_DIR", raising=False)
    monkeypatch.delenv("CLAMAV_DATABASE_REVISION", raising=False)
    monkeypatch.setattr(clamav.shutil, "which", lambda _: "/tool/clamscan")
    answers = iter([RunResult("ok", 0, f"ClamAV {clamav.VERSION}/123/Thu Nov 12 2026\n"), RunResult("timeout")])
    monkeypatch.setattr(clamav, "run_tool", lambda *a, **kw: next(answers))
    assert clamav.scan(tmp_path / "artifact", tmp_path)[0].status == "timeout"


def test_runner_limits(tmp_path):
    assert run_tool([sys.executable, "-c", "import time; time.sleep(5)"], cwd=tmp_path, timeout=.05).status == "timeout"
    result = run_tool([sys.executable, "-c", "print('x'*10000)"], cwd=tmp_path, max_output=100)
    assert result.status == "output_limit"
    assert result.output == ""
    assert run_tool(["/missing/tool"], cwd=tmp_path).status == "unavailable"


def test_runner_exit_and_shell_safety(tmp_path):
    result = run_tool([sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(1)", "$(touch escaped)"], cwd=tmp_path)
    assert result.code == 1
    assert result.output.strip() == "$(touch escaped)"
    assert not (tmp_path / "escaped").exists()


@pytest.mark.parametrize("kind,expected", [("file", "ok"), ("repo_zip", "partial"), ("apk", "partial")])
def test_coverage(artifact, monkeypatch, kind, expected):
    from scanner.schemas import Check
    import zipfile
    _, path = artifact
    if kind != "file":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("AndroidManifest.xml", "fixture")
    monkeypatch.setattr("scanner.app.scan_clamav", lambda *a: (Check(tool="clamav", version="fixture", status="ok", message=None), []))
    result = ScanResponse.model_validate(TestClient(app).post("/v1/scanner/scan", json=payload(kind)).json())
    assert result.status == expected
    assert result.result.checks[-1].status == "ok"
    assert result.result.findings == []


@pytest.mark.skipif(not __import__('shutil').which(__import__('os').environ.get('CLAMSCAN_BIN', 'clamscan')), reason="Live ClamAV installation required")
def test_live_eicar_and_benign(tmp_path):
    # Construct the standard harmless antivirus test string only in temporary storage.
    path = tmp_path / "artifact"
    try:
        path.write_bytes(b"ordinary benign fixture\n")
        check, findings = clamav.scan(path, tmp_path)
        assert check.status == "ok", check.message
        assert findings == []
        sample = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
        path.write_bytes(sample)
        check, findings = clamav.scan(path, tmp_path)
        assert check.status == "ok", check.message
        assert findings and any("eicar" in finding.rule_id.lower() for finding in findings)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("eicar.txt", sample)
        check, findings = clamav.scan(path, tmp_path)
        assert check.status == "ok", check.message
        assert findings and any("eicar" in finding.rule_id.lower() for finding in findings)
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.parametrize("engine,revision,status", [(clamav.VERSION, "123", "ok"),
    ("0.0.0", "123", "error"), (clamav.VERSION, "124", "error")])
def test_database_pin(tmp_path, monkeypatch, engine, revision, status):
    monkeypatch.setenv("CLAMAV_DATABASE_DIR", str(tmp_path / "database"))
    monkeypatch.setenv("CLAMAV_DATABASE_REVISION", "123")
    monkeypatch.setattr(clamav.shutil, "which", lambda _: "/tool/clamscan")
    calls = []
    path = tmp_path / "artifact"

    def run(args, **kwargs):
        calls.append(args)
        if "--version" in args:
            return RunResult("ok", 0, f"ClamAV {engine}/{revision}/Thu Nov 12 2026\n")
        assert 0 < kwargs["timeout"] <= 60
        return RunResult("ok", 0, f"{path}: OK\n")

    monkeypatch.setattr(clamav, "run_tool", run)
    check, findings = clamav.scan(path, tmp_path)
    assert check.status == status and not findings
    assert len(calls) == (2 if status == "ok" else 1)
    assert all("--database=" + str(tmp_path / "database") in args for args in calls)


@pytest.mark.parametrize("directory,revision", [("relative", "123"), ("/database", ""), ("/database", "invalid")])
def test_invalid_database_configuration(tmp_path, monkeypatch, directory, revision):
    monkeypatch.setenv("CLAMAV_DATABASE_DIR", directory)
    monkeypatch.setenv("CLAMAV_DATABASE_REVISION", revision)
    monkeypatch.setattr(clamav.shutil, "which", lambda _: "/tool/clamscan")
    monkeypatch.setattr(clamav, "run_tool", lambda *a, **kw: pytest.fail("Invalid configuration must not execute tools"))
    assert clamav.scan(tmp_path / "artifact", tmp_path)[0].status == "error"
