import json
import os
import shutil

import pytest

from scanner.adapters import osv
from scanner.runner import RunResult


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "requirements.txt").write_text("requests==2.19.1\n")
    return root


def report(source, vulnerable=True):
    return {"results": [{"source": {"path": str(source / "requirements.txt"), "type": "lockfile"},
        "packages": [{"package": {"name": "requests", "version": "2.19.1", "ecosystem": "PyPI"},
        "vulnerabilities": [{"id": "GHSA-demo-1234", "summary": "private source text"}] if vulnerable else []}]}]}


def mock(monkeypatch, data, code=1, status="ok"):
    monkeypatch.setenv("OSV_ALLOW_ONLINE", "1")
    monkeypatch.setattr(osv.shutil, "which", lambda _: "/server/osv-scanner")
    answers = iter([RunResult("ok", 0, "osv-scanner version: 2.3.0\n"), RunResult(status, code, json.dumps(data))])
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        return next(answers)
    monkeypatch.setattr(osv, "run_tool", run)
    return calls


@pytest.mark.parametrize("vulnerable", [True, False])
def test_advisory_provenance_and_benign(source, tmp_path, monkeypatch, vulnerable):
    calls = mock(monkeypatch, report(source, vulnerable), int(vulnerable))
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "ok"
    assert len(findings) == int(vulnerable)
    if findings:
        assert findings[0].rule_id == "GHSA-demo-1234"
        assert "https://osv.dev/GHSA-demo-1234" in findings[0].evidence.value
        assert findings[0].evidence.path == "requirements.txt"
        assert findings[0].severity == "unknown"
    assert "private source text" not in str(findings)
    assert "--no-call-analysis=all" in calls[-1]
    assert "--no-resolve" in calls[-1]
    assert "--config=" + str(osv.RULES / "osv.toml") in calls[-1]


@pytest.mark.parametrize("failure", ["timeout", "output_limit", "exit", "traversal", "missing", "empty", "inconsistent", "advisory", "packages"])
def test_failures_never_report_clean(source, tmp_path, monkeypatch, failure):
    data = report(source)
    code, status = 1, "ok"
    if failure in ("timeout", "output_limit"):
        status = failure
    elif failure == "exit":
        code = 2
    elif failure == "traversal":
        data["results"][0]["source"]["path"] = "../private"
    elif failure == "missing":
        data = {}
    elif failure == "empty":
        data["results"] = []
    elif failure == "inconsistent":
        code = 0
    elif failure == "advisory":
        data["results"][0]["packages"][0]["vulnerabilities"][0]["id"] = "../unsafe"
    else:
        data["results"][0]["packages"] = None
    mock(monkeypatch, data, code, status)
    check, findings = osv.scan(source, tmp_path)
    assert check.status == ("timeout" if failure == "timeout" else "error")
    assert not findings


def test_no_supported_lockfile_skips(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    assert osv.scan(root, tmp_path)[0].status == "skipped"


def test_missing_tool(source, tmp_path, monkeypatch):
    monkeypatch.setattr(osv.shutil, "which", lambda _: None)
    assert osv.scan(source, tmp_path)[0].status == "error"


def test_offline_configuration_is_explicit(source, tmp_path, monkeypatch):
    calls = mock(monkeypatch, report(source))
    monkeypatch.delenv("OSV_ALLOW_ONLINE")
    monkeypatch.setenv("OSV_DATABASE_DIR", "/private/advisories")
    monkeypatch.setenv("OSV_DATABASE_REVISION", "sha256-demo-snapshot")
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "ok" and findings
    assert check.version == "2.3.0; database=sha256-demo-snapshot"
    assert "--offline" in calls[-1]
    assert "--download-offline-databases" not in calls[-1]


def test_missing_snapshot_revision_is_error(source, tmp_path, monkeypatch):
    mock(monkeypatch, report(source))
    monkeypatch.delenv("OSV_ALLOW_ONLINE")
    monkeypatch.delenv("OSV_DATABASE_REVISION", raising=False)
    assert osv.scan(source, tmp_path)[0].status == "error"


def test_unreported_lockfile_is_incomplete(source, tmp_path, monkeypatch):
    (source / "package-lock.json").write_text("{}")
    mock(monkeypatch, report(source))
    assert osv.scan(source, tmp_path)[0].status == "error"


def test_live_osv(source, tmp_path, monkeypatch):
    binary = os.environ.get("OSV_SCANNER_BIN")
    if not binary or not shutil.which(binary):
        pytest.skip("Set OSV_SCANNER_BIN to the pinned binary; requires OSV network access")
    monkeypatch.setenv("OSV_ALLOW_ONLINE", "1")
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "ok", check.message
    assert findings
    assert all(f.evidence.path == "requirements.txt" for f in findings)
    (source / "requirements.txt").write_text("threatlens-nonexistent-demo-package==0.0.0\n")
    clean = tmp_path / "clean"
    clean.mkdir()
    check, findings = osv.scan(source, clean)
    assert check.status == "ok", check.message
    assert not findings


OFFLINE_FIXTURES = {
    "PyPI": ("requirements.txt", "requests==2.19.1\n"),
    "npm": ("package-lock.json", json.dumps({"name": "demo", "version": "1.0.0", "lockfileVersion": 1,
        "dependencies": {"lodash": {"version": "4.17.4"}}})),
    "crates.io": ("Cargo.lock", 'version = 3\n\n[[package]]\nname = "time"\nversion = "0.1.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n'),
    "Go": ("go.mod", "module example.com/demo\n\nrequire golang.org/x/text v0.3.0\n"),
    "RubyGems": ("Gemfile.lock", "GEM\n  remote: https://rubygems.org/\n  specs:\n    rubyzip (1.2.1)\n\nPLATFORMS\n  ruby\n\nDEPENDENCIES\n  rubyzip (= 1.2.1)\n\nBUNDLED WITH\n   2.4.10\n"),
}


@pytest.fixture
def offline_binary(monkeypatch):
    binary = os.environ.get("OSV_SCANNER_BIN")
    if not binary or not shutil.which(binary) or not os.environ.get("OSV_DATABASE_DIR") or not os.environ.get("OSV_DATABASE_REVISION"):
        pytest.skip("Set OSV_SCANNER_BIN, OSV_DATABASE_DIR and OSV_DATABASE_REVISION for offline acceptance")
    monkeypatch.delenv("OSV_ALLOW_ONLINE", raising=False)


@pytest.mark.parametrize("ecosystem", OFFLINE_FIXTURES)
def test_live_offline_osv(offline_binary, ecosystem, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    name, text = OFFLINE_FIXTURES[ecosystem]
    (source / name).write_text(text)
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "ok", check.message
    assert check.version == "2.3.0; database=" + os.environ["OSV_DATABASE_REVISION"]
    assert findings
    assert all(f.evidence.path == name and f.evidence.value.startswith(ecosystem + ":") for f in findings)


def test_live_offline_no_advisories(offline_binary, source, tmp_path):
    (source / "requirements.txt").write_text("threatlens-nonexistent-demo-package==0.0.0\n")
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "ok", check.message
    assert not findings


@pytest.mark.parametrize("corrupt", [False, True])
def test_live_offline_missing_or_corrupt_database(offline_binary, source, tmp_path, monkeypatch, corrupt):
    database = tmp_path / "database"
    database.mkdir()
    if corrupt:
        archive = database / "osv-scanner/PyPI/all.zip"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"invalid archive")
    monkeypatch.setenv("OSV_DATABASE_DIR", str(database))
    check, findings = osv.scan(source, tmp_path)
    assert check.status == "error", check.message
    assert not findings
