import zipfile

import pytest
from fastapi.testclient import TestClient

from contracts.models import Finding
from scanner.app import app
from scanner.schemas import Check, ScanResponse
from scanner.tests.test_phase1 import artifact, payload


@pytest.mark.parametrize("kind,tool", [("apk", "mobsf"), ("repo_zip", "osv_scanner")])
def test_new_adapters_preserve_useful_partial_results(artifact, monkeypatch, kind, tool):
    _, path = artifact
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AndroidManifest.xml" if kind == "apk" else "requirements.txt", "fixture")
    finding = Finding(id="scan-7", source=tool, rule_id="fixture-rule", severity="unknown", title="Fixture finding",
        evidence={"kind": "permission" if kind == "apk" else "dependency", "value": "Controlled evidence",
                  "path": "AndroidManifest.xml" if kind == "apk" else "requirements.txt", "line": None, "bbox": None})
    def adapter(*args):
        return Check(tool=tool, version="fixture", status="ok", message=None), [finding]
    def failed_clamav(*args):
        return Check(tool="clamav", version=None, status="error", message="Unavailable."), []
    def failed_repository(name, *args):
        return Check(tool=name, version=None, status="timeout", message="Time limit."), []
    monkeypatch.setattr("scanner.app.scan_mobsf" if kind == "apk" else "scanner.app.scan_osv", adapter)
    monkeypatch.setattr("scanner.app.scan_clamav", failed_clamav)
    monkeypatch.setattr("scanner.app.scan_repository", failed_repository)
    response = TestClient(app).post("/v1/scanner/scan", json=payload(kind))
    result = ScanResponse.model_validate(response.json())
    assert response.status_code == 200 and result.status == "partial"
    assert result.result.findings[0].id == "scan-1"
    assert result.result.findings[0].source == tool
    assert result.warnings
