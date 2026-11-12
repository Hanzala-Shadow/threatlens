import os
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from contracts.models import safe_id
from scanner.file_validator import ScanError, copy_artifact
from scanner.schemas import TOOLS, Check, ScanRequest, ScanResponse
from scanner.adapters.clamav import scan as scan_clamav
from scanner.zip_handler import extract_archive

app = FastAPI(title="ThreatLens scanner", docs_url=None, redoc_url=None)


def error_response(
    job_id, request_id, code, message, http=200, duration=0, warnings=None
):
    body = ScanResponse(
        schema_version="1.0",
        job_id=job_id,
        request_id=request_id,
        operation="scanner.scan",
        status="error",
        duration_ms=duration,
        result=None,
        warnings=warnings or [],
        error={"code": code, "message": message, "retryable": False},
    )
    return JSONResponse(body.model_dump(), status_code=http)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc):
    body = exc.body if isinstance(exc.body, dict) else {}
    return error_response(
        safe_id(body.get("job_id")),
        safe_id(body.get("request_id")),
        "INVALID_INPUT",
        "Request does not match scanner contract.",
        422,
    )


@app.get("/healthz")
def health():
    return JSONResponse({"status": "unavailable"}, status_code=503)


@app.post("/v1/scanner/scan")
def scan(request: ScanRequest):
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="threatlens-scanner-") as scratch:
            work_dir = Path(scratch)
            artifact = work_dir / "artifact"
            jobs_root = os.environ.get("JOBS_ROOT", "/data/jobs")
            digest = copy_artifact(jobs_root, request, artifact)

            if request.input.kind in ("apk", "repo_zip"):
                extracted = work_dir / "source"
                extracted.mkdir()
                extract_archive(artifact, extracted, apk=request.input.kind == "apk")

            clamav, findings = scan_clamav(artifact, work_dir)
            checks = [
                clamav if tool == "clamav" else Check(
                    tool=tool, version=None, status="skipped", message="Adapter not configured."
                ) for tool in TOOLS[request.input.kind]
            ]
            warnings = [f"{check.tool}: {check.message}" for check in checks if check.status != "ok"]
            duration = int((time.monotonic() - started) * 1000)
            if not any(check.status == "ok" for check in checks):
                return error_response(
                    request.job_id, request.request_id, "NO_CHECKS_COMPLETED",
                    "No scanner checks completed.", warnings=warnings, duration=duration,
                )
            return ScanResponse(
                schema_version="1.0", job_id=request.job_id, request_id=request.request_id,
                operation="scanner.scan", status="partial" if warnings else "ok",
                duration_ms=duration, warnings=warnings, error=None,
                result={"kind": request.input.kind, "artifact_sha256": digest,
                        "commit_sha": getattr(request.input, "commit_sha", None),
                        "checks": checks, "findings": findings},
            )
    except ScanError as exc:
        return error_response(
            request.job_id,
            request.request_id,
            exc.code,
            exc.message,
            http=exc.http,
            duration=int((time.monotonic() - started) * 1000),
        )
    except Exception:
        return error_response(
            request.job_id,
            request.request_id,
            "INTERNAL_ERROR",
            "Scanner processing failed.",
            duration=int((time.monotonic() - started) * 1000),
        )
