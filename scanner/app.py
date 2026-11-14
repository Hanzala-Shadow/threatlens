import os
import asyncio
from contextlib import nullcontext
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
from scanner.adapters.repository import scan as scan_repository, normalize
from scanner.adapters.osv import scan as scan_osv
from scanner.adapters.mobsf import scan as scan_mobsf
from scanner.zip_handler import extract_archive
from scanner.supervisor import REQUEST_SECONDS, supervise
from scanner.request_limits import RequestLimits

app = FastAPI(title="ThreatLens scanner", docs_url=None, redoc_url=None)
app.add_middleware(RequestLimits)
scan_lock = asyncio.Lock()


def error_response(
    job_id, request_id, code, message, http=200, duration=0, warnings=None, retryable=False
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
        error={"code": code, "message": message, "retryable": retryable},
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
    if os.environ.get("SCANNER_DEPLOYMENT_READY") == "1":
        return {"status": "ready"}
    return JSONResponse({"status": "unavailable"}, status_code=503)


@app.post("/v1/scanner/scan")
async def scan(request: ScanRequest, http_request: Request):
    if scan_lock.locked():
        return error_response(request.job_id, request.request_id, "DEPENDENCY_UNAVAILABLE",
            "Scanner worker is busy; retry later.", retryable=True)
    async with scan_lock:
        deadline = getattr(http_request.state, "deadline", time.monotonic() + REQUEST_SECONDS)
        job = asyncio.create_task(supervise(request, deadline))

        async def disconnected():
            while not await http_request.is_disconnected():
                await asyncio.sleep(.1)

        connection = asyncio.create_task(disconnected())
        try:
            await asyncio.wait({job, connection}, return_when=asyncio.FIRST_COMPLETED)
            if job.done():
                return await job
            return error_response(request.job_id, request.request_id, "INTERNAL_ERROR", "Request was disconnected.")
        finally:
            for task in (job, connection):
                if not task.done():
                    task.cancel()
            await asyncio.gather(job, connection, return_exceptions=True)


def scan_sync(request: ScanRequest, directory=None):
    started = time.monotonic()
    try:
        context = nullcontext(directory) if directory is not None else tempfile.TemporaryDirectory(prefix="threatlens-scanner-")
        with context as scratch:
            work_dir = Path(scratch)
            artifact = work_dir / "artifact"
            jobs_root = os.environ.get("JOBS_ROOT", "/data/jobs")
            digest = copy_artifact(jobs_root, request, artifact)

            if request.input.kind in ("apk", "repo_zip"):
                extracted = work_dir / "source"
                extracted.mkdir()
                extract_archive(artifact, extracted, apk=request.input.kind == "apk")

            checks = []
            findings = []
            for tool in TOOLS[request.input.kind]:
                if tool == "clamav":
                    check, detected = scan_clamav(artifact, work_dir)
                elif tool in ("semgrep", "gitleaks"):
                    check, detected = scan_repository(tool, extracted, work_dir)
                elif tool == "osv_scanner":
                    check, detected = scan_osv(extracted, work_dir)
                elif tool == "mobsf":
                    check, detected = scan_mobsf(artifact, work_dir)
                else:
                    check = Check(tool=tool, version=None, status="skipped", message="Adapter not configured.")
                    detected = []
                checks.append(check)
                findings.extend(detected)
            findings = normalize(findings)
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
