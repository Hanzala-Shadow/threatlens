"""Local test harness: store a bounded artifact and call the unchanged scanner API."""
import asyncio
from pathlib import Path
import shutil
import tempfile
from typing import Literal
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
import httpx

from scanner.file_validator import LIMITS
from scanner.schemas import ScanRequest, ScanResponse

ASSETS = Path(__file__).with_name("assets")
UPSTREAM = "http://127.0.0.1:8012"


def jobs_from_env(path):
    with Path(path).open() as stream:
        for line in stream:
            key, separator, value = line.strip().partition("=")
            if separator and key == "JOBS_DIRECTORY":
                root = Path(value.strip().strip('"').strip("'"))
                if root.is_absolute():
                    return root
                break
    raise ValueError("Missing absolute job directory")


def create_app(jobs_root, *, port=8014, transport=None):
    jobs = Path(jobs_root).resolve(strict=True)
    if not jobs.is_dir():
        raise ValueError("Job directory must exist")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.scan_lock = asyncio.Lock()
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {"http://" + host for host in allowed_hosts}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host") not in allowed_hosts:
            return JSONResponse({"detail": "Use the local testing-page address."}, status_code=403)
        if request.headers.get("origin") not in (None, *allowed_origins):
            return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
        if request.method == "POST" and request.headers.get("x-threatlens-lab") != "1":
            return JSONResponse({"detail": "Submit files through the local testing page."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response

    @app.get("/")
    async def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/app.js")
    async def javascript():
        return FileResponse(ASSETS / "app.js", media_type="application/javascript")

    @app.get("/style.css")
    async def stylesheet():
        return FileResponse(ASSETS / "style.css", media_type="text/css")

    @app.get("/api/status")
    async def status():
        try:
            async with httpx.AsyncClient(base_url=UPSTREAM, transport=transport, trust_env=False, timeout=3, follow_redirects=False) as client:
                response = await client.get("/healthz")
                ready = response.status_code == 200 and response.json() == {"status": "ok"}
        except (httpx.HTTPError, ValueError):
            ready = False
        return {"ready": ready}

    @app.post("/api/scan")
    async def scan(request: Request, kind: Literal["file", "repo_zip", "apk"]):
        if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
            return JSONResponse({"detail": "Select a file to scan."}, status_code=415)
        limit = LIMITS[kind]
        try:
            length = int(request.headers.get("content-length", "0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return JSONResponse({"detail": "Invalid upload length."}, status_code=400)
        if length > limit:
            return JSONResponse({"detail": "The selected file exceeds this input’s size limit."}, status_code=413)
        if app.state.scan_lock.locked():
            return JSONResponse({"detail": "A scan is already running. Wait for it to finish."}, status_code=409)
        async with app.state.scan_lock:
            folder = None
            try:
                # Uploaded names/paths are never used. Publish only the finished file.
                with tempfile.TemporaryDirectory(prefix="threatlens-lab-") as private:
                    staged = Path(private) / "artifact"
                    size = 0
                    async with asyncio.timeout(60):
                        with staged.open("xb") as output:
                            async for chunk in request.stream():
                                size += len(chunk)
                                if size > limit:
                                    return JSONResponse({"detail": "The upload exceeds this input’s size limit."}, status_code=413)
                                output.write(chunk)
                    if size == 0:
                        return JSONResponse({"detail": "The selected file is empty."}, status_code=422)
                    job_id, artifact_id = str(uuid.uuid4()), uuid.uuid4().hex
                    candidate = jobs / job_id
                    candidate.mkdir(mode=0o755)
                    folder = candidate
                    folder.chmod(0o755)
                    artifact = folder / artifact_id
                    shutil.copyfile(staged, artifact)
                    artifact.chmod(0o644)
                    payload = {"schema_version": "1.0", "job_id": job_id, "request_id": str(uuid.uuid4()),
                        "input": {"kind": kind, "artifact_id": artifact_id}}
                    if kind == "repo_zip":
                        payload["input"]["commit_sha"] = None
                    envelope = ScanRequest.model_validate(payload)
                    async with httpx.AsyncClient(base_url=UPSTREAM, transport=transport, trust_env=False, timeout=310, follow_redirects=False) as client:
                        response = await client.post("/v1/scanner/scan", json=envelope.model_dump())
                    if response.status_code not in (200, 413, 422):
                        raise ValueError("Unexpected scanner response")
                    result = ScanResponse.model_validate(response.json())
                    if result.job_id != job_id or result.request_id != payload["request_id"]:
                        raise ValueError("Response identity mismatch")
                    return JSONResponse(result.model_dump(), status_code=response.status_code)
            except (httpx.TimeoutException, TimeoutError):
                return JSONResponse({"detail": "The upload or scanner timed out. Check the scanner and try again."}, status_code=504)
            except httpx.HTTPError:
                return JSONResponse({"detail": "The scanner is unavailable. Start the Docker stack and retry."}, status_code=503)
            except (OSError, ValueError):
                return JSONResponse({"detail": "The test upload or scanner response could not be processed."}, status_code=502)
            finally:
                if folder is not None:
                    shutil.rmtree(folder)

    return app
