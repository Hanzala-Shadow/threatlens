"""Standalone message and image service on port 8011."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from contracts.models import (
    Evidence,
    ExtractorVersions,
    Finding,
    MessageRequest,
    MessageResponse,
    MessageResult,
    ServiceError,
    safe_id,
)
from message.errors import AnalysisError
from message.extraction import (
    EML_LIMIT,
    IMAGE_LIMIT,
    TEXT_LIMIT,
    Extraction,
    cap_text,
    extract_email,
    links_in,
    normalize,
    read_artifact,
    sanitized_excerpt,
    unique_links,
)
from message.images import PaddleExtractor, QRExtractor, extract_image
from message.model import MessageModel


@dataclass
class Runtime:
    jobs_root: Path
    model: object = None
    ocr: object = None
    qr: object = None

    @property
    def ready(self):
        return all(value is not None for value in (self.model, self.ocr, self.qr))


def configured_runtime():
    runtime = Runtime(Path(os.environ.get("JOBS_ROOT", "jobs")))
    try:
        if os.environ.get("MESSAGE_MODEL_DIR"):
            runtime.model = MessageModel(os.environ["MESSAGE_MODEL_DIR"])
    except Exception:
        pass
    try:
        det, rec = os.environ.get("OCR_DET_DIR"), os.environ.get("OCR_REC_DIR")
        if det and rec and Path(det).is_dir() and Path(rec).is_dir():
            runtime.ocr = PaddleExtractor(det, rec)
    except Exception:
        pass
    try:
        runtime.qr = QRExtractor()
    except Exception:
        pass
    return runtime


def analyze(request, runtime):
    source = request.input
    if source.kind == "text":
        if len(source.text.encode("utf-8")) > TEXT_LIMIT:
            raise AnalysisError("LIMIT_EXCEEDED", "Text exceeds 256 KiB.", 413)
        extraction = Extraction(text=normalize(source.text))
        extraction.links = unique_links(links_in(extraction.text, "text"), extraction.warnings)
    else:
        raw = read_artifact(
            runtime.jobs_root,
            request.job_id,
            source.artifact_id,
            EML_LIMIT if source.kind == "eml" else IMAGE_LIMIT,
        )
        extraction = (
            extract_email(raw)
            if source.kind == "eml"
            else extract_image(raw, runtime.ocr, runtime.qr)
        )
    extraction.text = cap_text(extraction.text, extraction.warnings)
    if not extraction.text.strip() and not extraction.links:
        raise AnalysisError(
            "NO_USABLE_CONTENT", "No usable message text or HTTP(S) link was found."
        )
    score = None
    if extraction.text.strip():
        try:
            if runtime.model is None:
                raise RuntimeError("Model unavailable")
            score = runtime.model.score(extraction.text)
        except Exception:
            extraction.warnings.append(
                "Message scoring is unavailable; extracted evidence is retained."
            )
    else:
        extraction.warnings.append("No meaningful text was available for message scoring.")
    findings = []
    if score is not None and score.label == "suspicious":
        region = extraction.regions[0] if extraction.regions else None
        findings.append(
            Finding(
                id="msg-1",
                source="message_classifier",
                rule_id="message_score",
                severity="medium",
                title="Suspicious message pattern signal",
                evidence=Evidence(
                    kind="image" if source.kind == "image" else "text",
                    value=sanitized_excerpt(region.text if region else extraction.text),
                    path=None,
                    line=None,
                    bbox=region.bbox if region else None,
                ),
            )
        )
    return MessageResult(
        message_score=score,
        extracted_text=extraction.text,
        text_regions=extraction.regions,
        links=extraction.links,
        findings=findings,
        extractor_versions=ExtractorVersions(ocr=extraction.ocr_version, qr=extraction.qr_version),
    ), list(dict.fromkeys(extraction.warnings))


def create_app(runtime=None):
    app = FastAPI(title="ThreatLens Message Service", version="1.0.0")
    state = runtime if runtime is not None else configured_runtime()

    @app.get("/healthz")
    def health():
        return JSONResponse(
            {"status": "ok" if state.ready else "unavailable"},
            status_code=200 if state.ready else 503,
        )

    @app.post("/v1/message/analyze")
    async def message(request: Request):
        started, raw = time.monotonic(), {}
        try:
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                raise AnalysisError("INVALID_INPUT", "Use application/json.", 422)
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 2 * 1024 * 1024:
                    raise AnalysisError("LIMIT_EXCEEDED", "Request body is too large.", 413)
            raw = json.loads(body)
            parsed = MessageRequest.model_validate(raw)
            result, warnings = await run_in_threadpool(analyze, parsed, state)
            response = MessageResponse(
                schema_version="1.0",
                job_id=parsed.job_id,
                request_id=parsed.request_id,
                operation="message.analyze",
                status="partial" if warnings else "ok",
                duration_ms=int((time.monotonic() - started) * 1000),
                result=result,
                warnings=warnings,
                error=None,
            )
            return JSONResponse(response.model_dump())
        except (ValidationError, ValueError, UnicodeError):
            error = AnalysisError(
                "INVALID_INPUT", "Request does not match contract version 1.0.", 422
            )
        except AnalysisError as exc:
            error = exc
        except Exception:
            error = AnalysisError("INTERNAL_ERROR", "Message analysis failed.")
        raw = raw if isinstance(raw, dict) else {}
        response = MessageResponse(
            schema_version="1.0",
            job_id=safe_id(raw.get("job_id")),
            request_id=safe_id(raw.get("request_id")),
            operation="message.analyze",
            status="error",
            duration_ms=int((time.monotonic() - started) * 1000),
            result=None,
            warnings=[],
            error=ServiceError(code=error.code, message=error.message, retryable=error.retryable),
        )
        return JSONResponse(response.model_dump(), status_code=error.http_status)

    return app


app = create_app()
