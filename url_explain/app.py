import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from contracts.models import Evidence, Finding, ServiceError, safe_id

from .schemas import (
    MAX_URL_LENGTH, Envelope, ExplanationInput, ExplanationResult,
    Response, URLInput, URLResult,
)
from .urls import display_url, normalize_url

LOG = logging.getLogger(__name__)
URL_ROUTE = "/v1/url/classify"
EXPLANATION_ROUTE = "/v1/explanations/generate"


def create_app(model_loader=None, explainer=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = None
        try:
            if model_loader is None:
                from .model import load_model
                app.state.model = load_model(os.getenv("URL_MODEL_DIR", "url_explain/artifacts"))
            else:
                app.state.model = model_loader()
        except Exception:
            LOG.warning("URL model is unavailable")
        yield

    app = FastAPI(title="ThreatLens URL and explanation service", lifespan=lifespan)

    @app.middleware("http")
    async def measure(request, call_next):
        request.state.started = perf_counter()
        return await call_next(request)

    def respond(request, body, *, result=None, error=None, warnings=None, http_status=200):
        operation = "url.classify" if request.url.path == URL_ROUTE else "explanation.generate"
        response_type = Response[URLResult] if operation == "url.classify" else Response[ExplanationResult]
        fields = body if isinstance(body, dict) else {}
        response = response_type(
            job_id=safe_id(fields.get("job_id")), request_id=safe_id(fields.get("request_id")),
            operation=operation, status="error" if error else "partial" if warnings else "ok",
            duration_ms=int((perf_counter() - request.state.started) * 1000),
            result=result, warnings=warnings or [], error=error,
        )
        return JSONResponse(response.model_dump(mode="json"), status_code=http_status)

    def failure(request, body, code, message, http_status=200, retryable=False):
        error = ServiceError(code=code, message=message, retryable=retryable)
        return respond(request, body, error=error, http_status=http_status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        body = exc.body
        fields = body.get("input") if isinstance(body, dict) else None
        url = fields.get("url") if isinstance(fields, dict) else None
        if request.url.path == URL_ROUTE and isinstance(url, str) and len(url) > MAX_URL_LENGTH:
            return failure(request, body, "LIMIT_EXCEEDED", "URL exceeds the length limit.", 413)
        return failure(request, body, "INVALID_INPUT", "Request does not match contract 1.0.", 422)

    @app.get("/healthz")
    def health(request: Request):
        ready = request.app.state.model is not None
        return JSONResponse({"status": "ok" if ready else "unavailable"}, 200 if ready else 503)

    @app.post(URL_ROUTE, response_model=Response[URLResult])
    def classify(request: Request, body: Envelope[URLInput]):
        fields = body.model_dump()
        try:
            normalized = normalize_url(body.input.url)
        except ValueError:
            return failure(request, fields, "INVALID_INPUT", "Expected a valid HTTP(S) URL.", 422)
        model = request.app.state.model
        if model is None:
            return failure(request, fields, "DEPENDENCY_UNAVAILABLE", "URL model is unavailable.", retryable=True)
        try:
            score = model.score(normalized)
            suspicious = score >= model.threshold
            findings = []
            if suspicious:
                findings.append(Finding(
                    id="url-1", source="url_classifier", rule_id="url_score", severity="medium",
                    title="Suspicious URL pattern",
                    evidence=Evidence(kind="url", value=display_url(normalized), path=None, line=None, bbox=None),
                ))
            result = URLResult(
                model_version=model.version, score=score, threshold=model.threshold,
                label="suspicious" if suspicious else "low_risk", findings=findings,
            )
        except Exception:
            LOG.warning("URL scoring failed")
            return failure(request, fields, "INTERNAL_ERROR", "URL scoring failed.")
        return respond(request, fields, result=result)

    @app.post(EXPLANATION_ROUTE, response_model=Response[ExplanationResult])
    async def explain(request: Request, body: Envelope[ExplanationInput]):
        fields = body.model_dump()
        try:
            if explainer is None:
                from .explain import generate
                result, warnings = await generate(body.input)
            else:
                result, warnings = await explainer(body.input)
        except Exception:
            LOG.warning("Explanation generation failed")
            return failure(request, fields, "INTERNAL_ERROR", "Explanation generation failed.")
        return respond(request, fields, result=result, warnings=warnings)

    return app


app = create_app()
