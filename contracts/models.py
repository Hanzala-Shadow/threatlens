"""Strict message service and shared evidence models from the team guide."""

import math
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
Id = Annotated[str, Field(pattern=UUID_PATTERN)]
ArtifactId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Box = Annotated[list[int], Field(min_length=4, max_length=4)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TextInput(StrictModel):
    kind: Literal["text"]
    text: str

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value


class FileInput(StrictModel):
    kind: Literal["eml", "image"]
    artifact_id: ArtifactId


class MessageRequest(StrictModel):
    schema_version: Literal["1.0"]
    job_id: Id
    request_id: Id
    input: Annotated[TextInput | FileInput, Field(discriminator="kind")]


class Evidence(StrictModel):
    kind: Literal["text", "url", "image", "file", "dependency", "permission", "signature"]
    value: Annotated[str, Field(max_length=240)]
    path: str | None
    line: Annotated[int, Field(ge=1)] | None
    bbox: Box | None


class Finding(StrictModel):
    id: Annotated[str, Field(pattern=r"^(msg|scan|url)-[1-9][0-9]*$")]
    source: str
    rule_id: str
    severity: Literal["info", "low", "medium", "high", "critical", "unknown"]
    title: str
    evidence: Evidence


class MessageScore(StrictModel):
    model_version: Annotated[str, Field(min_length=1)]
    score: Annotated[float, Field(ge=0, le=1)]
    threshold: Annotated[float, Field(gt=0, lt=1)]
    label: Literal["suspicious", "low_risk"]

    @model_validator(mode="after")
    def check_label(self):
        expected = "suspicious" if self.score >= self.threshold else "low_risk"
        if self.label != expected or not math.isfinite(self.score):
            raise ValueError("Score and label disagree")
        return self


class TextRegion(StrictModel):
    text: str
    bbox: Box
    confidence: Annotated[float, Field(ge=0, le=1)]


class Link(StrictModel):
    url: Annotated[str, Field(max_length=2048)]
    origin: Literal["text", "email_href", "ocr", "qr"]
    bbox: Box | None


class ExtractorVersions(StrictModel):
    ocr: str | None
    qr: str | None


class MessageResult(StrictModel):
    message_score: MessageScore | None
    extracted_text: str
    text_regions: list[TextRegion]
    links: Annotated[list[Link], Field(max_length=20)]
    extractor_versions: ExtractorVersions
    findings: list[Finding]


class ServiceError(StrictModel):
    code: str
    message: str
    retryable: bool


class MessageResponse(StrictModel):
    schema_version: Literal["1.0"]
    job_id: Id | None
    request_id: Id | None
    operation: Literal["message.analyze"]
    status: Literal["ok", "partial", "error"]
    duration_ms: Annotated[int, Field(ge=0)]
    result: MessageResult | None
    warnings: list[str]
    error: ServiceError | None

    @model_validator(mode="after")
    def check_status(self):
        if self.status == "error":
            if self.result is not None or self.error is None:
                raise ValueError("Error response requires error and null result")
        elif self.result is None or self.error is not None:
            raise ValueError("Successful response requires result and null error")
        if self.status == "partial" and not self.warnings:
            raise ValueError("Partial response requires a warning")
        return self


def safe_id(value):
    return value if isinstance(value, str) and re.fullmatch(UUID_PATTERN, value) else None
