from collections import Counter
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import Field, model_validator

from contracts.models import Finding, Id, MessageScore, ServiceError, StrictModel

Operation = Literal["url.classify", "explanation.generate"]
Text240 = Annotated[str, Field(max_length=240)]
Text300 = Annotated[str, Field(min_length=1, max_length=300)]
Payload = TypeVar("Payload")
MAX_URL_LENGTH = 2048


class Envelope(StrictModel, Generic[Payload]):
    schema_version: Literal["1.0"]
    job_id: Id
    request_id: Id
    input: Payload

    @model_validator(mode="after")
    def distinct_ids(self):
        if self.job_id == self.request_id:
            raise ValueError("Job and request IDs must differ")
        return self


class URLInput(StrictModel):
    url: Annotated[str, Field(min_length=1, max_length=MAX_URL_LENGTH)]


class ExplanationInput(StrictModel):
    findings: Annotated[list[Finding], Field(max_length=25)]
    limitations: Annotated[list[Text240], Field(max_length=10)]

    @model_validator(mode="after")
    def unique_findings(self):
        if len({finding.id for finding in self.findings}) != len(self.findings):
            raise ValueError("Finding IDs must be unique")
        return self


class URLResult(MessageScore):
    findings: Annotated[list[Finding], Field(max_length=1)]

    @model_validator(mode="after")
    def check_findings(self):
        expected = ["url-1"] if self.label == "suspicious" else []
        if [finding.id for finding in self.findings] != expected:
            raise ValueError("Label and URL findings disagree")
        return self


class Item(StrictModel):
    finding_ids: Annotated[list[str], Field(min_length=1, max_length=25)]
    reason: Text300
    suggested_action: Text300


class Narrative(StrictModel):
    summary: Annotated[str, Field(min_length=1, max_length=400)]
    items: Annotated[list[Item], Field(max_length=25)]

    def check_coverage(self, findings):
        actual = Counter(finding_id for item in self.items for finding_id in item.finding_ids)
        if actual != Counter(finding.id for finding in findings):
            raise ValueError("Explanation must cover each supplied finding exactly once")


class ExplanationResult(Narrative):
    mode: Literal["template", "llm"]
    model_version: str | None
    prompt_version: Annotated[str, Field(min_length=1)]
    limitations: list[Text240]

    @model_validator(mode="after")
    def check_model(self):
        if (self.mode == "template" and self.model_version is not None) or (
            self.mode == "llm" and not self.model_version
        ):
            raise ValueError("Explanation mode and model version disagree")
        return self


class Response(StrictModel, Generic[Payload]):
    schema_version: Literal["1.0"] = "1.0"
    job_id: Id | None
    request_id: Id | None
    operation: Operation
    status: Literal["ok", "partial", "error"]
    duration_ms: Annotated[int, Field(ge=0)]
    result: Payload | None
    warnings: list[str]
    error: ServiceError | None

    @model_validator(mode="after")
    def check_status(self):
        if self.status == "error":
            if self.result is not None or self.error is None:
                raise ValueError("Error response requires an error and null result")
        elif self.result is None or self.error is not None:
            raise ValueError("Successful response requires a result and null error")
        if self.status == "partial" and not self.warnings:
            raise ValueError("Partial response requires a warning")
        return self
