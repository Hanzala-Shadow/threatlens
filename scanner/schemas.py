from typing import Annotated, Literal
from pydantic import Field, model_validator
from contracts.models import StrictModel, Id, ArtifactId, Finding, ServiceError

class FileInput(StrictModel):
    kind: Literal["apk", "file"]
    artifact_id: ArtifactId

class RepoInput(StrictModel):
    kind: Literal["repo_zip"]
    artifact_id: ArtifactId
    commit_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")] | None

class ScanRequest(StrictModel):
    schema_version: Literal["1.0"]
    job_id: Id
    request_id: Id
    input: Annotated[FileInput | RepoInput, Field(discriminator="kind")]

class Check(StrictModel):
    tool: Literal["mobsf", "semgrep", "gitleaks", "osv_scanner", "clamav"]
    version: Annotated[str, Field(min_length=1)] | None
    status: Literal["ok", "skipped", "error", "timeout"]
    message: Annotated[str, Field(min_length=1)] | None

    @model_validator(mode="after")
    def consistent(self):
        if (self.status == "ok") != (self.message is None):
            raise ValueError("Check status and message disagree")
        return self

TOOLS = {"apk": ["mobsf", "clamav"], "repo_zip": ["semgrep", "gitleaks", "osv_scanner", "clamav"], "file": ["clamav"]}

class ScanResult(StrictModel):
    kind: Literal["apk", "repo_zip", "file"]
    artifact_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    commit_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")] | None
    checks: list[Check]
    findings: list[Finding]

    @model_validator(mode="after")
    def consistent(self):
        if [c.tool for c in self.checks] != TOOLS[self.kind]:
            raise ValueError("Invalid check matrix")
        if self.kind != "repo_zip" and self.commit_sha is not None:
            raise ValueError("Unexpected provenance")
        return self

class ScanResponse(StrictModel):
    schema_version: Literal["1.0"]
    job_id: Id | None
    request_id: Id | None
    operation: Literal["scanner.scan"]
    status: Literal["ok", "partial", "error"]
    duration_ms: Annotated[int, Field(ge=0)]
    result: ScanResult | None
    warnings: list[str]
    error: ServiceError | None

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "error":
            if self.result is not None or self.error is None:
                raise ValueError("Invalid error response")
        else:
            if self.result is None or self.error is not None:
                raise ValueError("Invalid success response")
            complete = sum(c.status == "ok" for c in self.result.checks)
            expected = "ok" if complete == len(self.result.checks) else "partial"
            if not complete or self.status != expected:
                raise ValueError("Coverage and status disagree")
        if self.status == "partial" and not self.warnings:
            raise ValueError("Partial requires warnings")
        return self
