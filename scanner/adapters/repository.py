"""Pinned local repository checks. Never return source excerpts or credential values."""
import json
import os
import re
import shutil
import time
from pathlib import Path, PurePosixPath

from contracts.models import Finding
from scanner.runner import run_tool
from scanner.schemas import Check

RULES = Path(__file__).resolve().parents[1] / "rules"
VERSIONS = {"semgrep": "1.182.1", "gitleaks": "8.30.1"}
REASONS = {
    "threatlens.python-shell-call": "A shell command is executed; review its input sources.",
    "threatlens.python-eval": "Dynamic evaluation can execute code; review its input sources.",
    "threatlens-generic-api-key": "Potential hardcoded credential; value withheld.",
    "threatlens-github-token": "Potential GitHub token; value withheld.",
}


def version_command(tool, binary):
    # The Docker image pins the launcher and bundled engine from the same wheel.
    # Probe the engine there without importing the Python CLI twice per scan.
    native = os.environ.get("SEMGREP_VERSION_BIN") if tool == "semgrep" else None
    return [native, "-version"] if native else [binary, "--version" if tool == "semgrep" else "version"]


def version_matches(tool, output):
    if tool == "semgrep" and os.environ.get("SEMGREP_VERSION_BIN"):
        return bool(re.fullmatch(r"semgrep-core version: " + re.escape(VERSIONS[tool]) + r" \([0-9a-f]+\)", output.strip()))
    return output.strip() == VERSIONS[tool]


def normalize(findings):
    """Deduplicate and assign IDs only after stable report-wide sorting."""
    unique = {}
    for finding in findings:
        e = finding.evidence
        key = (finding.source, finding.rule_id, e.path or "", e.line or 0, e.value)
        unique[key] = finding
    return [unique[key].model_copy(update={"id": f"scan-{i}"})
            for i, key in enumerate(sorted(unique), 1)]


def location(value, line, source):
    if not isinstance(value, str) or not value or len(value) > 240 or any(ord(c) < 32 for c in value) or "\\" in value:
        raise ValueError("Invalid location")
    path = Path(value)
    if path.is_absolute():
        path = path.relative_to(source)
    relative = PurePosixPath(path.as_posix())
    if any(part in ("..", "") or ":" in part for part in relative.parts):
        raise ValueError("Unsafe location")
    if not (source / path).is_file() or type(line) is not int or line < 1:
        raise ValueError("Missing location")
    return relative.as_posix(), line


def scan(tool, source, work_dir):
    version = None
    started = time.monotonic()

    def outcome(status, message, findings=None):
        return Check(tool=tool, version=version, status=status, message=message), findings or []

    # Explicit server configuration only, never a path from an uploaded repository.
    binary = shutil.which(os.environ.get(f"{tool.upper()}_BIN", tool))
    if binary is None:
        return outcome("error", f"{tool} executable is unavailable.")
    env = {"PATH": str(Path(binary).parent) + os.pathsep + os.defpath,
           "SEMGREP_SEND_METRICS": "off", "SEMGREP_ENABLE_VERSION_CHECK": "0"}
    tool_dir = work_dir / tool
    tool_dir.mkdir()
    startup_limit = 30 if tool == "semgrep" else 15
    total_limit = 60
    probe = run_tool(version_command(tool, binary),
                     cwd=tool_dir, timeout=startup_limit,
                     max_output=4096, include_stderr=False, env=env)
    if probe.status == "timeout":
        return outcome("timeout", f"{tool} exceeded its startup time limit.")
    if probe.status != "ok" or probe.code != 0 or not version_matches(tool, probe.output):
        return outcome("error", f"{tool} is unavailable or does not match its pinned version.")
    version = VERSIONS[tool]
    if not any(path.is_file() for path in source.rglob("*")):
        return outcome("skipped", "Repository contains no regular files.")
    if tool == "semgrep":
        if not any(path.suffix == ".py" for path in source.rglob("*") if path.is_file()):
            return outcome("skipped", "No Python source supported by the local Semgrep rules.")
        args = [binary, "scan", "--config", str(RULES / "semgrep.json"), "--json", "--quiet",
                "--metrics=off", "--disable-version-check", "--no-git-ignore", "--disable-nosem",
                "--no-rewrite-rule-ids", "--x-ignore-semgrepignore-files", "--jobs=1", "--max-memory=512", "--timeout=10",
                "--max-target-bytes=209715200", "--strict", str(source)]
    else:
        args = [binary, "dir", str(source), "--config", str(RULES / "gitleaks.toml"),
                "--redact=100", "--report-format=json", "--report-path=-", "--exit-code=10",
                "--no-banner", "--log-level=error", "--ignore-gitleaks-allow",
                "--gitleaks-ignore-path", str(tool_dir / "absent.ignore"),
                "--max-target-megabytes=200", "--timeout=55"]
    result = run_tool(args, cwd=tool_dir, include_stderr=False, env=env,
                      timeout=max(0.001, total_limit - (time.monotonic() - started)))
    if result.status == "timeout":
        return outcome("timeout", f"{tool} exceeded its time limit.")
    if result.status != "ok" or result.code not in ((0,) if tool == "semgrep" else (0, 10)):
        return outcome("error", f"{tool} failed or exceeded its output limit.")
    try:
        report = json.loads(result.output)
        if tool == "semgrep":
            if not isinstance(report, dict) or report.get("errors") != []:
                raise ValueError("Incomplete report")
            records = report["results"]
            scanned = report["paths"]["scanned"]
            if not isinstance(scanned, list) or not scanned:
                return outcome("skipped", "Semgrep did not scan any supported source files.")
        else:
            records = report
        if not isinstance(records, list):
            raise ValueError("Invalid findings")
        findings = []
        for item in records:
            if tool == "semgrep":
                rule = item["check_id"]
                path, line = location(item["path"], item["start"]["line"], source)
                allowed = {"threatlens.python-shell-call", "threatlens.python-eval"}
            else:
                rule = item["RuleID"]
                path, line = location(item["File"], item["StartLine"], source)
                allowed = {"threatlens-generic-api-key", "threatlens-github-token"}
            if rule not in allowed:
                raise ValueError("Unrecognized rule")
            findings.append(Finding(
                id="scan-1", source=tool, rule_id=rule,
                severity="medium" if tool == "semgrep" else "high",
                title="Code pattern requires review" if tool == "semgrep" else "Potential hardcoded credential",
                evidence={"kind": "file", "value": REASONS[rule], "path": path, "line": line, "bbox": None},
            ))
        if tool == "gitleaks" and bool(findings) != (result.code == 10):
            raise ValueError("Exit code disagrees with report")
        return outcome("ok", None, normalize(findings))
    except (ValueError, TypeError, KeyError, OSError):
        return outcome("error", f"{tool} returned an invalid or incomplete report.")
