"""ClamAV adapter. Tool output and private scratch paths never enter responses."""
import os
import re
import shutil
import time

from contracts.models import Finding
from scanner.runner import run_tool
from scanner.schemas import Check

VERSION = "1.5.4"


def scan(artifact, work_dir):
    binary = shutil.which(os.environ.get("CLAMSCAN_BIN", "clamscan"))
    version = None

    def failed(message, status="error"):
        return Check(tool="clamav", version=version, status=status, message=message), []

    if binary is None:
        return failed("ClamAV executable is unavailable.")
    database = os.environ.get("CLAMAV_DATABASE_DIR")
    revision = os.environ.get("CLAMAV_DATABASE_REVISION")
    database_args = []
    if database is not None or revision is not None:
        if not database or not os.path.isabs(database) or not re.fullmatch(r"[0-9]+", revision or ""):
            return failed("Configure an absolute ClamAV database directory and numeric signature revision.")
        database_args = ["--database=" + database]
    started = time.monotonic()
    probe = run_tool([binary, *database_args, "--version"], cwd=work_dir, timeout=5, max_output=1024)
    # Require engine, signature revision, and database date provenance.
    if probe.status != "ok" or probe.code != 0 or not re.fullmatch(
        r"ClamAV [0-9][\w.~-]*/[0-9]+/[^\r\n\x00-\x1f]{1,100}\n?", probe.output
    ):
        return failed("ClamAV version or signature database is unavailable.")
    version = probe.output.strip()
    engine, actual_revision = version.removeprefix("ClamAV ").split("/")[:2]
    if engine != VERSION or (revision is not None and actual_revision != revision):
        return failed("ClamAV engine or signature database does not match the pinned version.")
    result = run_tool([
        binary, *database_args, "--stdout", "--no-summary", "--scan-archive=yes",
        "--max-scantime=0", "--max-filesize=100M", "--max-scansize=200M",
        "--max-files=5000", "--max-recursion=16", "--alert-exceeds-max=yes",
        "--alert-encrypted=yes", "--follow-file-symlinks=0",
        "--follow-dir-symlinks=0", f"--tempdir={work_dir}", str(artifact),
    ], cwd=work_dir, timeout=max(0.001, 60 - (time.monotonic() - started)))
    if result.status == "timeout":
        return failed("ClamAV exceeded its time limit.", "timeout")
    if result.status != "ok" or result.code not in (0, 1):
        return failed("ClamAV scan failed or exceeded its output limit.")
    prefix = f"{artifact}: "
    lines = result.output.splitlines()
    if result.code == 0 and lines == [prefix + "OK"]:
        return Check(tool="clamav", version=version, status="ok", message=None), []
    signatures = []
    for line in lines:
        if not line.startswith(prefix) or not line.endswith(" FOUND"):
            return failed("ClamAV returned an unsupported report.")
        signature = line[len(prefix):-6]
        if not re.fullmatch(r"[A-Za-z0-9_.()~-]{1,160}", signature):
            return failed("ClamAV returned an unsupported signature.")
        if signature.startswith(("Heuristics.Limits.", "Heuristics.Encrypted.")):
            return failed("ClamAV could not inspect all content within its limits.")
        signatures.append(signature)
    if result.code != 1 or not signatures:
        return failed("ClamAV returned an inconsistent report.")
    findings = [Finding(
        id=f"scan-{i}", source="clamav", rule_id=signature, severity="high",
        title="ClamAV signature detected",
        evidence={"kind": "signature", "value": signature, "path": None, "line": None, "bbox": None},
    ) for i, signature in enumerate(sorted(set(signatures)), 1)]
    return Check(tool="clamav", version=version, status="ok", message=None), findings
