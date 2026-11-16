"""Bounded OSV lockfile checks; repository code is never executed."""
import json
import os
import re
import shutil
import time

from contracts.models import Finding
from scanner.adapters.repository import location, normalize, RULES
from scanner.runner import run_tool
from scanner.schemas import Check

VERSION = "2.3.0"
LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock",
             "go.mod", "requirements.txt", "poetry.lock", "Pipfile.lock", "Gemfile.lock"}


def scan(source, work_dir):
    version = None

    def outcome(status, message, findings=None):
        return Check(tool="osv_scanner", version=version, status=status, message=message), findings or []

    locks = sorted(p for p in source.rglob("*") if p.is_file() and p.name in LOCKFILES)
    if not locks:
        return outcome("skipped", "No supported dependency lockfile or manifest was found.")
    binary = shutil.which(os.environ.get("OSV_SCANNER_BIN", "osv-scanner"))
    if not binary:
        return outcome("error", "OSV-Scanner executable is unavailable.")
    started = time.monotonic()
    directory = work_dir / "osv"
    directory.mkdir()
    probe = run_tool([binary, "--version"], cwd=directory, timeout=15, max_output=4096, include_stderr=False)
    if probe.status == "timeout":
        return outcome("timeout", "OSV-Scanner startup exceeded its time limit.")
    if probe.status != "ok" or probe.code != 0 or not re.search(r"\bosv-scanner version: " + re.escape(VERSION) + r"(?:\s|$)", probe.output):
        return outcome("error", "OSV-Scanner does not match the pinned version.")
    version = VERSION
    env = {}
    args = [binary, "scan", "source", "--format=json", "--no-call-analysis=all", "--no-resolve", "--all-packages",
            "--config=" + str(RULES / "osv.toml")]
    if os.environ.get("OSV_ALLOW_ONLINE") != "1":
        args.append("--offline")
        database = os.environ.get("OSV_DATABASE_DIR", "/data/osv")
        revision = os.environ.get("OSV_DATABASE_REVISION", "")
        if not os.path.isabs(database) or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", revision):
            return outcome("error", "Configure an absolute OSV database directory and its snapshot revision.")
        env["OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY"] = database
        version += "; database=" + revision
    args.extend("--lockfile=" + str(p) for p in locks)
    result = run_tool(args, cwd=directory, timeout=max(0.001, 60 - (time.monotonic() - started)), include_stderr=False, env=env)
    if result.status == "timeout":
        return outcome("timeout", "OSV-Scanner exceeded its time limit.")
    if result.status != "ok" or result.code not in (0, 1):
        return outcome("error", "OSV-Scanner failed or exceeded its output limit.")
    try:
        report = json.loads(result.output)
        records = report["results"]
        if not isinstance(records, list):
            raise ValueError("Invalid report")
        if not records and result.code == 0:
            return outcome("skipped", "OSV-Scanner reported no resolved dependency packages.")
        findings = []
        covered = set()
        for record in records:
            path, _ = location(record["source"]["path"], 1, source)
            if source / path not in locks:
                raise ValueError("Unexpected source")
            covered.add(source / path)
            if not isinstance(record["packages"], list) or not record["packages"]:
                raise ValueError("Missing packages")
            for package in record["packages"]:
                info = package["package"]
                name, release, ecosystem = (info[k] for k in ("name", "version", "ecosystem"))
                for value in (name, release, ecosystem):
                    if not isinstance(value, str) or not value or len(value) > 100 or any(ord(c) < 32 for c in value):
                        raise ValueError("Invalid package")
                vulns = package.get("vulnerabilities", [])
                if not isinstance(vulns, list):
                    raise ValueError("Invalid advisories")
                for vuln in vulns:
                    advisory = vuln["id"]
                    if not isinstance(advisory, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", advisory):
                        raise ValueError("Invalid advisory")
                    evidence = f"{ecosystem}:{name}@{release}; https://osv.dev/{advisory}"
                    if len(evidence) > 240:
                        raise ValueError("Oversized evidence")
                    findings.append(Finding(id="scan-1", source="osv_scanner", rule_id=advisory,
                        severity="unknown", title="Dependency has a known vulnerability",
                        evidence={"kind": "dependency", "value": evidence, "path": path, "line": None, "bbox": None}))
        if covered != set(locks) or bool(findings) != (result.code == 1):
            raise ValueError("Exit code disagrees")
        return outcome("ok", None, normalize(findings))
    except (ValueError, KeyError, TypeError, OSError):
        return outcome("error", "OSV-Scanner returned an invalid or incomplete report.")
