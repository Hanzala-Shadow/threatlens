"""Static permission analysis through a dedicated private MobSF instance."""
import hashlib
import ipaddress
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from contracts.models import Finding
from scanner.adapters.repository import normalize
from scanner.schemas import Check
from scanner.runner import run_tool

VERSION = "4.4.2"
MAX_REPORT = 2 * 1024 * 1024


def private_url(value):
    parsed = urlsplit(value)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("Invalid private endpoint")
    if parsed.hostname not in ("localhost", "mobsf"):
        address = ipaddress.ip_address(parsed.hostname or "")
        networks = ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128")
        if not any(address in ipaddress.ip_network(network) for network in networks):
            raise ValueError("Endpoint must be private")
    _ = parsed.port
    return value.rstrip("/")


def post(client, url, deadline, **kwargs):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise httpx.TimeoutException("Deadline exceeded")
    with client.stream("POST", url, timeout=remaining, **kwargs) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            if time.monotonic() >= deadline:
                raise httpx.TimeoutException("Deadline exceeded")
            data.extend(chunk)
            if len(data) > MAX_REPORT:
                raise ValueError("Report limit")
    result = json.loads(data)
    if not isinstance(result, dict) or "error" in result:
        raise ValueError("Invalid report")
    return result


def scan(artifact, work_dir):
    """A worker process also bounds blocked HTTP calls and upload writes."""
    env = {key: os.environ[key] for key in ("MOBSF_URL", "MOBSF_API_KEY") if key in os.environ}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    result = run_tool([sys.executable, "-m", "scanner.adapters.mobsf", str(artifact)],
                      cwd=work_dir, timeout=185, include_stderr=False, env=env)
    if result.status == "timeout":
        return Check(tool="mobsf", version=None, status="timeout",
                     message="MobSF exceeded its time limit; verify cleanup in the private instance."), []
    try:
        if result.status != "ok" or result.code != 0:
            raise ValueError("Worker failed")
        data = json.loads(result.output)
        check = Check.model_validate(data["check"])
        if check.tool != "mobsf":
            raise ValueError("Unexpected check")
        findings = [Finding.model_validate(value) for value in data["findings"]]
        if check.status != "ok" and findings:
            raise ValueError("Invalid failure")
        return check, findings
    except (ValueError, TypeError, KeyError):
        return Check(tool="mobsf", version=None, status="error",
                     message="MobSF worker failed; verify cleanup in the private instance."), []


def scan_api(artifact, work_dir):
    version = None

    def outcome(status, message, findings=None):
        return Check(tool="mobsf", version=version, status=status, message=message), findings or []

    endpoint, key = os.environ.get("MOBSF_URL"), os.environ.get("MOBSF_API_KEY")
    if not endpoint or not key:
        return outcome("error", "Private MobSF endpoint and API key are not configured.")
    try:
        endpoint = private_url(endpoint)
    except ValueError:
        return outcome("error", "MobSF must use a configured private HTTP endpoint.")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with artifact.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    checksum = md5.hexdigest()
    deadline = time.monotonic() + 180
    findings = []
    status, message = "ok", None
    uploaded = False
    with httpx.Client(headers={"Authorization": key}, trust_env=False, follow_redirects=False) as client:
        try:
            uploaded = True
            with artifact.open("rb") as stream:
                upload = post(client, endpoint + "/api/v1/upload", deadline,
                              files={"file": ("artifact.apk", stream, "application/vnd.android.package-archive")})
            if upload.get("hash") != checksum or upload.get("scan_type") != "apk":
                raise ValueError("Upload mismatch")
            post(client, endpoint + "/api/v1/scan", deadline, data={"hash": checksum})
            report = post(client, endpoint + "/api/v1/report_json", deadline, data={"hash": checksum})
            if report.get("md5") != checksum or report.get("sha256") != sha256.hexdigest() or report.get("version") != "v" + VERSION:
                raise ValueError("Report provenance mismatch")
            version = VERSION
            permissions = report["permissions"]
            if not isinstance(permissions, dict):
                raise ValueError("Invalid permissions")
            for permission, details in permissions.items():
                if not isinstance(permission, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{0,199}", permission):
                    raise ValueError("Invalid permission")
                protection = details["status"]
                if protection not in ("dangerous", "normal", "signature", "signatureOrSystem", "unknown"):
                    raise ValueError("Invalid protection level")
                if protection not in ("dangerous", "unknown"):
                    continue
                findings.append(Finding(id="scan-1", source="mobsf", rule_id=permission,
                    severity="medium" if protection == "dangerous" else "unknown",
                    title=("APK requests a dangerous Android permission" if protection == "dangerous"
                           else "APK requests an Android permission with unknown protection level"),
                    evidence={"kind": "permission", "value": permission,
                              "path": "AndroidManifest.xml", "line": None, "bbox": None}))
        except httpx.TimeoutException:
            status, message = "timeout", "MobSF exceeded its time limit."
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError):
            status, message = "error", "MobSF failed or returned an invalid static report."
        finally:
            if uploaded:
                try:
                    cleanup = post(client, endpoint + "/api/v1/delete_scan", time.monotonic() + 5, data={"hash": checksum})
                    if cleanup.get("deleted") not in ("yes", "Scan not found in Database"):
                        raise ValueError("Cleanup not confirmed")
                except (httpx.HTTPError, ValueError, OSError):
                    status, message = "error", "MobSF scan cleanup could not be confirmed."
    return outcome(status, message, normalize(findings) if status == "ok" else [])


if __name__ == "__main__":
    check, findings = scan_api(Path(sys.argv[1]), Path.cwd())
    print(json.dumps({"check": check.model_dump(), "findings": [value.model_dump() for value in findings]}))
