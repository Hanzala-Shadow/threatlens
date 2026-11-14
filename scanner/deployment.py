"""Fail closed on missing tools, mutable online mode or unverified database snapshots."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from scanner.adapters import clamav, mobsf, osv, repository
from scanner.runner import run_tool


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def snapshot_file(root, name):
    target = root / name
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink() or not target.is_file():
        raise ValueError("Invalid snapshot member")
    return target


def verify_snapshots(metadata_path=None):
    if os.environ.get("OSV_ALLOW_ONLINE") == "1":
        raise ValueError("Online advisory mode is not allowed in deployment")
    root = Path(os.environ["OSV_DATABASE_DIR"])
    manifest = json.loads((root / "snapshot.json").read_text())
    identity = json.dumps(manifest["archives"], sort_keys=True, separators=(",", ":")).encode()
    revision = "sha256-" + hashlib.sha256(identity).hexdigest()
    if manifest["revision"] != revision or os.environ["OSV_DATABASE_REVISION"] != revision:
        raise ValueError("OSV snapshot revision mismatch")
    if sorted(a["ecosystem"] for a in manifest["archives"]) != sorted(["PyPI", "npm", "crates.io", "Go", "RubyGems"]):
        raise ValueError("Incomplete OSV ecosystem coverage")
    for archive in manifest["archives"]:
        if archive["path"] != "osv-scanner/" + archive["ecosystem"] + "/all.zip":
            raise ValueError("Invalid OSV snapshot layout")
        if checksum(snapshot_file(root, archive["path"])) != archive["sha256"]:
            raise ValueError("OSV snapshot checksum mismatch")
    verify_clam_snapshot(metadata_path)


def verify_clam_snapshot(metadata_path=None):
    root = Path(os.environ["CLAMAV_DATABASE_DIR"])
    metadata = json.loads((metadata_path or Path(__file__).parent / "tool-versions.json").read_text())["clamav"]
    if os.environ["CLAMAV_DATABASE_REVISION"] != metadata["database_daily_revision"]:
        raise ValueError("ClamAV snapshot revision mismatch")
    for name, expected in metadata["database_files"].items():
        if checksum(snapshot_file(root, name)) != expected:
            raise ValueError("ClamAV snapshot checksum mismatch")


def verify_tools():
    commands = [
        (repository.version_command("semgrep", os.environ["SEMGREP_BIN"]), lambda text: repository.version_matches("semgrep", text)),
        ([os.environ["GITLEAKS_BIN"], "version"], lambda text: text.strip() == repository.VERSIONS["gitleaks"]),
        ([os.environ["OSV_SCANNER_BIN"], "--version"], lambda text: bool(re.search(r"\bosv-scanner version: " + re.escape(osv.VERSION) + r"(?:\s|$)", text))),
        ([sys.executable, str(Path(__file__).with_name("clamd_version.py")), os.environ["CLAMD_SOCKET"]]
         if os.environ.get("CLAMD_SOCKET") else [os.environ["CLAMSCAN_BIN"], "--database=" + os.environ["CLAMAV_DATABASE_DIR"], "--version"],
         lambda text: text.startswith("ClamAV " + clamav.VERSION + "/" + os.environ["CLAMAV_DATABASE_REVISION"] + "/")),
    ]
    env = {"PATH": "/opt/semgrep/bin:/opt/api/bin:/usr/local/bin:/usr/bin:/bin",
        "SEMGREP_SEND_METRICS": "off", "SEMGREP_ENABLE_VERSION_CHECK": "0"}
    for args, matches in commands:
        result = run_tool(args, cwd=Path("/tmp"), timeout=30, max_output=8192, include_stderr=False, env=env)
        if result.status != "ok" or result.code != 0 or not matches(result.output):
            raise ValueError("Pinned scanner tool is unavailable")


def main():
    try:
        if os.getuid() == 0:
            raise ValueError("Non-root execution required")
        os.umask(0o077)
        verify_snapshots()
        verify_tools()
        if not os.environ.get("MOBSF_API_KEY") or mobsf.private_url(os.environ["MOBSF_URL"]) != "http://mobsf:8000":
            raise ValueError("Private MobSF configuration required")
        if not Path(os.environ["JOBS_ROOT"]).is_dir():
            raise ValueError("Read-only jobs mount required")
    except (OSError, ValueError, KeyError, TypeError):
        print("Scanner startup verification failed; check pinned tools and snapshot configuration.", file=sys.stderr)
        raise SystemExit(1) from None
    os.environ["SCANNER_DEPLOYMENT_READY"] = "1"
    os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "scanner.app:app", "--host", "0.0.0.0",
        "--port", "8012", "--workers", "1", "--limit-concurrency", "16", "--backlog", "16",
        "--timeout-keep-alive", "5", "--no-access-log"])


if __name__ == "__main__":
    main()
