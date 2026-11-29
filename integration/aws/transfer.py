"""Transfer only the ThreatLens runtime inputs to a single EC2 host.

Run ``check`` and ``send`` on the owner's machine. Run ``prepare-host`` after
the files arrive on the EC2 host. No AWS credentials or model files enter Git.
"""

import argparse
import json
import os
import re
import secrets
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = Path.home() / "threatlens-private"
CODE = ("contracts", "message", "url_explain", "scanner", "integration")
PRIVATE_INPUTS = (
    (ROOT / "artifacts/message-0.12.0", "message-0.12.0"),
    (ROOT / "artifacts/ocr", "ocr"),
    (PRIVATE / "url", "url"),
    (PRIVATE / "container-wheels/message", "container-wheels/message"),
    (PRIVATE / "scanner/build-inputs", "scanner/build-inputs"),
    (PRIVATE / "scanner/clamav-2026-11-28", "scanner/clamav-2026-11-28"),
    (PRIVATE / "scanner/osv-2026-11-28", "scanner/osv-2026-11-28"),
    (PRIVATE / "scanner/apk-fixtures", "scanner/apk-fixtures"),
)


def require_files(checks):
    missing = [str(path) for path in checks if not path.is_file()]
    if missing:
        raise SystemExit("Missing required transfer inputs:\n" + "\n".join(missing))


def check_local():
    require_files(
        (
            ROOT / "pyproject.toml",
            ROOT / "artifacts/message-0.12.0/manifest.json",
            ROOT / "artifacts/ocr/checkpoints.json",
            PRIVATE / "url/MLmodel",
            PRIVATE / "container-wheels/message/requirements-linux.lock",
            PRIVATE / "scanner/build-inputs/SHA256.json",
            PRIVATE / "scanner/clamav-2026-11-28/main.cvd",
            PRIVATE / "scanner/clamav-2026-11-28/daily.cvd",
            PRIVATE / "scanner/osv-2026-11-28/snapshot.json",
            PRIVATE / "scanner/apk-fixtures/adbsms.apk",
        )
    )
    for folder in CODE:
        if not (ROOT / folder).is_dir():
            raise SystemExit(f"Missing runtime source directory: {folder}")
    print("Runtime source and private transfer inputs are present.")


def send(remote, identity):
    check_local()
    if not re.fullmatch(r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+", remote):
        raise SystemExit("Remote must be a user@hostname or user@IPv4 address")
    identity = identity.expanduser().resolve()
    require_files((identity,))
    ssh = ["ssh", "-i", str(identity), "-o", "IdentitiesOnly=yes"]
    remote_shell = "ssh -i " + shlex.quote(str(identity)) + " -o IdentitiesOnly=yes"
    destinations = ["threatlens-runtime", "threatlens-private"]
    destinations += [f"threatlens-runtime/{name}" for name in CODE]
    destinations += [f"threatlens-private/{name}" for _, name in PRIVATE_INPUTS]
    subprocess.run(ssh + [remote, "mkdir -p -- " + " ".join(destinations)], check=True)
    excludes = [
        "--exclude=__pycache__/",
        "--exclude=.pytest_cache/",
        "--exclude=.ruff_cache/",
        "--exclude=*.pyc",
        "--exclude=.venv/",
    ]
    for name in CODE:
        subprocess.run(
            ["rsync", "-a", *excludes, "-e", remote_shell,
             str(ROOT / name) + "/", f"{remote}:threatlens-runtime/{name}/"],
            check=True,
        )
    subprocess.run(
        ["rsync", "-a", "-e", remote_shell, str(ROOT / "pyproject.toml"),
         f"{remote}:threatlens-runtime/"],
        check=True,
    )
    for source, destination in PRIVATE_INPUTS:
        subprocess.run(
            ["rsync", "-a", "-e", remote_shell, str(source) + "/",
             f"{remote}:threatlens-private/{destination}/"],
            check=True,
        )
    print("Transfer complete. On the host run: python3 integration/aws/transfer.py prepare-host")


def prepare_host():
    private = Path.home() / "threatlens-private"
    require_files(
        (
            private / "message-0.12.0/manifest.json",
            private / "ocr/checkpoints.json",
            private / "url/MLmodel",
            private / "container-wheels/message/requirements-linux.lock",
            private / "scanner/build-inputs/SHA256.json",
            private / "scanner/clamav-2026-11-28/main.cvd",
            private / "scanner/osv-2026-11-28/snapshot.json",
        )
    )
    osv = json.loads((private / "scanner/osv-2026-11-28/snapshot.json").read_text())
    tools = json.loads((ROOT / "scanner/tool-versions.json").read_text())
    env = private / "runtime.env"
    entries = {
        "MESSAGE_WHEELHOUSE": private / "container-wheels/message",
        "MESSAGE_MODEL_DIR_HOST": private / "message-0.12.0",
        "OCR_DIR_HOST": private / "ocr",
        "URL_MODEL_DIR_HOST": private / "url",
        "JOBS_DIRECTORY_HOST": private / "jobs",
        "SCANNER_BUILD_INPUTS": private / "scanner/build-inputs",
        "JOBS_DIRECTORY": private / "jobs",
        "OSV_SNAPSHOT": private / "scanner/osv-2026-11-28",
        "OSV_DATABASE_REVISION": osv["revision"],
        "CLAMAV_SNAPSHOT": private / "scanner/clamav-2026-11-28",
        "CLAMAV_DATABASE_REVISION": tools["clamav"]["database_daily_revision"],
        "MOBSF_API_KEY": secrets.token_urlsafe(48),
    }
    # Containers use dedicated UIDs and need to traverse their read-only mounts.
    (private / "jobs").mkdir(mode=0o755, exist_ok=True)
    try:
        descriptor = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit(f"Existing private configuration left untouched: {env}") from None
    with os.fdopen(descriptor, "w") as stream:
        for key, value in entries.items():
            stream.write(f"{key}={value}\n")
    print(f"Created private Compose environment: {env} (mode 0600)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    transfer = subparsers.add_parser("send")
    transfer.add_argument("--remote", required=True, help="EC2 login, e.g. ubuntu@203.0.113.10")
    transfer.add_argument(
        "--identity", required=True, type=Path, help="Path to the EC2 SSH private key"
    )
    subparsers.add_parser("prepare-host")
    args = parser.parse_args()
    if args.command == "check":
        check_local()
    elif args.command == "send":
        send(args.remote, args.identity)
    else:
        prepare_host()


if __name__ == "__main__":
    main()
