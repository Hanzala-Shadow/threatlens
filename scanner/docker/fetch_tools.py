"""Fetch checksum-pinned official Linux amd64 tools during the image build."""
import hashlib
from pathlib import Path
import subprocess
import tarfile

TOOLS = {
    "clamav.deb": ("https://www.clamav.net/downloads/production/clamav-1.5.4.linux.x86_64.deb",
        "28d6efc5b4423e7830c3559339552eb53870a9eac51ac4efb37d60530d329886"),
    "gitleaks.tar.gz": ("https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz",
        "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"),
    "osv-scanner": ("https://github.com/google/osv-scanner/releases/download/v2.3.0/osv-scanner_linux_amd64",
        "e774e5770c31d60745c067be5f69bf3b46641b6d0e0ed87fd65e569cda35dc50"),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    cache = Path("/build-inputs/tools")
    for name, (url, expected) in TOOLS.items():
        output = cache / name
        if digest(output) != expected:
            raise ValueError("Tool checksum mismatch: " + name)
    subprocess.run(["dpkg-deb", "--extract", str(cache / "clamav.deb"), "/tools"], check=True)
    destination = Path("/tools/usr/local/bin")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(cache / "gitleaks.tar.gz") as archive:
        (destination / "gitleaks").write_bytes(archive.extractfile("gitleaks").read())
    (destination / "osv-scanner").write_bytes((cache / "osv-scanner").read_bytes())
    for name in ("gitleaks", "osv-scanner"):
        (destination / name).chmod(0o755)


if __name__ == "__main__":
    main()
