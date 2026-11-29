"""Prepare verified Linux amd64 wheels and tools for an offline Docker build."""

import argparse
import email
import json
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from scanner.docker.fetch_tools import TOOLS, digest


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def wheel_checksum(client, name, filename):
    response = client.get(
        f"https://pypi.org/simple/{name}/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    response.raise_for_status()
    matches = [
        item.get("hashes", {}).get("sha256")
        for item in response.json().get("files", [])
        if item.get("filename") == filename
    ]
    if len(matches) != 1 or not matches[0] or not re.fullmatch(r"[0-9a-f]{64}", matches[0]):
        raise ValueError("Missing or ambiguous PyPI wheel checksum")
    return matches[0]


def wheels(lock, destination, client):
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "pip",
        "--isolated",
        "download",
        "--index-url",
        "https://pypi.org/simple",
        "--timeout",
        "120",
        "--retries",
        "3",
        "--no-deps",
        "--only-binary=:all:",
        "--implementation",
        "cp",
        "--python-version",
        "3.11",
        "--abi",
        "cp311",
        "--abi",
        "abi3",
        "--abi",
        "none",
    ]
    for platform in [
        "manylinux2014_x86_64",
        "manylinux_2_17_x86_64",
        "manylinux_2_28_x86_64",
        "manylinux_2_34_x86_64",
        "manylinux_2_35_x86_64",
        "manylinux_2_36_x86_64",
        "linux_x86_64",
    ]:
        command += ["--platform", platform]
    subprocess.run(command + ["-r", str(lock), "-d", str(destination)], check=True)
    expected = {}
    for line in lock.read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            expected[normalize(name)] = version
    found = {}
    for path in destination.glob("*.whl"):
        with zipfile.ZipFile(path) as archive:
            metadata = email.message_from_bytes(
                archive.read(
                    next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
                )
            )
        name, version = normalize(metadata["Name"]), metadata["Version"]
        if expected.get(name) != version:
            raise ValueError("Unexpected wheel in build inputs")
        checksum = wheel_checksum(client, name, path.name)
        if digest(path) != checksum:
            raise ValueError("PyPI wheel checksum mismatch")
        found[name] = f"{name}=={version} --hash=sha256:{checksum}"
    if set(found) != set(expected):
        raise ValueError("Incomplete wheelhouse")
    (destination / "requirements-linux.lock").write_text(
        "\n".join(found[name] for name in sorted(found)) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    with httpx.Client(trust_env=False, follow_redirects=True, timeout=120) as client:
        for name, source in [
            ("api", "requirements.lock"),
            ("semgrep", "requirements-semgrep.lock"),
        ]:
            wheels(root / source, output / name, client)
        tools = output / "tools"
        tools.mkdir(parents=True, exist_ok=True)

        def download_tool(item):
            name, (url, expected) = item
            path = tools / name
            if not path.exists() or digest(path) != expected:
                offset = path.stat().st_size if path.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()
                    resume = offset and response.status_code == 206
                    if resume and not response.headers.get("content-range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("Invalid resumed download")
                    with path.open("ab" if resume else "wb") as target:
                        for chunk in response.iter_bytes(1024 * 1024):
                            target.write(chunk)
            if digest(path) != expected:
                raise ValueError("Official tool checksum mismatch")
            print("Verified Linux tool:", name, flush=True)

        with ThreadPoolExecutor(max_workers=3) as downloads:
            list(downloads.map(download_tool, TOOLS.items()))
    manifest = {
        str(p.relative_to(output)): digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "SHA256.json"
    }
    (output / "SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("SCANNER_BUILD_INPUTS=" + str(output))


if __name__ == "__main__":
    main()
