"""Download official OSV ecosystem archives outside the request-serving process."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import httpx

ECOSYSTEMS = ("PyPI", "npm", "crates.io", "Go", "RubyGems")
ORIGIN = "https://osv-vulnerabilities.storage.googleapis.com"
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024


def provision(destination, client, ecosystems=ECOSYSTEMS):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Use a new snapshot directory; existing snapshots are never overwritten")
    if not ecosystems or len(set(ecosystems)) != len(ecosystems) or any(e not in ECOSYSTEMS for e in ecosystems):
        raise ValueError("Select supported, unique ecosystems")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".osv-download-", dir=destination.parent))
    try:
        archives = []
        for ecosystem in ecosystems:
            url = f"{ORIGIN}/{ecosystem}/all.zip"
            metadata = client.head(url)
            metadata.raise_for_status()
            generation = metadata.headers.get("x-goog-generation", "")
            if not generation.isdigit():
                raise ValueError("Official archive generation is missing")
            expected_size = int(metadata.headers["content-length"])
            if not 0 < expected_size <= MAX_ARCHIVE_BYTES:
                raise ValueError("Archive exceeds the download limit")
            relative = Path("osv-scanner") / ecosystem / "all.zip"
            archive = staging / relative
            archive.parent.mkdir(parents=True)
            digest, size = hashlib.sha256(), 0
            with client.stream("GET", url, params={"generation": generation}) as response:
                response.raise_for_status()
                if response.headers.get("x-goog-generation") != generation:
                    raise ValueError("Archive generation changed during download")
                with archive.open("xb") as output:
                    for chunk in response.iter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > expected_size:
                            raise ValueError("Archive exceeds its declared size")
                        digest.update(chunk)
                        output.write(chunk)
            if size != expected_size:
                raise ValueError("Archive download is incomplete")
            with zipfile.ZipFile(archive) as database:
                names = database.namelist()
                if not names or not any(n.endswith(".json") for n in names) or database.testzip() is not None:
                    raise ValueError("Archive contains invalid advisory data")
            archives.append({"ecosystem": ecosystem, "path": relative.as_posix(),
                "url": url, "generation": generation, "last_modified": metadata.headers.get("last-modified"),
                "bytes": size, "sha256": digest.hexdigest(), "entries": len(names)})
            print(f"Verified {ecosystem}: {size} bytes, SHA-256 {digest.hexdigest()}", flush=True)
        identity = json.dumps(archives, sort_keys=True, separators=(",", ":")).encode()
        revision = "sha256-" + hashlib.sha256(identity).hexdigest()
        manifest = {"schema_version": 1, "scanner_version": "2.3.0", "revision": revision,
            "downloaded_at": datetime.now(timezone.utc).isoformat(), "archives": archives}
        (staging / "snapshot.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staging / "SHA256SUMS").write_text("".join(f"{a['sha256']}  {a['path']}\n" for a in archives))
        for archive in staging.rglob("all.zip"):
            archive.chmod(0o444)
        staging.chmod(0o755)
        staging.rename(destination)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside Git for this snapshot")
    parser.add_argument("--ecosystems", nargs="+", choices=ECOSYSTEMS, default=ECOSYSTEMS)
    args = parser.parse_args()
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=60) as client:
        manifest = provision(args.output, client, args.ecosystems)
    print(f"OSV_DATABASE_DIR={args.output.resolve()}")
    print(f"OSV_DATABASE_REVISION={manifest['revision']}")


if __name__ == "__main__":
    main()
