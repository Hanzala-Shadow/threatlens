"""Pull only the DVC references for the frozen message release benchmark."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/coverage-0.12.0"
EXPECTED_MANIFEST = "8a00d8bba049ac92d3fb770da5973d5d5dd12ecf970e1ff7f2f2dfadce0d0b0b"


def pull():
    subprocess.run(
        ["dvc", "pull", "data/coverage-0.12.0.dvc", "artifacts/message-0.12.0.dvc"],
        cwd=ROOT,
        check=True,
    )
    manifest_path = SNAPSHOT / "splits/manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != EXPECTED_MANIFEST:
        raise ValueError("Frozen release split manifest changed")
    manifest = json.loads(manifest_bytes)
    pointers = set()
    for reference in manifest.get("evaluation_references", {}):
        path = Path(reference)
        if len(path.parts) < 3 or path.parts[0] != "data" or ".." in path.parts:
            raise ValueError("Unexpected protected reference path")
        pointer = ROOT / "data" / f"{path.parts[1]}.dvc"
        if not pointer.is_file():
            raise ValueError("Missing protected reference DVC pointer")
        pointers.add(str(pointer.relative_to(ROOT)))
    if pointers:
        subprocess.run(["dvc", "pull", *sorted(pointers)], cwd=ROOT, check=True)


if __name__ == "__main__":
    pull()
