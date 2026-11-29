"""Check the pinned message wheelhouse and lock its exact bytes for offline builds."""

import argparse
import email
import hashlib
import re
import zipfile
from pathlib import Path


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def prepare(lock: Path, directory: Path) -> int:
    expected = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", " ")):
            name, version = line.split("==", 1)
            expected[normalize(name)] = version
    found = {}
    for wheel in sorted(directory.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            metadata_file = next(
                name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
            )
            metadata = email.message_from_bytes(archive.read(metadata_file))
        name, version = normalize(metadata["Name"]), metadata["Version"]
        if expected.get(name) != version or name in found:
            raise ValueError(f"Unexpected wheel: {wheel.name}")
        checksum = digest(wheel)
        found[name] = f"{name}=={version} --hash=sha256:{checksum}"
    if set(found) != set(expected):
        raise ValueError(f"Incomplete wheelhouse: {sorted(set(expected) - set(found))}")
    (directory / "requirements-linux.lock").write_text(
        "\n".join(found[name] for name in sorted(found)) + "\n", encoding="utf-8"
    )
    return len(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("message/requirements-ocr.lock"))
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    count = prepare(args.lock, args.directory)
    print(f"Locked {count} pinned message wheels for offline installation")


if __name__ == "__main__":
    main()
