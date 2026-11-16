"""Ensure the offline wheel lock describes exactly the checked-in dependencies."""
from pathlib import Path
import re
import sys


def versions(path, hashed=False):
    result = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        package, *options = line.split()
        name, version = package.split("==")
        if hashed and (len(options) != 1 or not re.fullmatch(r"--hash=sha256:[0-9a-f]{64}", options[0])):
            raise ValueError("Missing wheel hash")
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in result:
            raise ValueError("Duplicate dependency")
        result[normalized] = version
    return result


def verify(original, generated):
    if versions(original) != versions(generated, hashed=True):
        raise ValueError("Prepared wheels do not match the checked-in lockfile")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
