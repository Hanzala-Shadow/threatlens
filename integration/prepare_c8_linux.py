"""Add Linux-compatible aliases for the registered C8 model's Windows paths."""

import argparse
import json
from pathlib import Path


ARTIFACTS = ("urlbert-tiny-v6", "urlbert-mixture-v1.safetensors")


def prepare(directory):
    root = Path(directory)
    manifest = root / "MLmodel"
    if not manifest.is_file() or not (root / "code" / "c8_mlflow_loader.py").is_file():
        raise ValueError("Expected the registered C8 MLflow model directory")
    contents = manifest.read_text(encoding="utf-8")
    for name in ARTIFACTS:
        if f"path: artifacts\\{name}" not in contents:
            raise ValueError(f"Expected the registered Windows artifact path for {name}")
        target = root / "artifacts" / name
        alias = root / f"artifacts\\{name}"
        if not target.exists():
            raise ValueError(f"Missing registered artifact: {name}")
        if alias.is_symlink():
            if alias.resolve() != target.resolve():
                raise ValueError(f"Incorrect existing alias: {name}")
        elif alias.exists():
            raise ValueError(f"Non-symlink alias already exists: {name}")
        else:
            alias.symlink_to(Path("artifacts") / name, target_is_directory=target.is_dir())
    return {"status": "ok", "aliases": len(ARTIFACTS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.model_dir)))


if __name__ == "__main__":
    main()
