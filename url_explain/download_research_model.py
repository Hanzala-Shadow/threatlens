"""Restore a checksum-verified research model from the team's DagsHub bucket."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

OWNER = "Hanzala-Shadow"
BUCKET = "threatlens"


def read_json(client, key):
    body = client.get_object(Bucket=BUCKET, Key=key)["Body"]
    try:
        return json.loads(body.read())
    finally:
        body.close()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def destination(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe artifact path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path escapes output root")
    return path


def main():
    import boto3
    from botocore.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available model IDs")
    parser.add_argument("--model", help="Model ID from --list")
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args()
    if not args.list and not args.model:
        parser.error("Specify --list or --model")
    token = os.environ.get("DAGSHUB_USER_TOKEN")
    if not token:
        raise ValueError("Set DAGSHUB_USER_TOKEN to your own authorized DagsHub token")
    client = boto3.client(
        "s3", endpoint_url=f"https://dagshub.com/api/v1/repo-buckets/s3/{OWNER}",
        aws_access_key_id=token, aws_secret_access_key=token,
        config=Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 2}),
    )
    catalog = read_json(client, "research-v1/catalog.json")
    if catalog["destination"] != f"{OWNER}/{BUCKET}":
        raise ValueError("Unexpected catalog destination")
    models = {model["id"]: model for model in catalog["models"]}
    if args.list:
        for name, model in models.items():
            print(f"{name}  {model['status']}")
        return
    if args.model not in models or not models[args.model]["files"]:
        raise ValueError("Unknown model or incomplete fitted artifact")
    model = models[args.model]
    manifest = read_json(client, f"research-v1/models/{args.model}/manifest.json")
    if manifest["id"] != args.model or len(model["files"]) != len(manifest["files"]):
        raise ValueError("Model manifest differs from catalog")
    root = args.output_root.resolve()
    for relative, record in zip(model["files"], manifest["files"], strict=True):
        if catalog["verified_objects"].get(record["key"], {}).get("sha256") != record["sha256"]:
            raise ValueError("Artifact digest differs from verified catalog")
        path = destination(root, relative)
        if path.exists():
            if path.stat().st_size != record["bytes"] or checksum(path) != record["sha256"]:
                raise ValueError(f"Existing file differs: {relative}")
            print(f"Verified existing {relative}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=path.parent)
        os.close(descriptor)
        try:
            client.download_file(BUCKET, record["key"], temporary)
            staged = Path(temporary)
            if staged.stat().st_size != record["bytes"] or checksum(staged) != record["sha256"]:
                raise ValueError("Downloaded artifact checksum mismatch")
            os.replace(staged, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(f"Restored {relative}")


if __name__ == "__main__":
    main()
