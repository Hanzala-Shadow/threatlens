"""Publish existing research weights to the verified private DagsHub bucket."""
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    import boto3
    from botocore.exceptions import ClientError

    token = os.environ["DAGSHUB_USER_TOKEN"]
    client = boto3.client("s3", endpoint_url="https://dagshub.com/api/v1/repo-buckets/s3/l232509",
                          aws_access_key_id=token, aws_secret_access_key=token)
    bucket = "threatlens-url-artifacts"
    client.head_bucket(Bucket=bucket)
    report_dir = Path("url_explain/reports")
    evidence = json.loads((report_dir / "research-artifact-inventory-v1.json").read_text())
    verified = {}
    for artifact in evidence["files"]:
        path = Path(artifact["path"])
        digest = sha256(path)
        if digest != artifact["sha256"]:
            raise ValueError("Local artifact changed")
        key = "research-v1/objects/" + digest + "/" + path.name
        try:
            client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
            client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
        body = client.get_object(Bucket=bucket, Key=key)["Body"]
        remote_digest = hashlib.sha256()
        try:
            for chunk in iter(lambda: body.read(1024 * 1024), b""):
                remote_digest.update(chunk)
        finally:
            body.close()
        if remote_digest.hexdigest() != digest:
            raise ValueError("Remote artifact checksum mismatch")
        verified[artifact["path"]] = {"key": key, "sha256": digest, "bytes": path.stat().st_size,
                                    "status": "UPLOADED_READBACK_SHA256_VERIFIED"}
        (report_dir / "dagshub-publication-v1.json").write_text(json.dumps(verified, indent=2))
        print(f"Verified {path.as_posix()}", flush=True)
    for model in evidence["models"]:
        key = "research-v1/models/" + model["id"] + "/manifest.json"
        payload = {**model, "files": [verified[name] for name in model["files"]]}
        encoded = json.dumps(payload, indent=2).encode()
        client.put_object(Bucket=bucket, Key=key, Body=encoded, ContentType="application/json")
        if client.get_object(Bucket=bucket, Key=key)["Body"].read() != encoded:
            raise ValueError("Remote manifest differs")
    print("All model manifests verified", flush=True)


if __name__ == "__main__":
    main()
