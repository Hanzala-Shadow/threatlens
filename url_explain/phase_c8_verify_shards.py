"""Verify all authenticated PhreshPhish training shards and their frozen projections."""
import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import requests

from .phase_a_dataset_audit import metadata, read_json
from .phase_c7_project import COLUMNS, REVISION, ROOT

OUT = Path("artifacts/phase-c8/integrity")
INVENTORY_HASH = "24878701da0c38f1d928171323607aa8b3474c933d9dc43e9afb4ca7fcbb2c0a"
STATUS = Path("url_explain/reports/phase-c8-shard-integrity-v1.json")


class CheckFailure(ValueError):
    """A verification problem with a message safe to record."""


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def local_original(item, roots):
    name = Path(item["path"]).name
    for root in roots:
        for path in (root / name, root / item["path"], root / "blobs" / item["lfs"]["oid"]):
            if path.is_file() and path.stat().st_size == item["size"]:
                return path
    return None


def download(item, target):
    url = f"https://huggingface.co/datasets/phreshphish/phreshphish/resolve/{REVISION}/{item['path']}?download=true"
    with requests.get(url, stream=True, timeout=(25, 60)) as response:
        if response.status_code != 200:
            raise CheckFailure(f"Original download returned HTTP {response.status_code}")
        count = 0
        with target.open("wb") as stream:
            for block in response.iter_content(1024 * 1024):
                count += len(block)
                if count > item["size"]:
                    raise CheckFailure("Download exceeds publisher byte length")
                stream.write(block)
        if count != item["size"]:
            raise CheckFailure("Download ended before publisher byte length")


def verify(item, roots, allow_transfer, state, frozen_projection):
    name = Path(item["path"]).name
    projection = ROOT / "projection" / name
    if metadata(projection) != frozen_projection:
        raise CheckFailure("Projection differs from Phase C.7 fingerprint")
    receipt = OUT / f"{name}.json"
    staged = OUT / f"{name}.download"
    expected = {"revision": REVISION, "publisher_sha256": item["lfs"]["oid"],
                "verified_bytes": item["size"], "projection": frozen_projection}
    if receipt.exists():
        saved = read_json(receipt)
        if not all(saved.get(key) == value for key, value in expected.items()) or saved.get("verified_rows") != state["projection_rows"]:
            raise CheckFailure("Existing parity receipt does not match frozen inputs")
        staged.unlink(missing_ok=True)
        state.update(original_sha256_verified=True, projection_parity_verified=True)
        return

    original = local_original(item, roots)
    if original is None and not allow_transfer:
        raise CheckFailure("No local original available. External transfer is pending authorization")
    if original is None:
        original = staged
        if not original.exists() or original.stat().st_size != item["size"]:
            download(item, original)
    observed = metadata(original)
    if (observed["sha256"], observed["bytes"]) != (item["lfs"]["oid"], item["size"]):
        if original == staged:
            staged.unlink()
        raise CheckFailure("Original SHA-256 or byte length differs from publisher")
    state["original_sha256_verified"] = True
    full = pq.read_table(original, columns=COLUMNS)
    projected = pq.read_table(projection, columns=COLUMNS)
    if full.num_rows != state["projection_rows"] or not full.equals(projected):
        raise CheckFailure("Projected fields differ from authenticated original")
    write_json(receipt, {**expected, "verified_rows": full.num_rows})
    state["projection_parity_verified"] = True
    if original == staged:
        staged.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", action="append", type=Path, default=[])
    parser.add_argument("--authorized-transfer", action="store_true",
                        help="Allow full-shard transfer only after explicit environment and transfer authorization")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "release-train-inventory.json"
    if metadata(path)["sha256"] != INVENTORY_HASH:
        raise CheckFailure("Pinned release inventory changed")
    inventory = read_json(path)
    if {item["path"] for item in inventory} != {f"data/train-{i:03}.parquet" for i in range(56)} or len(inventory) != 56:
        raise CheckFailure("Inventory must contain exactly the 56 publisher training shards")
    intake = read_json(Path("url_explain/reports/phase-c7-phreshphish-intake-v1.json"))
    frozen = {Path(item["path"]).name: item for item in intake["audited_shards"]}
    cache = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub"))
    repo = cache / "datasets--phreshphish--phreshphish"
    roots = [ROOT, *args.originals, repo/"snapshots"/REVISION, repo]
    audit = read_json(STATUS)
    audit["status"] = "BLOCKED"
    write_json(STATUS, audit)
    for item in inventory:
        name = Path(item["path"]).name
        entry = audit["shards"][name]
        evidence = frozen[name]
        if (not re.fullmatch(r"[a-f0-9]{64}", item["lfs"]["oid"])
                or item["lfs"]["size"] != item["size"]
                or evidence["publisher_sha256"] != item["lfs"]["oid"]):
            raise CheckFailure("Publisher metadata disagrees with frozen intake")
        entry["projection_rows"] = evidence["rows"]
        entry["projection_parity_verified"] = False
        try:
            verify(item, roots, args.authorized_transfer, entry, {k: evidence[k] for k in ("path", "sha256", "bytes")})
            entry.update(result="PASS", reason=None)
        except CheckFailure as error:
            entry.update(result="FAIL", reason=str(error))
        except (OSError, ValueError, requests.RequestException) as error:
            entry.update(result="FAIL", reason=f"{type(error).__name__} during transfer or local verification")
        print(f"{name} {entry['result']}", flush=True)
        entries = list(audit["shards"].values())
        for key in ("original_sha256_verified", "projection_parity_verified"):
            audit[key] = sum(row[key] for row in entries)
        audit["remaining_full_download_bytes"] = sum(row["bytes"] for row in entries if not row["projection_parity_verified"])
        write_json(STATUS, audit)
        if args.authorized_transfer and entry["result"] == "FAIL":
            # Keep at most one incomplete download for inspection or retry.
            break
    if audit["projection_parity_verified"] != 56 or audit["original_sha256_verified"] != 56:
        raise SystemExit(1)
    audit.update(status="PASS", reason=None)
    write_json(STATUS, audit)


if __name__ == "__main__":
    main()
