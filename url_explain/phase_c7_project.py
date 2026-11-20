"""Project pinned PhreshPhish training shards over HTTP without reading HTML."""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .phase_a_dataset_audit import metadata, read_json

ROOT = Path("artifacts/phase-c7")
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"
COLUMNS = ["sha256", "url", "label", "date"]


class RangeReader(io.RawIOBase):
    def __init__(self, session, url, size):
        self.session, self.url, self.size, self.position = session, url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if end <= start:
            return b""
        requested = f"bytes={start}-{end-1}"
        with self.session.get(self.url, headers={"Range": requested}, timeout=(20, 60), stream=True) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{self.size}":
                raise IOError(f"Unexpected range response: {response.status_code}, {response.headers.get('Content-Range')}")
            data = response.content
        if len(data) != end - start:
            raise IOError("Incomplete byte range")
        self.position = end
        return data


def project(item):
    name = Path(item["path"]).name
    output = ROOT / "projection" / name
    if output.exists():
        pq.ParquetFile(output)
        return
    local = ROOT / name
    if local.exists():
        if metadata(local)["sha256"] != item["lfs"]["oid"]:
            raise ValueError("Local source digest differs from publisher")
        table = pq.read_table(local, columns=COLUMNS)
    else:
        address = f"https://huggingface.co/datasets/phreshphish/phreshphish/resolve/{REVISION}/{item['path']}?download=true"
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
            with RangeReader(session, address, item["size"]) as stream:
                file = pq.ParquetFile(stream, pre_buffer=True)
                table = file.read(columns=COLUMNS, use_threads=False)
    temporary = output.with_suffix(".partial")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(output)
    print(f"{name}: {table.num_rows:,} rows", flush=True)


def main():
    inventory = read_json(ROOT / "release-train-inventory.json")
    if len(inventory) != 56 or len({item["path"] for item in inventory}) != 56:
        raise ValueError("Expected all 56 pinned training shards")
    (ROOT / "projection").mkdir(exist_ok=True)
    failures = {}
    with ThreadPoolExecutor(max_workers=10) as workers:
        futures = [(item["path"], workers.submit(project, item)) for item in inventory]
        for path, future in futures:
            try:
                future.result()
            except (OSError, ValueError, requests.RequestException) as error:
                failures[path] = type(error).__name__
                print(f"{path} failed: {error}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} shards unavailable")


if __name__ == "__main__":
    main()
