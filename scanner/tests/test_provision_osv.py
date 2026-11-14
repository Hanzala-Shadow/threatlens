import hashlib
import io
import json
import zipfile

import httpx
import pytest

from scanner.provision_osv import provision


def test_snapshot_integrity_and_no_overwrite(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("GHSA-demo.json", json.dumps({"id": "GHSA-demo"}))
    data = buffer.getvalue()
    calls = []

    def handler(request):
        calls.append(request)
        headers = {"x-goog-generation": "123", "content-length": str(len(data))}
        return httpx.Response(200, headers=headers, content=data if request.method == "GET" else b"")

    destination = tmp_path / "snapshot"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        manifest = provision(destination, client, ["PyPI"])
        with pytest.raises(ValueError, match="never overwritten"):
            provision(destination, client, ["PyPI"])
    assert calls[1].url.params["generation"] == "123"
    entry = manifest["archives"][0]
    assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert (destination / entry["path"]).read_bytes() == data
    assert (destination / "SHA256SUMS").read_text() == f"{entry['sha256']}  {entry['path']}\n"
    assert json.loads((destination / "snapshot.json").read_text()) == manifest


@pytest.mark.parametrize("failure", ["generation", "size", "corrupt", "http"])
def test_failed_download_never_publishes_snapshot(tmp_path, failure):
    def handler(request):
        headers = {"x-goog-generation": "123", "content-length": "10"}
        if request.method == "GET":
            if failure == "generation":
                headers["x-goog-generation"] = "124"
            return httpx.Response(503 if failure == "http" else 200, headers=headers,
                                  content=b"short" if failure == "size" else b"not-a-zip!")
        return httpx.Response(200, headers=headers)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises((ValueError, zipfile.BadZipFile, httpx.HTTPStatusError)):
            provision(tmp_path / "snapshot", client, ["PyPI"])
    assert list(tmp_path.iterdir()) == []
