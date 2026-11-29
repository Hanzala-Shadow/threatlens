import pytest

from scanner.docker.check_wheels import verify
from scanner.docker.prepare import wheel_checksum


@pytest.mark.parametrize("failure", [None, "version", "hash", "missing", "duplicate"])
def test_prepared_wheels_match_repository_locks(tmp_path, failure):
    original, prepared = tmp_path / "original", tmp_path / "prepared"
    original.write_text("example_package==1.0\n")
    line = "example-package==1.0 --hash=sha256:" + "a" * 64 + "\n"
    if failure == "version":
        line = line.replace("==1.0", "==2.0")
    elif failure == "hash":
        line = "example-package==1.0\n"
    elif failure == "missing":
        line = ""
    elif failure == "duplicate":
        line += line
    prepared.write_text(line)
    if failure:
        with pytest.raises(ValueError):
            verify(original, prepared)
    else:
        verify(original, prepared)


def test_simple_index_checksum_requires_exact_wheel_and_digest():
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"files": [
                {"filename": "other.whl", "hashes": {"sha256": "b" * 64}},
                {"filename": "wanted.whl", "hashes": {"sha256": "a" * 64}},
            ]}

    class Client:
        def get(self, url, *, headers):
            assert url == "https://pypi.org/simple/example-package/"
            assert headers["Accept"] == "application/vnd.pypi.simple.v1+json"
            return Response()

    assert wheel_checksum(Client(), "example-package", "wanted.whl") == "a" * 64
    with pytest.raises(ValueError, match="checksum"):
        wheel_checksum(Client(), "example-package", "missing.whl")
