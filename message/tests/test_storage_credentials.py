import os
import sys
from types import ModuleType

import pytest

from message.publish import ENDPOINT, REMOTE, authenticated_storage


@pytest.mark.parametrize("failure", [False, True])
def test_storage_keeps_credentials_in_memory_and_restores_environment(
    tmp_path, monkeypatch, failure
):
    config = ModuleType("dvc.config")
    config.Config = lambda **kwargs: {
        "remote": {"dagshub": {"url": REMOTE, "endpointurl": ENDPOINT}}
    }
    monkeypatch.setitem(sys.modules, "dvc.config", config)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "prior-access")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "prior-session")
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED", raising=False)
    before = {
        key: os.environ.get(key)
        for key in [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_EC2_METADATA_DISABLED",
        ]
    }

    def operation():
        with authenticated_storage(tmp_path, "Hanzala-Shadow", "fixture-secret"):
            assert (
                os.environ["AWS_ACCESS_KEY_ID"]
                == os.environ["AWS_SECRET_ACCESS_KEY"]
                == "fixture-secret"
            )
            assert "AWS_SESSION_TOKEN" not in os.environ
            assert os.environ["AWS_EC2_METADATA_DISABLED"] == "true"
            assert list(tmp_path.rglob("*")) == []
            if failure:
                raise RuntimeError("Upload failed")

    if failure:
        with pytest.raises(RuntimeError, match="Upload failed"):
            operation()
    else:
        operation()
    assert {key: os.environ.get(key) for key in before} == before
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.parametrize("change", ["endpoint", "username", "local"])
def test_storage_rejects_redirected_endpoint_or_local_credentials(tmp_path, monkeypatch, change):
    config = ModuleType("dvc.config")
    config.Config = lambda **kwargs: {
        "remote": {
            "dagshub": {
                "url": REMOTE,
                "endpointurl": "https://example.invalid" if change == "endpoint" else ENDPOINT,
            }
        }
    }
    monkeypatch.setitem(sys.modules, "dvc.config", config)
    if change == "local":
        (tmp_path / ".dvc").mkdir()
        (tmp_path / ".dvc/config.local").write_text("preserve-existing")
    before = dict(os.environ)
    with pytest.raises(ValueError):
        with authenticated_storage(
            tmp_path, "another-user" if change == "username" else "Hanzala-Shadow", "fixture-secret"
        ):
            pytest.fail("Unexpected authenticated operation")
    assert dict(os.environ) == before
    if change == "local":
        assert (tmp_path / ".dvc/config.local").read_text() == "preserve-existing"
