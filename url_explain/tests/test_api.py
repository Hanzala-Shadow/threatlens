import socket

import pytest
from fastapi.testclient import TestClient

from url_explain.app import URL_ROUTE, create_app

IDS = {
    "schema_version": "1.0",
    "job_id": "11111111-1111-4111-8111-111111111111",
    "request_id": "22222222-2222-4222-8222-222222222222",
}


class Model:
    version = "fixture-1"
    threshold = 0.6

    def score(self, url):
        return 0.6 if "/Review" in url else 0.2


@pytest.fixture
def client():
    with TestClient(create_app(model_loader=Model)) as api:
        yield api


def post_url(client, url):
    return client.post(URL_ROUTE, json={**IDS, "input": {"url": url}})


def test_scores_offline_at_threshold_and_redacts_evidence(client, monkeypatch):
    def unexpected_network(*args, **kwargs):
        pytest.fail("Classification attempted DNS or a connection")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_network)
    assert client.get("/healthz").json() == {"status": "ok"}
    response = post_url(client, " HTTPS://LOGIN.example.invalid/Review?private=1#fragment ")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["label"] == "suspicious"
    assert result["findings"][0]["evidence"]["value"] == "https://login.example.invalid/Review"
    assert post_url(client, "https://example.invalid/").json()["result"]["findings"] == []


@pytest.mark.parametrize("url", [
    "example.invalid", "https://name:password@example.invalid", "https://bad_host.invalid",
    "http://[::1]junk", "http://example.invalid/\tpath", "https://example.invalid/%xx",
])
def test_bad_url(client, url):
    response = post_url(client, url)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_INPUT"


def test_limits_and_strict_fields(client):
    assert post_url(client, "https://example.invalid/" + "a" * 2048).status_code == 413
    response = client.post(URL_ROUTE, json={**IDS, "input": {"url": "http://example.invalid", "extra": 0}})
    assert response.status_code == 422


def test_missing_model():
    with TestClient(create_app(model_loader=lambda: None)) as client:
        assert client.get("/healthz").status_code == 503
        response = post_url(client, "https://example.invalid")
        assert response.status_code == 200
        assert response.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
