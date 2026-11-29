import json

import pytest
from fastapi.testclient import TestClient

from url_explain.c8_serving import load_c8
from url_explain.app import create_app
from url_explain.model import load_model


EXPECTED = 0.9959543943405152


class C8Model:
    threshold = EXPECTED
    max_tokens = 512


class Frame:
    def __init__(self, record):
        self.record = record

    def to_dict(self, *, orient):
        assert orient == "records"
        return [self.record]


class Predictor:
    def __init__(self, saved=None, record=None):
        self.saved = saved or C8Model()
        self.record = record or {"phishing_probability": 0.997, "warning": True}
        self.inputs = []

    def unwrap_python_model(self):
        return self.saved

    def predict(self, frame):
        self.inputs.append(frame)
        return Frame(self.record)


@pytest.fixture
def artifact(tmp_path):
    (tmp_path / "MLmodel").write_text("flavors: {}\n")
    code = tmp_path / "code"
    code.mkdir()
    (code / "c8_mlflow_loader.py").write_text("# fixture\n")
    return tmp_path


def test_registered_artifact_scores_normalized_url(artifact):
    predictor = Predictor()
    model = load_c8(artifact, pyfunc_loader=lambda path: predictor, frame_factory=dict)
    assert model.version == "c8-urlbert-mixture-v1"
    assert model.threshold == EXPECTED
    assert model.score("https://example.invalid/") == 0.997
    assert predictor.inputs == [{"normalized_url": ["https://example.invalid/"]}] * 2


def test_mismatched_artifact_threshold_is_rejected(artifact):
    class Changed(C8Model):
        threshold = 0.8

    with pytest.raises(ValueError, match="frozen mixture"):
        load_c8(artifact, pyfunc_loader=lambda path: Predictor(saved=Changed()), frame_factory=dict)


@pytest.mark.parametrize("record", [
    {"phishing_probability": 1.2, "warning": True},
    {"phishing_probability": 0.997, "warning": False},
    {"phishing_probability": 0.997},
])
def test_invalid_predictions_fail_closed(artifact, record):
    with pytest.raises(ValueError):
        load_c8(artifact, pyfunc_loader=lambda path: Predictor(record=record), frame_factory=dict)


def test_loader_recognizes_c8_directory(artifact, monkeypatch):
    marker = object()
    monkeypatch.setattr("url_explain.c8_serving.load_c8", lambda directory: marker)
    assert load_model(artifact) is marker


def test_c8_adapter_uses_existing_url_api(artifact):
    model = load_c8(artifact, pyfunc_loader=lambda path: Predictor(), frame_factory=dict)
    with TestClient(create_app(model_loader=lambda: model)) as client:
        response = client.post("/v1/url/classify", json={
            "schema_version": "1.0",
            "job_id": "11111111-1111-4111-8111-111111111111",
            "request_id": "22222222-2222-4222-8222-222222222222",
            "input": {"url": "https://example.invalid/"},
        })
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["model_version"] == "c8-urlbert-mixture-v1"
    assert result["threshold"] == EXPECTED
    assert result["label"] == "suspicious"


def test_configured_c8_failure_does_not_fall_back_to_lexical(artifact, monkeypatch):
    def reject(directory):
        raise ValueError("bad")

    monkeypatch.setenv("URL_MODEL_DIR", str(artifact))
    monkeypatch.setattr("url_explain.c8_serving.load_c8", reject)
    with TestClient(create_app()) as client:
        assert client.get("/healthz").status_code == 503


def test_threshold_matches_committed_report():
    from pathlib import Path

    report = Path(__file__).resolve().parents[1] / "reports" / "phase-c8-comparison-v1.json"
    assert json.loads(report.read_text())["cutoffs"]["0.1%"]["mixture"]["cutoff"] == EXPECTED
