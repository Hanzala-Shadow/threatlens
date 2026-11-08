import io
import json
from email.message import EmailMessage

import joblib
import numpy as np
import pytest
import qrcode
import sklearn
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from contracts.models import MessageResponse, TextRegion
from message.app import Runtime, create_app
from message.images import QRExtractor
from message.model import MessageModel, sha256

JOB = "11111111-1111-4111-8111-111111111111"
REQUEST = "22222222-2222-4222-8222-222222222222"
ARTIFACT = "a" * 32


@pytest.fixture
def model(tmp_path):
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    pipeline.fit(
        [
            "Team meeting tomorrow",
            "Project notes are ready",
            "Lunch at noon",
            "Urgent verify password account",
            "Confirm password suspended account",
            "Verify account credentials urgently",
        ],
        [0, 0, 0, 1, 1, 1],
    )
    directory = tmp_path / "model"
    directory.mkdir()
    joblib.dump(pipeline, directory / "pipeline.joblib")
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "model_version": "message-test-1",
                "threshold": 0.5,
                "positive_class": 1,
                "sklearn_version": sklearn.__version__,
                "model_sha256": sha256(directory / "pipeline.joblib"),
            }
        )
    )
    return MessageModel(directory)


def test_changed_preprocessing_is_rejected_before_loading(model, tmp_path):
    directory = tmp_path / "model"
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["preprocessing_sha256"] = "0" * 64
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="preprocessing"):
        MessageModel(directory)


class FixtureOCR:
    version = "fixture-ocr-1"

    def extract(self, rgb):
        return [TextRegion(text="Verify account password", bbox=[10, 10, 200, 40], confidence=0.98)]


@pytest.fixture
def runtime(tmp_path, model):
    return Runtime(tmp_path / "jobs", model=model, ocr=FixtureOCR(), qr=QRExtractor())


def body(kind="text", **values):
    return {
        "schema_version": "1.0",
        "job_id": JOB,
        "request_id": REQUEST,
        "input": {"kind": kind, **values},
    }


def save(runtime, raw):
    directory = runtime.jobs_root / JOB
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ARTIFACT
    path.write_bytes(raw)
    return path


def submit(runtime, payload):
    response = TestClient(create_app(runtime)).post("/v1/message/analyze", json=payload)
    MessageResponse.model_validate(response.json())
    return response


@pytest.mark.parametrize(
    "text,label",
    [
        ("Team meeting tomorrow", "low_risk"),
        ("Urgent verify password account", "suspicious"),
    ],
)
def test_real_pipeline_scores(runtime, text, label):
    response = submit(runtime, body(text=text))
    result = response.json()["result"]
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert result["message_score"]["label"] == label
    assert 0 <= result["message_score"]["score"] <= 1
    assert result["extractor_versions"] == {"ocr": None, "qr": None}
    assert result["text_regions"] == []


def test_threshold_equality_is_suspicious(runtime):
    score = runtime.model.score("account").score
    runtime.model.manifest["threshold"] = score
    assert runtime.model.score("account").label == "suspicious"


def test_html_email_href_and_attachments(runtime, monkeypatch):
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("Submitted URLs must never be fetched")

    monkeypatch.setattr(socket, "create_connection", no_network)
    message = EmailMessage()
    message["Subject"] = "Test"
    message.set_content(
        '<script>hidden</script><a href="https://login.example.invalid/">'
        "https://example.invalid/</a>",
        subtype="html",
    )
    message.add_attachment(
        b"untrusted", maintype="application", subtype="octet-stream", filename="sample.bin"
    )
    save(runtime, message.as_bytes())
    response = submit(runtime, body("eml", artifact_id=ARTIFACT)).json()
    assert response["status"] == "partial"
    assert response["result"]["extracted_text"] == "https://example.invalid/\n"
    assert response["result"]["links"][1]["origin"] == "email_href"
    assert response["result"]["links"][1]["url"] == "https://login.example.invalid/"
    assert "attachments" in " ".join(response["warnings"])


def qr_bytes():
    image = qrcode.make("https://example.invalid/demo").convert("RGB")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_real_qr_and_ocr_fixture(runtime):
    save(runtime, qr_bytes())
    result = submit(runtime, body("image", artifact_id=ARTIFACT)).json()["result"]
    assert result["text_regions"][0]["bbox"] == [10, 10, 200, 40]
    assert result["links"][0]["origin"] == "qr"
    assert result["links"][0]["bbox"] is not None


def test_attached_message_is_not_analyzed(runtime):
    message = EmailMessage()
    message["Subject"] = "Meeting"
    message.set_content("Team meeting tomorrow")
    attached = EmailMessage()
    attached["Subject"] = "Attachment"
    attached.set_content("Urgent verify password at https://attachment.example.invalid/")
    message.add_attachment(attached, filename="forwarded.eml")
    save(runtime, message.as_bytes())
    response = submit(runtime, body("eml", artifact_id=ARTIFACT)).json()
    assert response["status"] == "partial"
    assert "Urgent" not in response["result"]["extracted_text"]
    assert response["result"]["links"] == []


def test_qr_survives_ocr_failure(runtime):
    runtime.ocr = None
    save(runtime, qr_bytes())
    response = submit(runtime, body("image", artifact_id=ARTIFACT)).json()
    assert response["status"] == "partial"
    assert response["result"]["message_score"] is None
    assert response["result"]["links"][0]["origin"] == "qr"


def test_blank_image_not_low_risk(runtime):
    class EmptyOCR:
        version = "empty-ocr"

        def extract(self, rgb):
            return []

    runtime.ocr = EmptyOCR()
    stream = io.BytesIO()
    Image.new("RGB", (300, 300), "white").save(stream, format="PNG")
    save(runtime, stream.getvalue())
    response = submit(runtime, body("image", artifact_id=ARTIFACT)).json()
    assert response["status"] == "error"
    assert response["error"]["code"] == "NO_USABLE_CONTENT"


@pytest.mark.parametrize(
    "change",
    [
        {"unknown": "field"},
        {"job_id": JOB.upper().replace("1", "A", 1)},
        {"schema_version": "2.0"},
        {"input": {"kind": "text", "text": " "}},
        {"input": {"kind": "image", "artifact_id": "../secret"}},
        {"input": {"kind": "text", "text": "hello", "extra": True}},
        {"input": {"kind": "url", "url": "https://example.invalid/"}},
    ],
)
def test_strict_request(runtime, change):
    payload = body(text="hello") | change
    response = submit(runtime, payload)
    assert response.status_code == 422
    assert response.json()["status"] == "error"


def test_missing_model_is_partial_and_health_unavailable(runtime):
    runtime.model = None
    client = TestClient(create_app(runtime))
    assert client.get("/healthz").status_code == 503
    response = submit(runtime, body(text="hello"))
    assert response.json()["status"] == "partial"
    assert response.json()["result"]["message_score"] is None


def test_health_ready(runtime):
    assert TestClient(create_app(runtime)).get("/healthz").json() == {"status": "ok"}


@pytest.mark.parametrize("symlink", [False, True])
def test_missing_and_symlink_artifacts(runtime, tmp_path, symlink):
    if symlink:
        path = save(runtime, b"unused")
        path.unlink()
        target = tmp_path / "outside"
        target.write_text("secret")
        path.symlink_to(target)
    response = submit(runtime, body("image", artifact_id=ARTIFACT)).json()
    assert response["error"]["code"] == "ARTIFACT_NOT_FOUND"


def test_symlink_job_directory(runtime, tmp_path):
    runtime.jobs_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ARTIFACT).write_bytes(qr_bytes())
    (runtime.jobs_root / JOB).symlink_to(outside)
    response = submit(runtime, body("image", artifact_id=ARTIFACT)).json()
    assert response["error"]["code"] == "ARTIFACT_NOT_FOUND"


def test_corrupt_image(runtime):
    save(runtime, b"not an image")
    response = submit(runtime, body("image", artifact_id=ARTIFACT))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_INPUT"


def test_text_utf8_limit(runtime):
    response = submit(runtime, body(text="é" * (128 * 1024 + 1)))
    assert response.status_code == 413


def test_file_byte_limit(runtime):
    save(runtime, b"x" * (2 * 1024 * 1024 + 1))
    response = submit(runtime, body("eml", artifact_id=ARTIFACT))
    assert response.status_code == 413


def test_malformed_json_has_contract_envelope(runtime):
    client = TestClient(create_app(runtime))
    for raw in [b"[", b"null", b"[]", b'{"job_id": NaN}']:
        response = client.post(
            "/v1/message/analyze", content=raw, headers={"Content-Type": "application/json"}
        )
        MessageResponse.model_validate(response.json())
        assert response.status_code == 422


def test_checksum_and_version_rejected(model, tmp_path):
    directory = tmp_path / "model"
    path = directory / "pipeline.joblib"
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        MessageModel(directory)


def test_urls_unique_and_capped(runtime):
    text = " ".join(
        ["https://example.invalid/0"] * 2 + [f"https://example.invalid/{i}" for i in range(1, 25)]
    )
    result = submit(runtime, body(text=text)).json()
    assert len(result["result"]["links"]) == 20
    assert result["status"] == "partial"


def test_sanitized_finding(runtime):
    result = submit(
        runtime,
        body(
            text="Urgent verify password account token=secret123 "
            "user@example.invalid https://example.invalid/?key=secret"
        ),
    )
    findings = result.json()["result"]["findings"]
    assert findings
    evidence = findings[0]["evidence"]["value"]
    assert "secret123" not in evidence and "user@example.invalid" not in evidence
    assert "?key=secret" not in evidence


def test_nonfinite_response_is_rejected():
    from contracts.models import MessageScore

    with pytest.raises(ValueError):
        MessageScore(model_version="test", score=float("nan"), threshold=0.5, label="low_risk")


def test_polygon_uses_original_pixels():
    from message.images import box_from_polygon

    assert box_from_polygon(np.array([[1.2, 2.7], [20.8, 10.2]]), 100, 100) == [1, 2, 21, 11]
