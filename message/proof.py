"""Exercise the real service over HTTP using controlled text, email, and image inputs."""

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont

from contracts.models import MessageRequest, MessageResponse
from message.data import write_json
from message.images import OCR_DETECTOR, OCR_RECOGNIZER

JOB = "11111111-1111-4111-8111-111111111111"
REQUEST = "22222222-2222-4222-8222-222222222222"
DEMO_URL = "https://example.invalid/demo"


def request(payload=None):
    url = (
        "http://127.0.0.1:8011/healthz"
        if payload is None
        else ("http://127.0.0.1:8011/v1/message/analyze")
    )
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def run(model, ocr, output):
    output = Path(output).resolve()
    jobs = output / "jobs" / JOB
    jobs.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1000, 650), "white")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except OSError:
        font = ImageFont.load_default(size=36)
    draw = ImageDraw.Draw(image)
    draw.text((40, 40), "Urgent: verify your account", fill="black", font=font)
    draw.text((40, 100), "Confirm your password today", fill="black", font=font)
    qr = qrcode.make(DEMO_URL).convert("RGB")
    image.paste(qr, (550, 250))
    image.save(jobs / ("a" * 32), format="PNG")
    qr.save(jobs / ("b" * 32), format="PNG")
    Image.new("RGB", (400, 300), "white").save(jobs / ("c" * 32), format="PNG")
    email = EmailMessage()
    email["Subject"] = "Controlled hyperlink example"
    email.set_content('<a href="https://login.example.invalid/">Meeting notes</a>', subtype="html")
    (jobs / ("d" * 32)).write_bytes(email.as_bytes())
    env = {
        **os.environ,
        "JOBS_ROOT": str(jobs.parent),
        "MESSAGE_MODEL_DIR": str(Path(model).resolve()),
        "OCR_DET_DIR": str(Path(ocr).resolve() / OCR_DETECTOR),
        "OCR_REC_DIR": str(Path(ocr).resolve() / OCR_RECOGNIZER),
    }
    process = subprocess.Popen(
        [
            os.sys.executable,
            "-m",
            "uvicorn",
            "message.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8011",
        ],
        env=env,
    )
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Service exited before proof")
            try:
                health_status, health = request()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("Service startup timed out")
        if health_status != 200:
            raise RuntimeError("Required model or image dependency is unavailable")
        cases = {
            "text": {"kind": "text", "text": "Team meeting at noon."},
            "eml": {"kind": "eml", "artifact_id": "d" * 32},
            "screenshot": {"kind": "image", "artifact_id": "a" * 32},
            "qr_only": {"kind": "image", "artifact_id": "b" * 32},
            "blank": {"kind": "image", "artifact_id": "c" * 32},
            "missing": {"kind": "image", "artifact_id": "e" * 32},
        }
        report = {
            "health": health,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "cases": {},
        }
        for name, value in cases.items():
            payload = {
                "schema_version": "1.0",
                "job_id": JOB,
                "request_id": REQUEST,
                "input": value,
            }
            MessageRequest.model_validate(payload)
            status, result = request(payload)
            MessageResponse.model_validate(result)
            report["cases"][name] = {"http_status": status, "response": result}
        screenshot = report["cases"]["screenshot"]["response"]
        assert screenshot["status"] == "ok", screenshot
        assert "verify" in screenshot["result"]["extracted_text"].lower()
        assert any(
            link["url"] == DEMO_URL and link["origin"] == "qr"
            for link in screenshot["result"]["links"]
        )
        assert screenshot["result"]["text_regions"]
        qr_result = report["cases"]["qr_only"]["response"]
        assert qr_result["status"] == "partial", qr_result
        assert qr_result["result"]["message_score"] is None
        assert report["cases"]["blank"]["response"]["error"]["code"] == "NO_USABLE_CONTENT"
        assert report["cases"]["missing"]["response"]["error"]["code"] == "ARTIFACT_NOT_FOUND"
        assert report["cases"]["eml"]["response"]["result"]["links"][0]["origin"] == "email_href"
        write_json(output / "service-proof.json", report)
        print(
            json.dumps(
                {name: value["response"]["status"] for name, value in report["cases"].items()},
                indent=2,
            )
        )
    finally:
        process.terminate()
        process.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/proof"))
    args = parser.parse_args()
    run(args.model, args.ocr, args.output)
