"""PNG/JPEG validation and independent PaddleOCR/OpenCV adapters."""

import io
import math
import threading
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError

from contracts.models import Link, TextRegion
from message.errors import AnalysisError
from message.extraction import PIXEL_LIMIT, Extraction, cap_text, links_in, unique_links, valid_url

OCR_DETECTOR = "PP-OCRv5_mobile_det"
OCR_RECOGNIZER = "en_PP-OCRv5_mobile_rec"
OCR_CONFIDENCE = 0.5


def box_from_polygon(polygon, width, height):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid polygon")
    lo = np.floor(points.min(axis=0)).astype(int)
    hi = np.ceil(points.max(axis=0)).astype(int)
    box = [max(0, int(lo[0])), max(0, int(lo[1])), min(width, int(hi[0])), min(height, int(hi[1]))]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("Empty polygon")
    return box


def decode_image(raw):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as probe:
                if probe.format not in {"PNG", "JPEG"}:
                    raise AnalysisError(
                        "UNSUPPORTED_INPUT", "Only PNG and JPEG are supported.", 422
                    )
                if probe.width * probe.height > PIXEL_LIMIT:
                    raise AnalysisError("LIMIT_EXCEEDED", "Image exceeds 20 megapixels.", 413)
                probe.verify()
            with Image.open(io.BytesIO(raw)) as image:
                return np.array(image.convert("RGB"))
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise AnalysisError("LIMIT_EXCEEDED", "Image exceeds decoded pixel limits.", 413) from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise AnalysisError("INVALID_INPUT", "Image is corrupt or unreadable.", 422) from None


class PaddleExtractor:
    version = f"paddleocr-3.3.2/{OCR_DETECTOR}/{OCR_RECOGNIZER}"

    def __init__(self, detection_dir, recognition_dir):
        from paddleocr import PaddleOCR

        self._lock = threading.Lock()
        self.engine = PaddleOCR(
            text_detection_model_name=OCR_DETECTOR,
            text_detection_model_dir=str(detection_dir),
            text_recognition_model_name=OCR_RECOGNIZER,
            text_recognition_model_dir=str(recognition_dir),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            cpu_threads=2,
            enable_mkldnn=False,
        )

    def extract(self, rgb):
        height, width = rgb.shape[:2]
        with self._lock:
            pages = list(self.engine.predict(rgb[:, :, ::-1].copy()))
        regions = []
        for page in pages:
            payload = page.json
            if callable(payload):
                payload = payload()
            payload = payload.get("res", payload)
            for text, confidence, polygon in zip(
                payload["rec_texts"], payload["rec_scores"], payload["rec_polys"], strict=True
            ):
                confidence = float(confidence)
                if not math.isfinite(confidence) or not OCR_CONFIDENCE <= confidence <= 1:
                    continue
                if text.strip():
                    regions.append(
                        TextRegion(
                            text=text,
                            confidence=confidence,
                            bbox=box_from_polygon(polygon, width, height),
                        )
                    )
        return sorted(regions, key=lambda r: (r.bbox[1], r.bbox[0]))


class QRExtractor:
    def __init__(self):
        import cv2

        self.cv2 = cv2
        self.version = f"opencv-{cv2.__version__}/QRCodeDetector"

    def extract(self, rgb):
        detector = self.cv2.QRCodeDetector()
        ok, decoded, points, _ = detector.detectAndDecodeMulti(rgb)
        if not ok:
            payload, polygon, _ = detector.detectAndDecode(rgb)
            return [(payload, polygon)] if payload else []
        return [(text, polygon) for text, polygon in zip(decoded, points, strict=True) if text]


def extract_image(raw, ocr, qr):
    rgb = decode_image(raw)
    result = Extraction()
    height, width = rgb.shape[:2]
    result.ocr_version = ocr.version if ocr else "paddleocr-unavailable"
    result.qr_version = qr.version if qr else "opencv-unavailable"
    try:
        if ocr is None:
            raise RuntimeError("OCR unavailable")
        result.regions = ocr.extract(rgb)
        result.text = cap_text("\n".join(r.text for r in result.regions), result.warnings)
        for region in result.regions:
            result.links.extend(links_in(region.text, "ocr", region.bbox))
    except Exception:
        result.warnings.append("OCR extraction is unavailable or failed.")
    try:
        if qr is None:
            raise RuntimeError("QR unavailable")
        for payload, polygon in qr.extract(rgb):
            if valid_url(payload):
                bbox = box_from_polygon(polygon, width, height) if polygon is not None else None
                result.links.append(Link(url=payload, origin="qr", bbox=bbox))
            else:
                result.warnings.append("A non-HTTP(S) or malformed QR payload was not scored.")
    except Exception:
        result.warnings.append("QR extraction is unavailable or failed.")
    result.links = unique_links(result.links, result.warnings)
    return result
