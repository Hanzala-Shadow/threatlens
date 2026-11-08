"""Download named official mobile OCR checkpoints outside Git and record hashes."""

import argparse
import shutil
from pathlib import Path

from message.data import write_json
from message.images import OCR_DETECTOR, OCR_RECOGNIZER, PaddleExtractor
from message.model import sha256


def provision(destination):
    from paddleocr import PaddleOCR

    PaddleOCR(
        text_detection_model_name=OCR_DETECTOR,
        text_recognition_model_name=OCR_RECOGNIZER,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=2,
    )
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoints = {}
    for name in [OCR_DETECTOR, OCR_RECOGNIZER]:
        source = Path.home() / ".paddlex/official_models" / name
        if not source.is_dir():
            raise ValueError(f"Official checkpoint directory not found: {name}")
        target = destination / name
        shutil.copytree(source, target, dirs_exist_ok=True)
        checkpoints[name] = {
            str(p.relative_to(target)): sha256(p) for p in sorted(target.rglob("*")) if p.is_file()
        }
    write_json(
        destination / "checkpoints.json",
        {
            "extractor_version": PaddleExtractor.version,
            "checkpoints": checkpoints,
            "source": "Official PaddleOCR mobile models downloaded by paddleocr==3.3.2",
        },
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/ocr"))
    args = parser.parse_args()
    print(provision(args.output))
