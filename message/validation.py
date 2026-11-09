"""Prepare an external SMS evaluation set and measure text and rendered OCR inputs."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import textwrap
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from message.data import group_rows, read_csv, write_csv, write_json
from message.evaluate import metrics
from message.extraction import TEXT_LIMIT, normalize
from message.images import OCR_DETECTOR, OCR_RECOGNIZER, PaddleExtractor, decode_image
from message.model import MessageModel, sha256

SOURCE = {
    "title": "SMS PHISHING DATASET FOR MACHINE LEARNING AND PATTERN RECOGNITION",
    "authors": "Sandhya Mishra and Devpriya Soni",
    "doi": "10.17632/f45bkkt8pr.1",
    "record": "https://data.mendeley.com/datasets/f45bkkt8pr/1",
    "download": "https://data.mendeley.com/public-api/zip/f45bkkt8pr/download/1",
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "csv_sha256": "649844f1c62a6b27e145eaf17a65f7010c56c390e11a794ea8329993a05ba71e",
}


def source_records(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE["csv_sha256"]:
        raise ValueError("Independent source checksum mismatch")
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(records) != 5971 or set(records[0]) != {"LABEL", "TEXT", "URL", "EMAIL", "PHONE"}:
        raise ValueError("Unexpected independent dataset schema or size")
    return records


def convert_records(records):
    """Preserve author labels; quarantine contradictions instead of relabelling spam."""
    seen, conflicts, counts = {}, set(), Counter()
    rejected = Counter()
    for record in records:
        label = record["LABEL"].strip().lower()
        if label not in {"ham", "smishing", "spam"}:
            raise ValueError("Unknown source label")
        counts[label] += 1
        text = normalize(record["TEXT"])
        if not text.strip() or len(text.encode()) > TEXT_LIMIT:
            rejected["empty_or_oversize"] += 1
            continue
        identifier = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()
        binary = {"ham": "0", "smishing": "1", "spam": "spam"}[label]
        if identifier in seen:
            rejected["duplicate"] += 1
            if seen[identifier]["label"] != binary:
                conflicts.add(identifier)
            continue
        seen[identifier] = {
            "message_id": identifier,
            "text": text,
            "label": binary,
            "source": "mendeley_sms_v1",
            "group_id": "",
        }
    return (
        sorted(
            (r for key, r in seen.items() if key not in conflicts), key=lambda r: r["message_id"]
        ),
        {
            "source_counts": dict(counts),
            "rejected": dict(rejected),
            "exact_conflicts": len(conflicts),
        },
    )


def exclude_overlap(reference, external):
    # Recompute combined groups so cross-source transitive duplicates are excluded too.
    combined = group_rows([dict(r) for r in reference] + [dict(r) for r in external])
    known = {r["group_id"] for r in combined[: len(reference)]}
    candidates = combined[len(reference) :]
    group_labels = {}
    for row in candidates:
        group_labels.setdefault(row["group_id"], set()).add(row["label"])
    contradictory = {group for group, labels in group_labels.items() if len(labels) > 1}
    clean = [r for r in candidates if r["group_id"] not in known | contradictory]
    return clean, {
        "reference_rows": len(reference),
        "overlapping_external_rows_removed": sum(r["group_id"] in known for r in candidates),
        "contradictory_external_groups_removed": len(contradictory),
        "contradictory_external_rows_removed": sum(
            r["group_id"] in contradictory for r in candidates
        ),
        "remaining_reference_group_overlap": 0,
        "method": "combined template groups; MinHash128 candidates; 5-word Jaccard >=0.85",
        "limitation": "Approximate campaign detection can miss near duplicates.",
    }


def download_csv(root):
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "Dataset_5971.csv"
    if not path.exists():
        request = urllib.request.Request(SOURCE["download"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            archive = response.read(2 * 1024 * 1024 + 1)
        if len(archive) > 2 * 1024 * 1024:
            raise ValueError("Independent archive exceeds size limit")
        with zipfile.ZipFile(io.BytesIO(archive)) as outer:
            nested = next(n for n in outer.namelist() if n.endswith("/Dataset_5971.zip"))
            with zipfile.ZipFile(io.BytesIO(outer.read(nested))) as inner:
                item = inner.getinfo("Dataset_5971.csv")
                if item.file_size > 2 * 1024 * 1024:
                    raise ValueError("Independent CSV exceeds size limit")
                raw = inner.read(item)
        source_records(raw)
        path.write_bytes(raw)
    return path


def render_screenshots(root, rows, per_class, font_path):
    """Select by content ID before scoring, one message per approximate campaign."""
    font = ImageFont.truetype(str(font_path), 24)
    selection, used = [], set()
    for label in ["0", "1"]:
        selected = 0
        for row in sorted(rows, key=lambda r: r["message_id"]):
            text = " ".join(row["text"].split())
            if row["label"] != label or row["group_id"] in used:
                continue
            if not 40 <= len(text) <= 500 or sum(ord(c) < 128 for c in text) / len(text) < 0.95:
                continue
            selected += 1
            used.add(row["group_id"])
            wrapped = textwrap.wrap(text, width=43, break_long_words=True, break_on_hyphens=False)
            for style in ["light_png", "dark_jpeg"]:
                background, foreground = (
                    ("white", "black") if style == "light_png" else ("#171717", "#f2f2f2")
                )
                image = Image.new("RGB", (720, max(320, 80 + 36 * len(wrapped))), background)
                draw = ImageDraw.Draw(image)
                for line, value in enumerate(wrapped):
                    draw.text((32, 32 + 36 * line), value, font=font, fill=foreground)
                extension = "png" if style == "light_png" else "jpg"
                relative = f"screenshots/{row['message_id']}-{style}.{extension}"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path, **({"quality": 80} if extension == "jpg" else {}))
                selection.append(
                    {
                        "message_id": row["message_id"],
                        "group_id": row["group_id"],
                        "label": int(label),
                        "text": text,
                        "path": relative,
                        "style": style,
                        "sha256": sha256(path),
                        "width": image.width,
                        "height": image.height,
                    }
                )
            if selected == per_class:
                break
        if selected != per_class:
            raise ValueError("Not enough independent eligible screenshot messages")
    write_json(root / "screenshots.json", selection)
    return {
        "images": len(selection),
        "unique_messages": len(used),
        "font_sha256": sha256(font_path),
    }


def prepare(root, reference_path, per_class, font_path):
    root = Path(root)
    if per_class < 1:
        raise ValueError("Screenshot sample size must be positive")
    if (root / "manifest.json").exists():
        raise ValueError("Use a new directory to preserve a frozen validation set")
    raw = download_csv(root)
    rows, conversion = convert_records(source_records(raw.read_bytes()))
    clean, overlap = exclude_overlap(read_csv(reference_path), rows)
    binary = [r for r in clean if r["label"] in {"0", "1"}]
    spam = [r for r in clean if r["label"] == "spam"]
    write_csv(root / "messages.csv", binary)
    write_csv(root / "ordinary-spam.csv", spam)
    screenshots = render_screenshots(root, binary, per_class, font_path)
    manifest = {
        "source": SOURCE,
        "conversion": conversion,
        "overlap_check": overlap,
        "reference_sha256": sha256(reference_path),
        "binary_class_counts": dict(Counter(r["label"] for r in binary)),
        "binary_groups": len({r["group_id"] for r in binary}),
        "ordinary_spam_rows": len(spam),
        "messages_sha256": sha256(root / "messages.csv"),
        "ordinary_spam_sha256": sha256(root / "ordinary-spam.csv"),
        "screenshots_sha256": sha256(root / "screenshots.json"),
        "screenshots": screenshots,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "use": "External evaluation only; never fit vectorizer, model, or threshold on these rows.",
        "label_review": "Source-author labels; no independent human reannotation has been claimed.",
        "limitations": [
            "Historical SMS; does not establish modern email or multilingual accuracy.",
            "Author labels are based on collection sources; ambiguous labels need adjudication.",
            "Rendered screenshots measure controlled OCR, not real phone capture quality.",
            "Two renderings of each message are paired observations, not independent messages.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def passes(result, targets):
    return (
        all(
            value is not None and value >= minimum
            for value, minimum in [
                (result["precision"], targets["precision_minimum"]),
                (result["recall"], targets["recall_minimum"]),
            ]
        )
        and result["false_positive_rate"] is not None
        and (result["false_positive_rate"] <= targets["false_positive_rate_maximum"])
    )


def evaluate(root, model_path, ocr_path, output, training_data=None, device="cpu"):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError("Use a new report path to preserve evaluation history")
    manifest = json.loads((root / "manifest.json").read_text())
    for name, key in [
        ("messages.csv", "messages_sha256"),
        ("ordinary-spam.csv", "ordinary_spam_sha256"),
        ("screenshots.json", "screenshots_sha256"),
    ]:
        if sha256(root / name) != manifest[key]:
            raise ValueError("Frozen evaluation data checksum mismatch")
    model = MessageModel(model_path) if device == "cpu" else MessageModel(model_path, device=device)
    overlap_manifest = None
    if "post_fit_evaluation" in manifest:
        from message.external import verify_postfit

        if training_data is None:
            raise ValueError("Post-fit evaluation requires the frozen training data")
        overlap_manifest = verify_postfit(root, manifest, model.manifest, training_data)
    elif model.manifest["dataset_sha256"] != manifest["reference_sha256"]:
        if training_data is None:
            raise ValueError("Overlap reference does not match this model's training corpus")
        training_data = Path(training_data)
        overlap_manifest = sha256(training_data / "splits/manifest.json")
        training_manifest = json.loads((training_data / "splits/manifest.json").read_text())
        references = set(training_manifest["evaluation_references"].values())
        expected = {manifest["messages_sha256"], manifest["ordinary_spam_sha256"]}
        if (
            overlap_manifest != model.manifest["split_manifest_sha256"]
            or sha256(training_data / "processed/messages.csv") != model.manifest["dataset_sha256"]
            or not expected <= references
            or training_manifest["group_overlap"] != 0
        ):
            raise ValueError("Broader training overlap evidence does not match this frozen set")
    threshold = model.manifest["threshold"]
    rows = read_csv(root / "messages.csv")
    text_scores = model.scores([row["text"] for row in rows], length_sorted=True)
    text_metrics = metrics([int(r["label"]) for r in rows], text_scores, threshold)
    predictions_root = root / "predictions" / model.manifest["model_version"]
    if predictions_root.exists():
        raise ValueError("Predictions for this model version already exist; preserve the first run")
    write_json(
        predictions_root / "text.json",
        [
            {"message_id": r["message_id"], "label": int(r["label"]), "score": score}
            for r, score in zip(rows, text_scores, strict=True)
        ],
    )
    ocr = PaddleExtractor(Path(ocr_path) / OCR_DETECTOR, Path(ocr_path) / OCR_RECOGNIZER)
    images = json.loads((root / "screenshots.json").read_text())
    predictions, errors, characters, durations = [], 0, 0, []
    for item in images:
        path = root / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError("Frozen screenshot checksum mismatch")
        started = time.perf_counter()
        regions = ocr.extract(decode_image(path.read_bytes()))
        text = "\n".join(region.text for region in regions)
        score = model.score(text).score if text.strip() else None
        duration = (time.perf_counter() - started) * 1000
        expected, observed = (" ".join(t.lower().split()) for t in [item["text"], text])
        errors += edit_distance(expected, observed)
        characters += len(expected)
        durations.append(duration)
        predictions.append(
            {
                "message_id": item["message_id"],
                "label": item["label"],
                "style": item["style"],
                "score": score,
                "extracted_text": text,
                "duration_ms": duration,
                "boxes": [region.bbox for region in regions],
            }
        )
    write_json(predictions_root / "ocr.json", predictions)
    screenshot_metrics = metrics(
        [r["label"] for r in predictions],
        [r["score"] if r["score"] is not None else 1 - r["label"] for r in predictions],
        threshold,
    )
    spam = read_csv(root / "ordinary-spam.csv")
    spam_flagged = sum(
        score >= threshold for score in model.scores([r["text"] for r in spam], length_sorted=True)
    )
    targets = json.loads(Path("message/acceptance.json").read_text())
    all_scored = all(r["score"] is not None for r in predictions)
    report = {
        "model_version": model.manifest["model_version"],
        "model_sha256": model.manifest["model_sha256"],
        "threshold": threshold,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_manifest_sha256": sha256(root / "manifest.json"),
        "training_overlap_manifest_sha256": overlap_manifest,
        "dataset_id": manifest.get("dataset_id", "mendeley_sms_v1"),
        "benchmark_role": manifest.get("benchmark_role")
        or (
            "additional post-fit external source"
            if "post_fit_evaluation" in manifest
            else "new source-reviewed group holdout"
            if manifest.get("frozen_for_model_version") == model.manifest["model_version"]
            else ("observed regression set" if training_data else "external evaluation")
        ),
        "dataset": manifest,
        "text": text_metrics,
        "screenshots": screenshot_metrics,
        "ocr": {
            "version": ocr.version,
            "normalized_character_error_rate": errors / max(1, characters),
            "edit_errors": errors,
            "reference_characters": characters,
            "unscored_images": sum(r["score"] is None for r in predictions),
            "median_ms": float(np.median(durations)),
            "p95_ms": float(np.percentile(durations, 95)),
            "metric_note": (
                "Empty OCR counted as an incorrect classification; CER ignores case and whitespace."
            ),
        },
        "ordinary_spam": {
            "rows": len(spam),
            "flagged": spam_flagged,
            "note": "Challenge set only; no binary phishing ground truth assigned.",
        },
        "targets": targets,
        "text_targets_met": passes(text_metrics, targets),
        "screenshot_targets_met": all_scored and passes(screenshot_metrics, targets),
        "acceptance_status": "pending_independent_label_review"
        if (passes(text_metrics, targets) and all_scored and passes(screenshot_metrics, targets))
        else "failed_numerical_targets",
    }
    if device == "cuda":
        report["scoring_compute"] = model.scoring_compute()
    write_json(output, report)
    return report


def track_evaluation(path, model_run_id):
    import mlflow

    path = Path(path)
    report = json.loads(path.read_text())
    if report.get("mlflow_run_id"):
        return report["mlflow_run_id"]
    mlflow.set_tracking_uri("https://dagshub.com/Hanzala-Shadow/threatlens.mlflow")
    mlflow.set_experiment("message-validation")
    dataset_id = report.get("dataset_id", "mendeley_sms_v1")
    with mlflow.start_run(run_name=f"{report['model_version']}-{dataset_id}") as run:
        report["mlflow_run_id"] = run.info.run_id
        mlflow.log_params(
            {
                "model_run_id": model_run_id,
                "model_sha256": report["model_sha256"],
                "threshold": report["threshold"],
                "source_commit": report["source_commit"],
                "dataset_manifest_sha256": report["dataset_manifest_sha256"],
                "dataset_id": dataset_id,
                "benchmark_role": report.get("benchmark_role", "external evaluation"),
            }
        )
        for channel in ["text", "screenshots"]:
            mlflow.log_metrics(
                {
                    f"{channel}_{key}": value
                    for key, value in report[channel].items()
                    if isinstance(value, (int, float))
                }
            )
        mlflow.log_metric(
            "ocr_character_error_rate", report["ocr"]["normalized_character_error_rate"]
        )
        mlflow.set_tag("acceptance_status", report["acceptance_status"])
        write_json(path, report)
        mlflow.log_artifact(str(path), artifact_path="evaluation")
    return report["mlflow_run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--root", type=Path, default=Path("data/independent"))
    prep.add_argument("--reference", type=Path, default=Path("data/processed/messages.csv"))
    prep.add_argument("--per-class", type=int, default=30)
    prep.add_argument(
        "--font", type=Path, default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--root", type=Path, default=Path("data/independent"))
    evaluation.add_argument("--model", type=Path, default=Path("artifacts/message-0.1.0"))
    evaluation.add_argument("--ocr", type=Path, default=Path("artifacts/ocr"))
    evaluation.add_argument("--training-data", type=Path)
    evaluation.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    evaluation.add_argument(
        "--output", type=Path, default=Path("artifacts/independent-validation.json")
    )
    args = parser.parse_args()
    result = (
        prepare(args.root, args.reference, args.per_class, args.font)
        if args.command == "prepare"
        else (
            evaluate(args.root, args.model, args.ocr, args.output, args.training_data, args.device)
        )
    )
    print(json.dumps(result, indent=2, allow_nan=False))
