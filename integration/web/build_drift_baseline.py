"""Build a private aggregate drift reference from the frozen development split.

This does not choose a model or threshold. It scores only the pre-existing
validation role and writes five-bin counts, never text or row predictions.
"""

import argparse
import json
from pathlib import Path

from integration.web.monitoring import BUCKETS, SIZE_BUCKETS, bucket

ROOT = Path(__file__).resolve().parents[2]
FROZEN_MODEL = ROOT / "message/reports/repair-0.12.0-model.json"


def build(model_dir, data_dir):
    from message.data import read_csv
    from message.deliverable1_preflight import validate
    from message.model import MessageModel

    frozen = json.loads(FROZEN_MODEL.read_text())
    preflight = validate(data_dir, frozen["dataset_sha256"], frozen["split_manifest_sha256"])
    model = MessageModel(model_dir)
    if model.manifest["model_sha256"] != frozen["model_sha256"]:
        raise ValueError("The drift reference must use selected message 0.12.0")
    rows = read_csv(Path(data_dir) / "splits/validation.csv")
    scores = model.scores([row["text"] for row in rows], length_sorted=True)
    counts = {"score": [0] * 5, "size": [0] * 5}
    for row, score in zip(rows, scores, strict=True):
        size = len(json.dumps({"text": row["text"]}, separators=(",", ":")).encode())
        counts["size"][bucket(size, SIZE_BUCKETS)] += 1
        counts["score"][bucket(score, BUCKETS)] += 1
    if len(rows) < 30:
        raise ValueError("Insufficient frozen reference rows")
    return {
        "schema_version": 1,
        "source": "frozen_message_0.12.0_validation_distribution",
        "dataset_sha256": preflight["dataset_sha256"],
        "split_manifest_sha256": preflight["split_manifest_sha256"],
        "model_sha256": model.manifest["model_sha256"],
        "rows": len(rows),
        "routes": {"message": counts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Write a new private baseline outside the repository")
    result = build(args.model_dir, args.data_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        output.chmod(0o600)
        json.dump(result, stream, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"status": "written", "rows": result["rows"], "path": str(output)}))


if __name__ == "__main__":
    main()
