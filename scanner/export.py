"""Export scanner-owned v1 schemas without changing shared message contracts."""
import json
from pathlib import Path
from scanner.schemas import ScanRequest, ScanResponse


def export():
    root = Path(__file__).with_name("contract")
    root.mkdir(exist_ok=True)
    for name, model in [("scanner-request", ScanRequest), ("scanner-response", ScanResponse)]:
        (root / (name + ".schema.json")).write_text(json.dumps(model.model_json_schema(), indent=2) + "\n")


if __name__ == "__main__":
    export()
