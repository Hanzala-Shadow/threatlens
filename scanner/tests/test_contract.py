import json
from pathlib import Path

import pytest
from scanner.schemas import ScanRequest, ScanResponse

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,model", [("scanner-request", ScanRequest), ("scanner-response", ScanResponse)])
def test_exported_contract_is_current(name, model):
    assert json.loads((ROOT / "contract" / (name + ".schema.json")).read_text()) == model.model_json_schema()


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.json")))
def test_handoff_examples_follow_contract(path):
    body = json.loads(path.read_text())
    (ScanResponse if "operation" in body else ScanRequest).model_validate(body)
