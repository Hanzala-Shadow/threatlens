import json
from pathlib import Path

import pytest

from contracts.models import MessageRequest, MessageResponse


@pytest.mark.parametrize(
    "path", sorted(Path("contracts/examples").glob("*.json")), ids=lambda p: p.name
)
def test_checked_in_examples_match_contract(path):
    value = json.loads(path.read_text())
    model = MessageResponse if "operation" in value else MessageRequest
    model.model_validate(value)
