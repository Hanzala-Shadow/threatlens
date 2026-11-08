"""Export portable message schemas for service compatibility checks."""

import json
from pathlib import Path

from contracts.models import MessageRequest, MessageResponse


def export():
    root = Path(__file__).parent
    for name, model in [("message-request", MessageRequest), ("message-response", MessageResponse)]:
        (root / f"{name}.schema.json").write_text(
            json.dumps(model.model_json_schema(), indent=2) + "\n"
        )


if __name__ == "__main__":
    export()
