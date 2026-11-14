"""Private request worker; never executes code contained in uploaded artifacts."""
import json
from pathlib import Path
import sys

from fastapi.responses import JSONResponse

from scanner import runner
from scanner.app import scan_sync
from scanner.schemas import ScanRequest


def main():
    directory = Path(sys.argv[1])
    runner.PROCESS_LOG = directory / "processes.jsonl"
    request = ScanRequest.model_validate_json(sys.stdin.buffer.read(16385))
    result = scan_sync(request, directory)
    if isinstance(result, JSONResponse):
        envelope = {"http": result.status_code, "body": json.loads(result.body)}
    else:
        envelope = {"http": 200, "body": result.model_dump()}
    print(json.dumps(envelope))


if __name__ == "__main__":
    main()
