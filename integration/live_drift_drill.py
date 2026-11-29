"""Send bounded fictional messages through a live ThreatLens gateway.

Run at most 25 requests from each of two ordinary client addresses to fill
the 50-request monitor window without exceeding the demo's per-client limit.
This script never changes a model or the drift reference.
"""

import argparse
import json
from collections import Counter
from urllib.request import Request, urlopen


def drill(endpoint, count, text, timeout=30):
    if not 1 <= count <= 25:
        raise ValueError("A drill client may send between 1 and 25 requests")
    if not text.startswith("SYNTHETIC DRIFT DRILL ") or len(text.encode()) > 8192:
        raise ValueError("Use only a bounded fictional drill message")
    statuses = Counter()
    body = json.dumps({"text": text}, separators=(",", ":")).encode()
    for _ in range(count):
        request = Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=timeout) as response:
            statuses[response.status] += 1
            response.read()
    if statuses != {200: count}:
        raise RuntimeError("The live drill did not receive all successful responses")
    return {"status": "completed", "requests": count, "responses": dict(statuses)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--text-bytes", type=int, default=40)
    args = parser.parse_args()
    if not 30 <= args.text_bytes <= 8192:
        raise ValueError("Use 30 to 8192 fictional message bytes")
    prefix = "SYNTHETIC DRIFT DRILL "
    text = prefix + "x" * (args.text_bytes - len(prefix))
    print(json.dumps(drill(args.endpoint, args.count, text), sort_keys=True))


if __name__ == "__main__":
    main()
