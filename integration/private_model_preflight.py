"""Check the selected private model artifacts without exporting row scores."""

import argparse
import json


def verify_message(directory):
    from message.model import MessageModel

    model = MessageModel(directory, device="cpu")
    if model.manifest.get("model_version") != "message-0.12.0":
        raise ValueError("Unexpected message model version")
    result = model.score("The team meeting is at noon.")
    if result.model_version != "message-0.12.0":
        raise ValueError("Message score version differs from the artifact")
    return {"status": "ok", "model_version": result.model_version, "device": "cpu"}


def verify_url(directory):
    from url_explain.model import load_model

    model = load_model(directory)
    if model.version != "c8-urlbert-mixture-v1":
        raise ValueError("Unexpected URL model version")
    model.score("https://example.invalid/")
    return {"status": "ok", "model_version": model.version, "device": "cpu"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("message", "url"))
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    try:
        report = (
            verify_message(args.model_dir)
            if args.service == "message"
            else verify_url(args.model_dir)
        )
    except Exception as exc:
        print(json.dumps({"service": args.service, "status": "error", "type": type(exc).__name__}))
        raise SystemExit(1) from None
    print(json.dumps({"service": args.service, **report}))


if __name__ == "__main__":
    main()
