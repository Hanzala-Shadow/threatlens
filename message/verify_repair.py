"""Verify the selected repair on frozen new cohorts and preserved regressions."""

import argparse
import json
import shutil
from pathlib import Path

from message.data import read_csv, write_json
from message.evaluate import metrics
from message.model import MessageModel, sha256
from message.validation import evaluate, passes


def regression_copy(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("Use a new regression directory to preserve its first predictions")
    manifest = json.loads((source / "manifest.json").read_text())
    for name, key in [
        ("messages.csv", "messages_sha256"),
        ("ordinary-spam.csv", "ordinary_spam_sha256"),
        ("screenshots.json", "screenshots_sha256"),
    ]:
        if sha256(source / name) != manifest[key]:
            raise ValueError("Original regression cohort changed")
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination / name)
    for image in json.loads((source / "screenshots.json").read_text()):
        path = source / image["path"]
        if sha256(path) != image["sha256"]:
            raise ValueError("Original regression image changed")
        target = destination / image["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    # Preserve the original manifest. This new evaluation uses the new model's protected references.
    manifest["original_manifest_sha256"] = sha256(source / "manifest.json")
    manifest["original_post_fit_evaluation"] = manifest.pop("post_fit_evaluation")
    manifest["benchmark_role"] = "observed Roman Urdu regression set; excluded from fitting"
    manifest["use"] = "Preserved source messages and images; no relabelling or selection changes."
    write_json(destination / "manifest.json", manifest)


def text_report(model, data, predictions, report_path, length_sorted=True):
    rows = read_csv(data)
    scores = model.scores([row["text"] for row in rows], length_sorted=length_sorted)
    result = metrics([int(r["label"]) for r in rows], scores, model.manifest["threshold"])
    result.update(
        {
            "model_version": model.manifest["model_version"],
            "model_sha256": model.manifest["model_sha256"],
            "threshold": model.manifest["threshold"],
            "dataset_sha256": sha256(data),
        }
    )
    if getattr(model, "device", "cpu") == "cuda":
        result["scoring_compute"] = model.scoring_compute()
    write_json(
        predictions,
        [
            {"message_id": r["message_id"], "label": int(r["label"]), "score": score}
            for r, score in zip(rows, scores, strict=True)
        ],
    )
    write_json(report_path, result)
    return result


def checkpoint_stage(model, data, output, name):
    from message.checkpoint import save

    output = Path(output)
    version = json.loads((Path(model) / "manifest.json").read_text())["model_version"]
    if not version or not name or Path(version).name != version or Path(name).name != name:
        raise ValueError("Invalid verification checkpoint name")
    return save(
        data,
        output.parent / f"checkpoint-base-{name}-{version}.json",
        model=model,
        additional_data=[output],
        log_receipt=True,
    )


def verify(model_path, data, output, device="cpu", checkpoint_stages=False):
    data, output = Path(data), Path(output)
    if output.exists():
        raise ValueError("Use a new verification directory to preserve evaluation history")
    model = MessageModel(model_path, device=device)
    manifest = json.loads((data / "splits/manifest.json").read_text())
    if (
        sha256(data / "splits/manifest.json") != model.manifest["split_manifest_sha256"]
        or sha256(data / "processed/messages.csv") != model.manifest["dataset_sha256"]
        or manifest["group_overlap"] != 0
    ):
        raise ValueError("Repair data does not match the selected model")
    for name, expected in manifest["evaluation_references"].items():
        if sha256(name) != expected:
            raise ValueError("Protected evaluation reference changed")
    reclassified = bool(manifest.get("observed_source_reclassified"))
    if not reclassified:
        regression_copy("data/roman-urdu-external", data / "roman-regression")
    output.mkdir(parents=True)
    reports = {}
    predictions = data / "regression-predictions" / model.manifest["model_version"]
    reports["current_internal"] = text_report(
        model,
        data / "splits/test.csv",
        predictions / "current_internal.json",
        output / "current_internal.json",
        length_sorted=False,
    )
    training_metrics = json.loads((Path(model_path) / "metrics.json").read_text())
    if (
        training_metrics["model_version"] != model.manifest["model_version"]
        or training_metrics["source_commit"] != model.manifest["source_commit"]
        or any(
            reports["current_internal"][key] != value
            for key, value in training_metrics["test"].items()
        )
    ):
        raise ValueError("Reloaded artifact does not reproduce its recorded internal test")
    from message.selection import by_channel

    test_rows = read_csv(data / "splits/test.csv")
    test_predictions = json.loads((predictions / "current_internal.json").read_text())
    if [r["message_id"] for r in test_rows] != [r["message_id"] for r in test_predictions]:
        raise ValueError("Internal predictions do not match test rows")
    channels = by_channel(
        test_rows, [r["score"] for r in test_predictions], model.manifest["threshold"]
    )
    if channels != training_metrics["test_channels"]:
        raise ValueError("Reloaded artifact does not reproduce internal channel metrics")
    reports["current_internal"].update(
        {
            "channels": channels,
            "role": manifest.get("contact_independent_trial", {}).get(
                "current_internal_role", "Internal group test; reproduced from the saved artifact."
            ),
        }
    )
    write_json(output / "current_internal.json", reports["current_internal"])
    print(
        json.dumps({"completed": "current_internal", "metrics": reports["current_internal"]}),
        flush=True,
    )
    if checkpoint_stages:
        checkpoint_stage(model_path, data, output, "current_internal")
    image_cohorts = [("financial", data / "evaluation")]
    if not reclassified:
        image_cohorts.append(("roman", data / "roman-regression"))
    for name, root in image_cohorts:
        reports[name] = evaluate(
            root, model_path, "artifacts/ocr", output / f"{name}.json", data, device=device
        )
        print(
            json.dumps(
                {
                    "completed": name,
                    "text": reports[name]["text"],
                    "screenshots": reports[name]["screenshots"],
                }
            ),
            flush=True,
        )
        if checkpoint_stages:
            checkpoint_stage(model_path, data, output, name)
    from message.data import write_csv

    for name, prefix in [
        ("roman_internal", "roman_training"),
        ("notification_internal", "notification_synthetic"),
        ("financial_internal", "fintech_"),
    ]:
        subset = [r for r in test_rows if r["source"].startswith(prefix)]
        if not subset:
            continue
        path = data / name.replace("_", "-") / "messages.csv"
        write_csv(path, subset)
        reports[name] = text_report(
            model, path, predictions / f"{name}.json", output / f"{name}.json"
        )
        reports[name]["role"] = "Group-held-out internal subset; not independent acceptance."
        write_json(output / f"{name}.json", reports[name])
        if checkpoint_stages:
            checkpoint_stage(model_path, data, output, name)
    text_cohorts = [
        ("email", Path("data/splits/test.csv")),
        ("sms", Path("data/independent/messages.csv")),
        ("regional", Path("data/pakistan/evaluation/messages.csv")),
        ("previous_internal", Path("data/broader-0.6.0/splits/test.csv")),
        ("exais", data / "exais/messages.csv"),
    ]
    prior_contact_test = manifest.get("contact_independent_trial", {}).get(
        "preserved_internal_test"
    )
    if prior_contact_test:
        if prior_contact_test not in manifest["evaluation_references"]:
            raise ValueError("Previous contact test was not explicitly protected")
        text_cohorts.append(("contact_internal", Path(prior_contact_test)))
    for name, path in text_cohorts:
        reports[name] = text_report(
            model, path, predictions / f"{name}.json", output / f"{name}.json"
        )
        reports[name]["role"] = (
            "Observed external negative-only false-positive check."
            if name == "exais"
            else "Previous group-held-out internal regression."
            if name in {"previous_internal", "contact_internal"}
            else "Observed external regression; excluded from fitting."
        )
        write_json(output / f"{name}.json", reports[name])
        print(json.dumps({"completed": name, "metrics": reports[name]}), flush=True)
        if checkpoint_stages:
            checkpoint_stage(model_path, data, output, name)
    targets = json.loads(Path("message/acceptance.json").read_text())
    checks = {}
    for name, _ in image_cohorts:
        checks[name + "_text"] = passes(reports[name]["text"], targets)
        checks[name + "_screenshots"] = reports[name]["screenshot_targets_met"]
    for name in ["current_internal", "email", "sms", "regional", "previous_internal"]:
        checks[name] = passes(reports[name], targets)
    if "contact_internal" in reports:
        checks["contact_internal"] = passes(reports["contact_internal"], targets)
    for channel, result in channels.items():
        checks["current_internal_" + channel] = passes(result, targets)
    for name in ["roman_internal", "notification_internal", "financial_internal"]:
        if name in reports:
            checks[name] = passes(reports[name], targets)
    checks["exais_false_positives"] = (
        reports["exais"]["false_positive_rate"] is not None
        and reports["exais"]["false_positive_rate"] <= targets["false_positive_rate_maximum"]
    )
    summary = {
        "model_version": model.manifest["model_version"],
        "model_sha256": model.manifest["model_sha256"],
        "threshold": model.manifest["threshold"],
        "checks": checks,
        "numerical_targets_met": all(checks.values()),
        "release_status": "pending_independent_review"
        if all(checks.values())
        else "failed_numerical_targets",
        "report_sha256": {name: sha256(output / f"{name}.json") for name in reports},
        "notes": [
            "The saved artifact reproduces its recorded current internal test and both channels.",
            "Current financial, notification and Roman subsets are reported separately.",
            "No reserved external examples enter fitting, features or threshold selection.",
            "Financial holdout comes from a separate file of the same author as added training.",
            "ExAIS is a separate-source negative-only check; it cannot establish phishing recall.",
            "Roman Urdu is retired into training/development when reclassification is set."
            if reclassified
            else "Old Roman Urdu remains excluded from fitting.",
            "Source rights, independent human labels and genuine device captures remain pending.",
        ],
    }
    write_json(output / "summary.json", summary)
    if checkpoint_stages:
        checkpoint_stage(model_path, data, output, "summary")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/message-0.7.0"))
    parser.add_argument("--data", type=Path, default=Path("data/repair-0.7.0"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/verification-message-0.7.0"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint-stages", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.model, args.data, args.output, args.device, args.checkpoint_stages),
            indent=2,
        )
    )
