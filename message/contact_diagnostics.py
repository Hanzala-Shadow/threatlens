"""Summarize frozen false alarms and authored neutral-contact probes without fitting."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from message.data import read_csv, write_json
from message.financial_features import financial_canonicalize
from message.model import MessageModel, sha256


def diagnose(model_path, verification, data, indian, output):
    model = MessageModel(model_path)
    report = {
        "model_version": model.manifest["model_version"],
        "model_sha256": model.manifest["model_sha256"],
        "threshold": model.manifest["threshold"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "role": "Post-evaluation contact-feature diagnosis; no fitting or accuracy-result changes.",
        "cohorts": {},
    }
    for name, folder, predictions in [
        ("indian", Path(indian), Path(indian) / "predictions.json"),
        (
            "exais",
            Path(data) / "exais",
            Path(data) / "regression-predictions" / model.manifest["model_version"] / "exais.json",
        ),
    ]:
        rows = read_csv(Path(folder) / "messages.csv")
        original = json.loads((Path(verification) / (name + ".json")).read_text())
        if original["model_sha256"] != model.manifest["model_sha256"] or original[
            "dataset_sha256"
        ] != sha256(Path(folder) / "messages.csv"):
            raise ValueError("Diagnostic model or cohort changed")
        values = json.loads(Path(predictions).read_text())
        by_id = {p["message_id"]: p for p in values}
        if (
            len(by_id) != len(values)
            or len(values) != len(rows)
            or set(by_id) != {r["message_id"] for r in rows}
        ):
            raise ValueError("Diagnostic predictions do not match the cohort")
        slices = defaultdict(lambda: {"legitimate_count": 0, "false_positives": 0})
        for row in rows:
            if int(row["label"]) != by_id[row["message_id"]]["label"]:
                raise ValueError("Diagnostic labels changed")
            if row["label"] != "0":
                continue
            text = financial_canonicalize(row["text"])
            category = (
                "+".join(k for k in ["urltoken", "phonetoken", "emailtoken"] if k in text) or "none"
            )
            slices[category]["legitimate_count"] += 1
            slices[category]["false_positives"] += int(
                by_id[row["message_id"]]["score"] >= model.manifest["threshold"]
            )
        report["cohorts"][name] = {
            "dataset_sha256": original["dataset_sha256"],
            "predictions_sha256": sha256(predictions),
            "contact_strata": dict(slices),
        }

    bases = [
        "A card payment of 4200 was completed. Account ending 7384. Keep this receipt.",
        "Your electricity payment has been recorded. There are no remaining charges.",
        "Your bank transaction statement is ready to view in the installed application.",
        (
            "You opted into the weekly sports information service at 50 per week. "
            "Cancel through your usual account settings."
        ),
    ]
    probes = []
    for index, body in enumerate(bases):
        variants = {
            "plain": body,
            "url": body + " https://receipt.example.invalid/record",
            "phone": body + " Information desk: 07700900123.",
            "email": body + " Information desk: receipt@example.invalid.",
            "long_number": body.replace("7384", "123456789012").replace("4200", "420012345678"),
        }
        scores = model.scores(list(variants.values()))
        probes.append(
            {
                "authored_probe": index,
                "scores": dict(zip(variants, scores, strict=True)),
                "decisions": {
                    k: bool(s >= model.manifest["threshold"])
                    for k, s in zip(variants, scores, strict=True)
                },
            }
        )
    report["authored_neutral_contact_probes"] = probes
    features = model.pipeline.named_steps["tfidf"]
    report["contact_feature_weights"] = {}
    if hasattr(features, "get_feature_names_out") and hasattr(
        model.pipeline.named_steps["classifier"], "coef_"
    ):
        names = features.get_feature_names_out()
        coefs = model.pipeline.named_steps["classifier"].coef_[0]
        allowed = {
            "urltoken",
            "phonetoken",
            "emailtoken",
            "numbertoken",
            "account phonetoken",
            "balance phonetoken",
        }
        report["contact_feature_weights"] = {
            str(n): float(c)
            for n, c in zip(names, coefs, strict=True)
            if str(n).split("__")[-1] in allowed
        }
    report["limitations"] = [
        "Authored probes are diagnostics, not independent acceptance data.",
        "Feature coefficients and strata do not establish the sole cause of errors.",
    ]
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["model", "verification", "data", "indian", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            diagnose(args.model, args.verification, args.data, args.indian, args.output), indent=2
        )
    )
