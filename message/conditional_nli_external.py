"""One-cohort-at-a-time external checks for the frozen .25 candidate."""

import json
from pathlib import Path

from message.data import read_csv
from message.evaluate import metrics
from message.model import MessageModel, sha256

POLICY_PATH = Path(__file__).with_name("conditional_nli_external_policy.json")
POLICY_SHA256 = "17de44b23dcb52ce4383c00bf6ef7f08f2e018ce6014d4fa72eb40fdfb48b71e"
NAMES = (
    "financial",
    "email",
    "sms",
    "regional",
    "previous_internal",
    "exais",
    "contact_internal",
    "indian",
    "malawi",
    "bangladesh",
    "english",
    "nest",
)


def load_policy():
    if sha256(POLICY_PATH) != POLICY_SHA256:
        raise ValueError("Committed .25 external policy changed")
    policy = json.loads(POLICY_PATH.read_text())
    if (
        policy.get("version") != "message-0.25.0"
        or policy.get("stage") != "first_fixed_external_verification"
        or tuple(item["name"] for item in policy["ordered_cohorts"]) != NAMES
        or policy["gate_policy"]["all_pass_required"] is not True
    ):
        raise ValueError("Unexpected .25 external scope")
    return policy


def _write_first(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_prerequisites(root, model_dir):
    """Verify first immutable evidence before trusted model deserialization."""
    policy = load_policy()
    root, model_dir = Path(root), Path(model_dir)
    fixed, prior = policy["fixed_model"], policy["required_prior_evidence"]
    paths = {
        "pretest": root / "message/reports/repair-0.25.0-pretest-manifest.json",
        "binding": root / "message/reports/repair-0.25.0-model-bound-reservation.json",
        "internal": root / "message/reports/repair-0.25.0-first-internal.json",
        "recovery": root / "message/reports/repair-0.25.0-fresh-recovery.json",
    }
    expected = {
        "pretest": fixed["pretest_manifest_sha256"],
        "binding": prior["model_bound_unscored_reservation_sha256"],
        "internal": prior["first_internal_report_sha256"],
        "recovery": prior["first_internal_recovery_sha256"],
    }
    for key, path in paths.items():
        if path.is_symlink() or sha256(path) != expected[key]:
            raise ValueError("First .25 evidence changed: " + key)
    for name, digest in policy["fixed_source_pointers"].items():
        path = root / name
        if path.is_symlink() or sha256(path) != digest:
            raise ValueError("Original cohort pointer changed: " + name)
    if (
        (model_dir / "pipeline.joblib").is_symlink()
        or sha256(model_dir / "pipeline.joblib") != fixed["pipeline_sha256"]
        or sha256(model_dir / "manifest.json") != fixed["pretest_manifest_sha256"]
    ):
        raise ValueError("Frozen .25 model changed")
    pretest = json.loads(paths["pretest"].read_text())
    binding = json.loads(paths["binding"].read_text())
    internal = json.loads(paths["internal"].read_text())
    recovery = json.loads(paths["recovery"].read_text())
    if (
        pretest.get("model_sha256") != fixed["pipeline_sha256"]
        or pretest.get("threshold") != fixed["threshold"]
        or pretest.get("dataset_sha256") != fixed["training_data_sha256"]
        or pretest.get("split_manifest_sha256") != fixed["split_manifest_sha256"]
        or pretest.get("lock_sha256") != fixed["semantic_lock_sha256"]
        or binding.get("status") != "model_bound_unscored_membership"
        or binding.get("model_sha256") != fixed["pipeline_sha256"]
        or binding.get("threshold") != fixed["threshold"]
        or binding.get("reserved_scored") is not False
        or internal.get("model_bound_reservation_sha256") != expected["binding"]
        or internal.get("fresh_recovery_sha256") != expected["recovery"]
        or internal.get("internal_targets_met") is not True
        or internal.get("status") != "pending_separate_external_protocol"
        or internal.get("reserved_scored") is not False
        or internal.get("external_scored") is not False
        or set(internal["populations"]) != {"all", "email", "sms"}
        or any(not part["targets_met"] for part in internal["populations"].values())
        or recovery.get("status") != "fresh_model_recovered_before_internal_scoring"
        or recovery.get("model_bound_reservation_sha256") != expected["binding"]
    ):
        raise ValueError(".25 external prerequisites do not match the first evidence")
    if json.loads((model_dir / "manifest.json").read_text()) != pretest:
        raise ValueError("Recovered model manifest differs from first pretest")
    return policy


def load_frozen_model(root, model_dir):
    policy = verify_prerequisites(root, model_dir)
    model = MessageModel(model_dir, allow_pending_internal=True, device="cpu")
    if model.manifest["model_sha256"] != policy["fixed_model"]["pipeline_sha256"]:
        raise ValueError("Wrong .25 model loaded")
    return model


def verify_cohort_source(root, cohort):
    """Verify the original source bytes, including every controlled image, before scoring."""
    source = Path(root) / cohort["path"]
    if source.is_symlink() or not source.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("External cohort source cannot be a symlink")
    if source.is_file():
        if sha256(source) != cohort["input_sha256"]:
            raise ValueError("Original external text changed: " + cohort["name"])
        return source, None
    manifest_path = source / "manifest.json"
    messages = source / "messages.csv"
    if (
        manifest_path.is_symlink()
        or messages.is_symlink()
        or sha256(manifest_path) != cohort["manifest_sha256"]
    ):
        raise ValueError("Original external manifest changed: " + cohort["name"])
    manifest = json.loads(manifest_path.read_text())
    expected = cohort.get("messages_sha256", manifest.get("messages_sha256"))
    if not expected or sha256(messages) != expected or manifest.get("messages_sha256") != expected:
        raise ValueError("Original external messages changed: " + cohort["name"])
    if "screenshots" in cohort["gates"]:
        inventory = source / "screenshots.json"
        if inventory.is_symlink() or sha256(inventory) != manifest["screenshots_sha256"]:
            raise ValueError("Original controlled OCR inventory changed")
        for item in json.loads(inventory.read_text()):
            image = source / item["path"]
            if (
                image.is_symlink()
                or not image.resolve().is_relative_to(source.resolve())
                or sha256(image) != item["sha256"]
            ):
                raise ValueError("Original controlled OCR image changed")
    return messages, manifest


def _passes(report, gate, negative_only=False):
    denominators = report["denominators"]
    if negative_only:
        return bool(
            denominators["false_positive_rate"] > 0
            and report["false_positive_rate"] is not None
            and report["false_positive_rate"] <= gate["legitimate_false_positive_rate_maximum"]
        )
    return bool(
        all(denominators[key] > 0 for key in ("precision", "recall", "false_positive_rate"))
        and report["precision"] is not None
        and report["precision"] >= gate["precision_minimum"]
        and report["recall"] is not None
        and report["recall"] >= gate["recall_minimum"]
        and report["false_positive_rate"] is not None
        and report["false_positive_rate"] <= gate["legitimate_false_positive_rate_maximum"]
    )


def _group_representatives(rows, scores):
    selected = {}
    for index in sorted(range(len(rows)), key=lambda i: rows[i]["message_id"]):
        selected.setdefault((rows[index]["group_id"], rows[index]["label"]), index)
    indices = sorted(selected.values())
    return [rows[i] for i in indices], [scores[i] for i in indices]


def _text_populations(rows, scores, cohort, gate, threshold):
    def report(selected_rows, selected_scores, negative_only=False):
        value = metrics([int(row["label"]) for row in selected_rows], selected_scores, threshold)
        return {**value, "targets_met": _passes(value, gate, negative_only)}

    populations = {"all": report(rows, scores, cohort["kind"] == "negative_only")}
    if cohort["name"] == "malawi":
        for name, negative_only in (("malawi_human", False), ("malawi_telco", True)):
            indices = [i for i, row in enumerate(rows) if row["source"] == name]
            key = "malawi_telco_legitimate_fpr_only" if negative_only else name
            populations[key] = report(
                [rows[i] for i in indices], [scores[i] for i in indices], negative_only
            )
    if "group_representatives" in cohort["gates"]:
        grouped_rows, grouped_scores = _group_representatives(rows, scores)
        populations["group_representatives"] = report(grouped_rows, grouped_scores)
    return populations


def _expected_populations(cohort):
    return (set(cohort["gates"]) - {"text", "legitimate_fpr_only"}) | {"all"}


def _controlled_ocr(source, model, threshold, gate, ocr):
    """Score exact frozen renderings; empty OCR is a wrong classification."""
    from message.images import decode_image

    items = json.loads((source / "screenshots.json").read_text())
    labels, scores = [], []
    empty = 0
    for item in items:
        regions = ocr.extract(decode_image((source / item["path"]).read_bytes()))
        extracted = "\n".join(region.text for region in regions)
        label = int(item["label"])
        if extracted.strip():
            score = model.score(extracted).score
        else:
            score = 1 - label
            empty += 1
        labels.append(label)
        scores.append(score)
    result = metrics(labels, scores, threshold)
    return {
        **result,
        "images": len(items),
        "empty_ocr": empty,
        "targets_met": empty == 0 and _passes(result, gate),
        "capture_role": "controlled rendering; not a genuine device capture",
    }


def score_first_cohort(root, model, name, output_dir, ocr=None):
    """Run one fixed cohort once; leave a started marker on an indeterminate failure."""
    policy = load_policy()
    index = NAMES.index(name)
    cohort = policy["ordered_cohorts"][index]
    output_dir = Path(output_dir)
    output = output_dir / f"{name}.json"
    started = output_dir / f"{name}.started.json"
    if output.exists() or started.exists():
        raise ValueError("Preserve first external score or indeterminate started cohort")
    for prior_cohort in policy["ordered_cohorts"][:index]:
        earlier = prior_cohort["name"]
        prior_path = output_dir / f"{earlier}.json"
        if not prior_path.is_file():
            raise ValueError("Fixed external cohort order changed")
        prior = json.loads(prior_path.read_text())
        if (
            prior.get("status") != "first_external_cohort_complete"
            or prior.get("cohort") != earlier
            or prior.get("model_sha256") != policy["fixed_model"]["pipeline_sha256"]
            or prior.get("threshold") != policy["fixed_model"]["threshold"]
            or prior.get("external_policy_sha256") != POLICY_SHA256
            or prior.get("reserved_scored") is not False
            or set(prior.get("populations", {})) != _expected_populations(prior_cohort)
        ):
            raise ValueError("Previous first external report changed")
    if any((output_dir / f"{later}.json").exists() for later in NAMES[index + 1 :]):
        raise ValueError("Later cohort exists before this first score")
    fixed = policy["fixed_model"]
    if (
        model.device != "cpu"
        or model.manifest.get("model_sha256") != fixed["pipeline_sha256"]
        or model.manifest.get("threshold") != fixed["threshold"]
    ):
        raise ValueError("External scoring model or threshold changed")
    input_path, manifest = verify_cohort_source(root, cohort)
    rows = read_csv(input_path)
    if not rows or len({row["message_id"] for row in rows}) != len(rows):
        raise ValueError("Original external membership invalid")
    if {row["label"] for row in rows} - {"0", "1"}:
        raise ValueError("Original external labels invalid")
    if cohort["kind"] == "negative_only" and {row["label"] for row in rows} != {"0"}:
        raise ValueError("Original negative-only membership changed")
    if cohort["kind"] != "negative_only" and {row["label"] for row in rows} != {"0", "1"}:
        raise ValueError("Original external binary class missing")
    if "screenshots" in cohort["gates"] and ocr is None:
        raise ValueError("Controlled OCR extractor required")
    _write_first(
        started,
        {
            "status": "external_inference_started_indeterminate_until_first_report",
            "cohort": name,
            "model_sha256": fixed["pipeline_sha256"],
            "input_sha256": sha256(input_path),
        },
    )
    scores = model.scores([row["text"] for row in rows], length_sorted=True)
    if len(scores) != len(rows):
        raise ValueError("External score count changed")
    populations = _text_populations(rows, scores, cohort, policy["gate_policy"], fixed["threshold"])
    if "screenshots" in cohort["gates"]:
        populations["screenshots"] = _controlled_ocr(
            input_path.parent, model, fixed["threshold"], policy["gate_policy"], ocr
        )
    if set(populations) != _expected_populations(cohort):
        raise ValueError("External population scope changed")
    result = {
        "status": "first_external_cohort_complete",
        "cohort": name,
        "model_version": policy["version"],
        "model_sha256": fixed["pipeline_sha256"],
        "threshold": fixed["threshold"],
        "external_policy_sha256": POLICY_SHA256,
        "model_bound_reservation_sha256": policy["required_prior_evidence"][
            "model_bound_unscored_reservation_sha256"
        ],
        "first_internal_report_sha256": policy["required_prior_evidence"][
            "first_internal_report_sha256"
        ],
        "input_sha256": sha256(input_path),
        "cohort_manifest_sha256": (
            sha256(input_path.parent / "manifest.json") if manifest is not None else None
        ),
        "populations": populations,
        "all_fixed_targets_met": all(part["targets_met"] for part in populations.values()),
        "reserved_scored": False,
        "model_run_created": False,
        "release_accepted": False,
        "limitations": (manifest.get("limitations", []) if manifest is not None else []),
    }
    _write_first(output, result)
    return result


def summarize_first_cohorts(output_dir, summary_path):
    """Summarize only original first reports; never infer or revise their bytes."""
    policy = load_policy()
    if Path(summary_path).exists():
        raise ValueError("Preserve first .25 external summary")
    output_dir = Path(output_dir)
    reports = {}
    for cohort in policy["ordered_cohorts"]:
        name = cohort["name"]
        path = output_dir / f"{name}.json"
        if not path.is_file():
            raise ValueError("Missing first external cohort: " + name)
        report = json.loads(path.read_text())
        if (
            report.get("status") != "first_external_cohort_complete"
            or report.get("cohort") != name
            or report.get("model_sha256") != policy["fixed_model"]["pipeline_sha256"]
            or report.get("threshold") != policy["fixed_model"]["threshold"]
            or report.get("external_policy_sha256") != POLICY_SHA256
            or report.get("reserved_scored") is not False
            or set(report.get("populations", {})) != _expected_populations(cohort)
            or any(
                part.get("targets_met") not in {True, False}
                for part in report["populations"].values()
            )
            or report.get("all_fixed_targets_met")
            is not all(part["targets_met"] for part in report["populations"].values())
        ):
            raise ValueError("First external cohort evidence changed: " + name)
        reports[name] = {
            "sha256": sha256(path),
            "targets_met": report["all_fixed_targets_met"],
        }
    passed = all(item["targets_met"] for item in reports.values())
    summary = {
        "model_version": policy["version"],
        "model_sha256": policy["fixed_model"]["pipeline_sha256"],
        "threshold": policy["fixed_model"]["threshold"],
        "external_policy_sha256": POLICY_SHA256,
        "fixed_cohorts": reports,
        "all_external_targets_met": passed,
        "status": (
            "pending_separate_reserved_and_independent_protocol"
            if passed
            else "failed_external_targets_reserved_blocked"
        ),
        "reserved_scored": False,
        "release_accepted": False,
        "limitations": policy["release_limitations"],
    }
    _write_first(summary_path, summary)
    return summary
