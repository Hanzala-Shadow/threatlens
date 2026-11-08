"""Train on training groups, choose on validation, and evaluate test once."""

import argparse
import importlib.metadata
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from message.data import read_csv, write_json
from message.evaluate import benchmark, choose_threshold, metrics
from message.model import sha256

WEAK_SOURCES = {
    "nus_weak_negative",
    "finee_weak_negative",
    *["finee_weak_negative_" + kind for kind in ["url", "phone", "email", "number"]],
}


def sample_weight(row, policy):
    for prefix, weight in sorted(policy.items(), key=lambda item: -len(item[0])):
        if row["source"].startswith(prefix):
            return float(weight)
    return 0.5 if row["source"] in WEAK_SOURCES else 1.0


def train(
    data, output, version, track=False, broader=False, encoder=None, contact_independent=False
):
    data, output = Path(data), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve earlier run evidence")
    manifest = json.loads((data / "splits/manifest.json").read_text())
    if bool(manifest.get("contact_independent_features")) != contact_independent:
        raise ValueError("Choose the preprocessing declared by the training manifest")
    if contact_independent and not broader:
        raise ValueError("Contact-independent features require broader development gates")
    if contact_independent and not manifest.get("financial_feature_candidates"):
        raise ValueError("Contact-independent trial requires the declared financial candidate grid")
    if sha256(data / "processed/messages.csv") != manifest["dataset_sha256"]:
        raise ValueError("Processed dataset checksum mismatch")
    parts = {
        name: read_csv(data / f"splits/{name}.csv") for name in ["train", "validation", "test"]
    }
    for name, rows in parts.items():
        if sha256(data / f"splits/{name}.csv") != manifest["splits"][name]["sha256"]:
            raise ValueError("Split checksum mismatch")
        if {int(r["label"]) for r in rows} != {0, 1}:
            raise ValueError("Both classes required in every split")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for key in ["message_id", "group_id"]:
            if {r[key] for r in parts[a]} & {r[key] for r in parts[b]}:
                raise ValueError("Split leakage")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit code changes before training")
    training, validation, test = (parts[n] for n in ["train", "validation", "test"])
    if any(r["source"] in WEAK_SOURCES for r in validation + test):
        raise ValueError("Weak labels cannot enter the gold validation or test split")
    diagnostic = []
    diagnostic_info = manifest.get("conversation_development", {})
    if broader and diagnostic_info.get("rows"):
        path = data / "development-conversations.csv"
        if sha256(path) != diagnostic_info["sha256"]:
            raise ValueError("Conversation diagnostic checksum mismatch")
        diagnostic = read_csv(path)
        if len(diagnostic) != diagnostic_info["rows"] or any(
            r["source"] not in WEAK_SOURCES or r["label"] != "0" for r in diagnostic
        ):
            raise ValueError("Invalid weak-label conversation diagnostic")
        for key in ["message_id", "group_id"]:
            if {r[key] for r in diagnostic} & {r[key] for rows in parts.values() for r in rows}:
                raise ValueError("Conversation diagnostic leakage")
    selected, candidates = None, []
    configurations = [("baseline_word", 1.0, w) for w in [None, "balanced"]]
    if broader:
        configurations = [
            (f, c, w)
            for f, c in [
                ("word", 1.0),
                ("word_char", 1.0),
                ("word_char", 4.0),
                ("word_char_contact", 1.0),
                ("word_char_contact", 4.0),
            ]
            for w in [None, "balanced"]
        ]
        if manifest.get("financial_feature_candidates"):
            configurations = [
                ("financial_word_char", c, w) for c in [1.0, 4.0] for w in [None, "balanced"]
            ]
    if encoder:
        if not broader:
            raise ValueError("Semantic features require the broader development gates")
        encoder = Path(encoder)
        encoder_manifest = json.loads((encoder / "manifest.json").read_text())
        if encoder_manifest.get("supervised_training"):
            from message.finetune import verify_encoder_training

            verify_encoder_training(encoder_manifest["supervised_training"], data, manifest)
        for name, expected in encoder_manifest["files"].items():
            if (
                Path(name).name != name
                or (encoder / name).is_symlink()
                or sha256(encoder / name) != expected
            ):
                raise ValueError("Encoder checksum mismatch")
        configurations += [
            ("semantic_lexical", c, w) for c in [0.1, 1.0, 4.0] for w in [None, "balanced"]
        ]
    if contact_independent:
        configurations = [
            ("intent_lexical" if f == "semantic_lexical" else "intent_word_char", c, w)
            for f, c, w in configurations
        ]
    phases = [True] if encoder or not broader else [False, True]
    for weak_negatives in phases:
        fitting_rows = [r for r in training if weak_negatives or r["source"] not in WEAK_SOURCES]
        feature_cache = {}
        for feature_set, regularization, weight in configurations:
            features = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), max_features=100_000, sublinear_tf=True
            )
            if broader:
                from message.features import vectorizer

                if feature_set == "intent_lexical":
                    from message.intent_features import IntentSemanticFeatures

                    features = IntentSemanticFeatures(str(encoder), device="cuda")
                elif feature_set == "intent_word_char":
                    from message.intent_features import intent_vectorizer

                    features = intent_vectorizer()
                elif feature_set == "semantic_lexical":
                    from message.semantic import SemanticFeatures

                    features = SemanticFeatures(str(encoder), device="cuda")
                elif feature_set == "financial_word_char":
                    from message.financial_features import financial_vectorizer

                    features = financial_vectorizer()
                else:
                    features = vectorizer(feature_set)
            pipeline = Pipeline(
                [
                    ("tfidf", features),
                    (
                        "classifier",
                        LogisticRegression(
                            C=regularization, max_iter=1000, class_weight=weight, random_state=42
                        ),
                    ),
                ]
            )
            fit_options = (
                {
                    "classifier__sample_weight": [
                        sample_weight(r, manifest.get("training_weight_policy", {}))
                        for r in fitting_rows
                    ]
                }
                if broader
                else {}
            )
            conversation_scores = None
            if broader:
                # Candidate classifiers share the same fitted features within each training phase.
                if feature_set not in feature_cache:
                    feature_cache[feature_set] = (
                        features,
                        features.fit_transform([r["text"] for r in fitting_rows]),
                        features.transform([r["text"] for r in validation]),
                        features.transform([r["text"] for r in diagnostic]) if diagnostic else None,
                    )
                features, fitting_matrix, validation_matrix, conversation_matrix = feature_cache[
                    feature_set
                ]
                classifier = pipeline.named_steps["classifier"]
                classifier.fit(
                    fitting_matrix,
                    [int(r["label"]) for r in fitting_rows],
                    sample_weight=fit_options["classifier__sample_weight"],
                )
                pipeline = Pipeline([("tfidf", features), ("classifier", classifier)])
                scores = classifier.predict_proba(validation_matrix)[:, 1]
                if diagnostic:
                    conversation_scores = classifier.predict_proba(conversation_matrix)[:, 1]
            else:
                pipeline.fit(
                    [r["text"] for r in fitting_rows],
                    [int(r["label"]) for r in fitting_rows],
                    **fit_options,
                )
                scores = pipeline.predict_proba([r["text"] for r in validation])[:, 1]
            labels = [int(r["label"]) for r in validation]
            selection = {}
            if broader:
                from message.selection import select_threshold

                targets = json.loads(Path("message/acceptance.json").read_text())
                threshold, selection = select_threshold(
                    validation,
                    scores,
                    targets,
                    conversation_scores,
                    [r["source"] for r in diagnostic] if diagnostic else None,
                )
                if diagnostic:
                    selection["selection_label_policy"] = (
                        "Explicit channel gates plus separate group-held-out conversations "
                        "assumed benign. Weak labels cannot dilute explicit false positives "
                        "and do not establish acceptance."
                    )
            else:
                threshold = choose_threshold(labels, scores)
            result = metrics(labels, scores, threshold)
            candidates.append(
                {
                    "feature_set": feature_set,
                    "C": regularization,
                    "class_weight": weight,
                    "weak_negative_training": broader and weak_negatives,
                    "threshold": threshold,
                    "validation": result,
                    **selection,
                }
            )
            rank = (result["f1"] or 0, result["precision"] or 0)
            if broader:
                rank = (selection["targets_met"], selection["worst_channel_f1"], *rank)
            if selected is None or rank > selected[0]:
                selected = (
                    rank,
                    pipeline,
                    threshold,
                    weight,
                    feature_set,
                    regularization,
                    weak_negatives,
                )
            print(json.dumps({"completed_candidate": candidates[-1]}), flush=True)
        if not broader or (selected[0][0] and not diagnostic):
            break
    rank, pipeline, threshold, weight, feature_set, regularization, selected_weak = selected
    if broader and not rank[0]:
        write_json(
            output / "selection.json",
            {
                "source_commit": source_commit,
                "candidates": candidates,
                "status": "failed_development_targets",
                "test_evaluated": False,
            },
        )
        return {"status": "failed_development_targets", "test_evaluated": False}
    fitting_rows = [r for r in training if selected_weak or r["source"] not in WEAK_SOURCES]
    uses_encoder = feature_set in {"semantic_lexical", "intent_lexical"}
    if uses_encoder:
        pipeline.named_steps["tfidf"].configure(encoder, device="cpu")
    test_scores = pipeline.predict_proba([r["text"] for r in test])[:, 1]
    test_labels = [int(r["label"]) for r in test]
    test_metrics = metrics(test_labels, test_scores, threshold)
    majority = max(
        set(int(r["label"]) for r in fitting_rows),
        key=lambda label: sum(int(r["label"]) == label for r in fitting_rows),
    )
    report = {
        "model_version": version,
        "source_commit": source_commit,
        "threshold_rule": (
            "Meet development targets overall and for both channels; then maximize weakest-channel "
            "F1, aggregate F1, precision, and threshold."
            if broader
            else "Maximize validation F1; ties: precision, then higher threshold."
        ),
        "candidates": candidates,
        "selected_class_weight": weight,
        "selected_feature_set": feature_set,
        "selected_C": regularization,
        "weak_negative_training": broader and selected_weak,
        "training_source_counts": dict(Counter(r["source"] for r in fitting_rows)),
        "training_weight_policy": manifest.get("training_weight_policy", {}),
        "contact_independent_features": contact_independent,
        "test": test_metrics,
        "majority_baseline": metrics(test_labels, [majority] * len(test), 0.5),
        "latency": benchmark(pipeline, [r["text"] for r in test]),
        "data": manifest,
        "release_status": "pending_independent_review",
        "review_requirements": [
            "Two human-reviewed failure examples.",
            "Modern held-out messages and OCR-text validation.",
            "Team agreement on acceptable false positives and missed phishing.",
        ],
        "score_note": "Uncalibrated phishing class score; does not establish safety.",
        "compute": "Colab GPU frozen-encoder features; CPU Logistic Regression and inference"
        if uses_encoder
        else "Google Colab CPU",
    }
    if encoder:
        report["candidate_encoder"] = encoder_manifest
        report["candidate_encoder_code_sha256"] = sha256(Path(__file__).with_name("semantic.py"))
        report["candidate_compute"] = "Colab Tesla T4 frozen features; CPU classifiers"
        if contact_independent:
            report["candidate_intent_code_sha256"] = sha256(
                Path(__file__).with_name("intent_features.py")
            )
        if encoder_manifest.get("supervised_training"):
            report["candidate_compute"] = (
                "Colab GPU encoder adaptation and frozen features; CPU classifiers"
            )
            if uses_encoder:
                report["compute"] = (
                    "Colab GPU encoder adaptation and features; CPU classifier and inference"
                )
    if broader:
        from message.selection import by_channel

        report["test_channels"] = by_channel(test, test_scores, threshold)
    output.mkdir(parents=True, exist_ok=True)
    if uses_encoder:
        (output / "encoder").mkdir()
        for name in [*encoder_manifest["files"], "manifest.json"]:
            shutil.copy2(encoder / name, output / "encoder" / name)
    joblib.dump(pipeline, output / "pipeline.joblib", compress=3)
    lock = Path(
        "message/requirements-semantic.lock" if encoder else "message/requirements-training.lock"
    )
    artifact = {
        "model_version": version,
        "model_sha256": sha256(output / "pipeline.joblib"),
        "threshold": threshold,
        "positive_class": 1,
        "sklearn_version": sklearn.__version__,
        "source_commit": source_commit,
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "lock_sha256": sha256(lock),
        "mlflow_run_id": None,
        "feature_set": feature_set,
        "training_scope": "broader" if broader else "historical_baseline",
        "weak_negative_training": broader and selected_weak,
        "preprocessing_sha256": sha256(Path(__file__).with_name("features.py"))
        if broader
        else None,
        "financial_preprocessing_sha256": sha256(Path(__file__).with_name("financial_features.py"))
        if feature_set
        in {"financial_word_char", "semantic_lexical", "intent_word_char", "intent_lexical"}
        else None,
    }
    if contact_independent:
        artifact["intent_preprocessing_sha256"] = sha256(
            Path(__file__).with_name("intent_features.py")
        )
    if uses_encoder:
        artifact.update(
            {
                "semantic_preprocessing_sha256": sha256(Path(__file__).with_name("semantic.py")),
                "encoder": encoder_manifest,
                "semantic_dependency_versions": {
                    name: importlib.metadata.version(name).split("+")[0]
                    for name in ["torch", "transformers", "huggingface-hub", "safetensors"]
                },
            }
        )
    write_json(
        output / "signature.json",
        {
            "input": {"type": "list[string]", "example": ["Team meeting at noon."]},
            "output": {"type": "float", "range": [0, 1], "positive_class": 1},
        },
    )
    write_json(
        output / "environment.json",
        dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
    )
    failures = [
        {
            "message_id": row["message_id"],
            "label": int(row["label"]),
            "score": float(score),
            "reviewed": False,
        }
        for row, score in zip(test, test_scores, strict=True)
        if (score >= threshold) != bool(int(row["label"]))
    ]
    write_json(output / "failure_review.json", failures)
    write_json(output / "metrics.json", report)
    write_json(output / "manifest.json", artifact)
    if track:
        from message.track import track as record_run

        record_run(output)
        artifact = json.loads((output / "manifest.json").read_text())
    return {"manifest": artifact, "test": test_metrics, "release_status": report["release_status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="message-0.1.0")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--broader", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--contact-independent", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            train(
                args.data,
                args.output,
                args.version,
                args.track,
                args.broader,
                args.encoder,
                args.contact_independent,
            ),
            indent=2,
        )
    )
