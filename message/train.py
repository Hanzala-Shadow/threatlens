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
from message.model import MessageModel, sha256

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


def reserved_cohort_evidence(data, manifest, paths):
    """Bind unscored, already quarantined cohorts to an unchanged fitting snapshot."""
    evidence = {}
    for folder in map(Path, paths):
        cohort = json.loads((folder / "manifest.json").read_text())
        frozen = cohort["frozen_model"]
        if (
            any(folder.glob("predictions*"))
            or frozen["dataset_sha256"] != manifest["dataset_sha256"]
            or frozen["split_manifest_sha256"] != sha256(data / "splits/manifest.json")
            or sha256(folder / "messages.csv") != cohort["messages_sha256"]
            or sha256(folder / "source-records.json") != cohort["lineage_sha256"]
            or cohort["preprocessing_sha256"]
            != sha256(Path(__file__).with_name("intent_features.py"))
            or cohort["quarantine_code_sha256"]
            != sha256(Path(__file__).with_name("intent_data.py"))
        ):
            raise ValueError("Reserved cohort was scored or its frozen exclusion evidence changed")
        for path, expected in cohort["references"].items():
            if sha256(path) != expected:
                raise ValueError("Reserved cohort reference changed")
        if manifest["dataset_sha256"] not in cohort["references"].values():
            raise ValueError("Reserved cohort does not prove exclusion from the fitting corpus")
        evidence[str(folder)] = {
            "manifest_sha256": sha256(folder / "manifest.json"),
            "messages_sha256": cohort["messages_sha256"],
            "lineage_sha256": cohort["lineage_sha256"],
            "dataset_sha256": manifest["dataset_sha256"],
            "split_manifest_sha256": frozen["split_manifest_sha256"],
            "role": "Frozen unscored cohort; excluded from fitting and threshold selection.",
        }
    return evidence


def train(
    data,
    output,
    version,
    track=False,
    broader=False,
    encoder=None,
    contact_independent=False,
    defer_evaluation=False,
    nli_encoder=None,
    reserved_cohorts=(),
    fitting_device="cuda",
    nli_cache_dir=None,
    nli_histogram=False,
    nli_blend=False,
    nli_source_balanced=False,
    nli_channel_stability=False,
    nli_row_count_balanced=False,
):
    if version == "message-0.24.0":
        raise ValueError(
            "Multiview version requires its dedicated message.multiview_train entry point"
        )
    if version == "message-0.25.0":
        raise ValueError("Conditional NLI version requires its dedicated entry point")
    if (
        sum(
            [
                nli_histogram,
                nli_blend,
                nli_source_balanced,
                nli_channel_stability,
                nli_row_count_balanced,
            ]
        )
        > 1
    ):
        raise ValueError("Choose one classifier experiment")
    if version == "message-0.23.0" and not nli_row_count_balanced:
        raise ValueError("Row-count balance version requires its dedicated classifier experiment")
    if nli_channel_stability:
        nli_source_balanced = True
    blend_policy = None
    source_metadata = {}
    if nli_blend or nli_source_balanced or nli_row_count_balanced:
        if (
            not nli_encoder
            or fitting_device != "cpu"
            or not nli_cache_dir
            or not broader
            or not contact_independent
            or not defer_evaluation
            or track
            or not reserved_cohorts
        ):
            raise ValueError("Blend fitting requires the CPU cache and deferred evaluation")
        if nli_row_count_balanced:
            from message.row_count_balance import EXPERIMENT, POLICY_PATH, load_policy

            source_metadata = {
                "training_weight_experiment": EXPERIMENT,
                "row_count_balance_code_sha256": sha256(
                    Path(__file__).with_name("row_count_balance.py")
                ),
                "source_balance_code_sha256": sha256(Path(__file__).with_name("source_balance.py")),
                "selection_experiment": "channel_wilson_bounds",
                "channel_stability_code_sha256": sha256(
                    Path(__file__).with_name("channel_stability.py")
                ),
                "channel_stability_policy_sha256": sha256(
                    Path(__file__).with_name("channel_stability_policy.json")
                ),
            }
        elif nli_source_balanced:
            if nli_channel_stability:
                from message.channel_stability import POLICY_PATH, load_policy
            else:
                from message.source_balance import POLICY_PATH, load_policy

            source_metadata = {
                "training_weight_experiment": "source_family_balance",
                "source_balance_code_sha256": sha256(Path(__file__).with_name("source_balance.py")),
            }
            if nli_channel_stability:
                source_metadata.update(
                    selection_experiment="channel_wilson_bounds",
                    channel_stability_code_sha256=sha256(
                        Path(__file__).with_name("channel_stability.py")
                    ),
                )
        else:
            from message.nli_blend import POLICY_PATH, load_policy

        blend_policy = load_policy(version)
        nli_blend = True
    histogram_policy = None
    if nli_histogram:
        if (
            not nli_encoder
            or fitting_device != "cpu"
            or not nli_cache_dir
            or not broader
            or not contact_independent
            or not defer_evaluation
            or track
            or not reserved_cohorts
        ):
            raise ValueError("Histogram fitting requires the CPU cache and deferred evaluation")
        from message.nli_histogram import POLICY_PATH, load_policy

        histogram_policy = load_policy(version)
    if fitting_device not in {"cpu", "cuda"}:
        raise ValueError("Choose CPU or CUDA for frozen-feature fitting")
    if nli_cache_dir and (not nli_encoder or fitting_device != "cpu"):
        raise ValueError("A persisted NLI cache requires explicit CPU statement fitting")
    if nli_encoder:
        if encoder or not broader or not contact_independent:
            raise ValueError("NLI features require the broader contact-independent trial alone")
        encoder = nli_encoder
    data, output = Path(data), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve earlier run evidence")
    if track and defer_evaluation:
        raise ValueError("Complete internal evaluation before tracking the model")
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
    reservations = reserved_cohort_evidence(data, manifest, reserved_cohorts)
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
        if fitting_device == "cpu" and (
            not nli_encoder or encoder_manifest.get("kind") != "frozen_statement_nli_message_intent"
        ):
            raise ValueError("CPU frozen-feature fitting requires the statement NLI provider")
        if nli_encoder:
            from message.nli_deberta import ENCODER as DEBERTA

            if encoder_manifest.get("kind") == "frozen_statement_nli_message_intent":
                from message.nli_statements import StatementNliFeatures as nli_class
                from message.nli_statements import validate_provider
            elif encoder_manifest.get("repository") == DEBERTA:
                from message.nli_deberta import DebertaNliFeatures as nli_class
                from message.nli_deberta import validate_provider
            else:
                from message.nli_features import NliFeatures as nli_class
                from message.nli_features import validate_provider

            validate_provider(encoder)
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
    if nli_encoder:
        configurations = [
            (feature, c, weight)
            for feature in ["nli_intent", "nli_lexical"]
            for c in [0.1, 1.0, 4.0]
            for weight in [None, "balanced"]
        ]
    if nli_histogram:
        configurations = [
            (f"nli_histogram_depth{depth}", regularization, weight)
            for depth in histogram_policy["max_depth"]
            for regularization in histogram_policy["l2_regularization"]
            for weight in histogram_policy["class_weight"]
        ]
    if nli_blend:
        configurations = [
            (f"nli_blend_alpha{alpha}", c, weight)
            for alpha in blend_policy["histogram_weight"]
            for c in blend_policy["linear_C"]
            for weight in blend_policy["class_weight"]
        ]
    configurations = [
        (*configuration, power)
        for power in (
            blend_policy["source_row_count_power"]
            if nli_row_count_balanced
            else blend_policy["source_balance_power"]
            if nli_source_balanced
            else [None]
        )
        for configuration in configurations
    ]
    persisted_features, cache_evidence = None, None
    if nli_cache_dir:
        from message.nli_cache import load

        persisted_features, cache_evidence = load(nli_cache_dir, data, encoder, fitting_device)
    phases = [True] if encoder or not broader else [False, True]
    for weak_negatives in phases:
        fitting_rows = [r for r in training if weak_negatives or r["source"] not in WEAK_SOURCES]
        feature_cache = {}
        cpu_feature_cache = {}
        for feature_set, regularization, weight, source_power in configurations:
            features = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), max_features=100_000, sublinear_tf=True
            )
            if broader:
                from message.features import vectorizer

                if feature_set.startswith("nli_"):
                    features = nli_class(
                        str(encoder),
                        lexical=feature_set == "nli_lexical" or nli_blend,
                        device=fitting_device,
                    )
                elif feature_set == "intent_lexical":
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
            if nli_blend:
                from message.nli_blend import NliBlendClassifier

                classifier = NliBlendClassifier(
                    C=regularization,
                    histogram_weight=float(feature_set.removeprefix("nli_blend_alpha")),
                    class_weight=weight,
                )
            elif nli_histogram:
                from message.nli_histogram import NliHistogramClassifier

                classifier = NliHistogramClassifier(
                    max_depth=int(feature_set.removeprefix("nli_histogram_depth")),
                    l2_regularization=regularization,
                    class_weight=weight,
                )
            else:
                classifier = LogisticRegression(
                    C=regularization, max_iter=1000, class_weight=weight, random_state=42
                )
            pipeline = Pipeline([("tfidf", features), ("classifier", classifier)])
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
            source_weighting = None
            if nli_source_balanced or nli_row_count_balanced:
                if nli_row_count_balanced:
                    from message.row_count_balance import training_weights
                else:
                    from message.source_balance import training_weights

                fit_options["classifier__sample_weight"], source_weighting = training_weights(
                    fitting_rows, fit_options["classifier__sample_weight"], source_power
                )
            conversation_scores = None
            if broader:
                # Candidate classifiers share the same fitted features within each training phase.
                cache_key = "nli_blend" if nli_blend else feature_set
                if cache_key not in feature_cache:
                    nli_cached = feature_cache.get("nli_intent")
                    if feature_set == "nli_lexical" and nli_cached is not None:
                        from scipy import sparse

                        features.fit([r["text"] for r in fitting_rows])
                        feature_cache[cache_key] = (
                            features,
                            *[
                                sparse.hstack(
                                    [
                                        features.lexical_.transform([r["text"] for r in rows]),
                                        matrix,
                                    ],
                                    format="csr",
                                )
                                if rows
                                else None
                                for rows, matrix in zip(
                                    [fitting_rows, validation, diagnostic],
                                    nli_cached[1:],
                                    strict=True,
                                )
                            ],
                        )
                    elif persisted_features is not None:
                        from scipy import sparse

                        features.fit([r["text"] for r in fitting_rows])
                        feature_cache[cache_key] = (
                            features,
                            *[
                                (
                                    sparse.hstack(
                                        [
                                            features.lexical_.transform([r["text"] for r in rows]),
                                            sparse.csr_matrix(persisted_features[name] * 3),
                                        ],
                                        format="csr",
                                    )
                                    if features.lexical
                                    else sparse.csr_matrix(persisted_features[name] * 3)
                                )
                                if rows
                                else None
                                for name, rows in zip(
                                    ["train", "validation", "weak"],
                                    [fitting_rows, validation, diagnostic],
                                    strict=True,
                                )
                            ],
                        )
                    elif nli_encoder and fitting_device == "cpu":
                        features.fit([r["text"] for r in fitting_rows])
                        matrices = []
                        for stage, rows in [
                            ("training", fitting_rows),
                            ("development", validation),
                            ("weak_diagnostic", diagnostic),
                        ]:
                            print(
                                json.dumps(
                                    {
                                        "feature_stage": stage,
                                        "rows": len(rows),
                                        "device": "cpu",
                                        "status": "started",
                                    }
                                ),
                                flush=True,
                            )
                            matrices.append(
                                features.transform([r["text"] for r in rows]) if rows else None
                            )
                            print(
                                json.dumps({"feature_stage": stage, "status": "completed"}),
                                flush=True,
                            )
                        feature_cache[cache_key] = (features, *matrices)
                    else:
                        feature_cache[cache_key] = (
                            features,
                            features.fit_transform([r["text"] for r in fitting_rows]),
                            features.transform([r["text"] for r in validation]),
                            features.transform([r["text"] for r in diagnostic])
                            if diagnostic
                            else None,
                        )
                features, fitting_matrix, validation_matrix, conversation_matrix = feature_cache[
                    cache_key
                ]
                classifier = pipeline.named_steps["classifier"]
                classifier.fit(
                    fitting_matrix,
                    [int(r["label"]) for r in fitting_rows],
                    sample_weight=fit_options["classifier__sample_weight"],
                )
                if nli_source_balanced:
                    classifier.source_balance_ = source_weighting
                if nli_row_count_balanced:
                    classifier.row_count_balance_ = source_weighting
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
                if nli_encoder and fitting_device == "cuda":
                    from message.nli_selection import select

                    threshold, selection, scores, conversation_scores = select(
                        pipeline,
                        validation,
                        scores,
                        diagnostic,
                        conversation_scores,
                        targets,
                        encoder,
                        cpu_feature_cache.setdefault(feature_set, {}),
                    )
                else:
                    selector = select_threshold
                    if nli_channel_stability or nli_row_count_balanced:
                        from message.channel_stability import select as selector
                    threshold, selection = selector(
                        validation,
                        scores,
                        targets,
                        conversation_scores,
                        [r["source"] for r in diagnostic] if diagnostic else None,
                        midpoints=bool(nli_encoder),
                    )
                    if nli_encoder:
                        selection.update(
                            {
                                "development_scoring": "CPU features and threshold selection",
                                "cpu_boundary_cases": 0,
                                "gpu_cpu_max_score_difference": None,
                            }
                        )
                if diagnostic:
                    selection["selection_label_policy"] = (
                        "Explicit channel gates plus separate group-held-out conversations "
                        "assumed benign. Weak labels cannot dilute explicit false positives "
                        "and do not establish acceptance."
                    )
            else:
                threshold = choose_threshold(labels, scores)
            if nli_channel_stability or nli_row_count_balanced:
                classifier.channel_stability_ = selection["channel_stability"]
            result = metrics(labels, scores, threshold)
            candidates.append(
                {
                    "feature_set": feature_set,
                    **(
                        {"l2_regularization": regularization, "max_depth": classifier.max_depth}
                        if nli_histogram
                        else {"C": regularization}
                    ),
                    **({"histogram_weight": classifier.histogram_weight} if nli_blend else {}),
                    "class_weight": weight,
                    "weak_negative_training": broader and weak_negatives,
                    **({"source_balance": source_weighting} if nli_source_balanced else {}),
                    **({"row_count_balance": source_weighting} if nli_row_count_balanced else {}),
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
                    source_weighting,
                )
            print(json.dumps({"completed_candidate": candidates[-1]}), flush=True)
        if not broader or (selected[0][0] and not diagnostic):
            break
    (
        rank,
        pipeline,
        threshold,
        weight,
        feature_set,
        regularization,
        selected_weak,
        source_weighting,
    ) = selected
    control_selected = nli_row_count_balanced and source_weighting["power"] == 0
    if broader and (not rank[0] or control_selected):
        status = "selected_control_not_advanced" if rank[0] else "failed_development_targets"
        write_json(
            output / "selection.json",
            {
                "model_version": version,
                "source_commit": source_commit,
                "dataset_sha256": manifest["dataset_sha256"],
                "split_manifest_sha256": sha256(data / "splits/manifest.json"),
                "candidate_encoder": encoder_manifest if encoder else None,
                "reserved_cohorts": reservations,
                "fitting_device": fitting_device if nli_encoder else None,
                "training_feature_cache": cache_evidence,
                **source_metadata,
                "candidates": candidates,
                "status": status,
                **(
                    {"selected_row_count_balance": source_weighting}
                    if nli_row_count_balanced
                    else {}
                ),
                "test_evaluated": False,
                "external_evaluated": False,
                **(
                    {
                        "classifier_family": "histogram_gradient_boosting",
                        "experiment_protocol": histogram_policy,
                        "experiment_protocol_sha256": sha256(POLICY_PATH),
                        "histogram_classifier_sha256": sha256(
                            Path(__file__).with_name("nli_histogram.py")
                        ),
                    }
                    if nli_histogram
                    else {
                        "classifier_family": "lexical_nli_convex_blend",
                        "experiment_protocol": blend_policy,
                        "experiment_protocol_sha256": sha256(POLICY_PATH),
                        "blend_classifier_sha256": sha256(Path(__file__).with_name("nli_blend.py")),
                        "histogram_classifier_sha256": sha256(
                            Path(__file__).with_name("nli_histogram.py")
                        ),
                    }
                    if nli_blend
                    else {}
                ),
            },
        )
        return {"status": status, "test_evaluated": False}
    fitting_rows = [r for r in training if selected_weak or r["source"] not in WEAK_SOURCES]
    uses_encoder = (
        nli_histogram
        or nli_blend
        or feature_set
        in {
            "semantic_lexical",
            "intent_lexical",
            "nli_intent",
            "nli_lexical",
        }
    )
    if uses_encoder:
        pipeline.named_steps["tfidf"].configure(encoder, device="cpu")
    if nli_row_count_balanced:
        pipeline.named_steps["classifier"].row_count_inputs_ = {
            "dataset_sha256": manifest["dataset_sha256"],
            "split_manifest_sha256": sha256(data / "splits/manifest.json"),
            "training_feature_cache": cache_evidence,
            "reserved_cohorts": reservations,
        }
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
        "selected_C": None if nli_histogram else regularization,
        "weak_negative_training": broader and selected_weak,
        "training_source_counts": dict(Counter(r["source"] for r in fitting_rows)),
        "training_weight_policy": manifest.get("training_weight_policy", {}),
        "contact_independent_features": contact_independent,
        "data": manifest,
        "reserved_cohorts": reservations,
        "training_feature_cache": cache_evidence,
        "release_status": "pending_internal_evaluation",
        "review_requirements": [
            "Two human-reviewed failure examples.",
            "Modern held-out messages and OCR-text validation.",
            "Team agreement on acceptable false positives and missed phishing.",
        ],
        "score_note": "Uncalibrated phishing class score; does not establish safety.",
        "compute": (
            "Colab CPU cached frozen NLI features, lexical blend and inference"
            if nli_blend
            else "Colab CPU cached frozen features, histogram classifier and inference"
            if nli_histogram
            else "Colab CPU frozen-encoder features, Logistic Regression and inference"
            if uses_encoder and fitting_device == "cpu"
            else "Colab GPU frozen-encoder features; CPU Logistic Regression and inference"
            if uses_encoder
            else "Google Colab CPU"
        ),
    }
    if encoder:
        report["candidate_encoder"] = encoder_manifest
        report["candidate_encoder_code_sha256"] = sha256(Path(__file__).with_name("semantic.py"))
        report["candidate_compute"] = "Colab Tesla T4 frozen features; CPU classifiers"
        if fitting_device == "cpu":
            report["candidate_compute"] = "Colab CPU frozen features and classifiers"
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
        "evaluation_stage": "pending_internal_evaluation",
        "reserved_cohorts": reservations,
        "preprocessing_sha256": sha256(Path(__file__).with_name("features.py"))
        if broader
        else None,
        "financial_preprocessing_sha256": sha256(Path(__file__).with_name("financial_features.py"))
        if uses_encoder or feature_set in {"financial_word_char", "intent_word_char"}
        else None,
    }
    if cache_evidence:
        artifact["training_feature_cache"] = cache_evidence
    if nli_histogram:
        from message.nli_histogram import POLICY_PATH

        parameters = pipeline.named_steps["classifier"].configuration()
        report.update(
            {
                "classifier_family": "histogram_gradient_boosting",
                "selected_histogram_parameters": parameters,
                "experiment_protocol": histogram_policy,
                "experiment_protocol_sha256": sha256(POLICY_PATH),
                "seed": 43,
            }
        )
        artifact.update(
            {
                "classifier_family": "histogram_gradient_boosting",
                "histogram_parameters": parameters,
                "histogram_classifier_sha256": sha256(Path(__file__).with_name("nli_histogram.py")),
                "experiment_protocol_sha256": sha256(POLICY_PATH),
            }
        )
    if nli_blend:
        parameters = pipeline.named_steps["classifier"].configuration()
        report.update(
            {
                "classifier_family": "lexical_nli_convex_blend",
                "selected_blend_parameters": parameters,
                "experiment_protocol": blend_policy,
                "experiment_protocol_sha256": sha256(POLICY_PATH),
                "seed": 42,
            }
        )
        artifact.update(
            {
                "classifier_family": "lexical_nli_convex_blend",
                "blend_parameters": parameters,
                "blend_classifier_sha256": sha256(Path(__file__).with_name("nli_blend.py")),
                "histogram_classifier_sha256": sha256(Path(__file__).with_name("nli_histogram.py")),
                "experiment_protocol_sha256": sha256(POLICY_PATH),
            }
        )
    if nli_source_balanced:
        report.update({**source_metadata, "source_balance": source_weighting})
        artifact.update({**source_metadata, "source_balance": source_weighting})
    if nli_row_count_balanced:
        from message.row_count_balance import evidence_sha256

        binding = {
            **source_metadata,
            "row_count_balance": source_weighting,
            "row_count_balance_sha256": evidence_sha256(source_weighting),
        }
        report.update(binding)
        artifact.update(binding)
    if nli_channel_stability or nli_row_count_balanced:
        stability = pipeline.named_steps["classifier"].channel_stability_
        report["channel_stability"] = artifact["channel_stability"] = stability
    if contact_independent:
        artifact["intent_preprocessing_sha256"] = sha256(
            Path(__file__).with_name("intent_features.py")
        )
    if nli_encoder:
        artifact["fitting_device"] = report["fitting_device"] = fitting_device
        artifact["nli_preprocessing_sha256"] = sha256(Path(__file__).with_name("nli_features.py"))
        report["candidate_nli_code_sha256"] = artifact["nli_preprocessing_sha256"]
        report["hypotheses"] = encoder_manifest["hypotheses"]
        if encoder_manifest.get("kind") == "frozen_statement_nli_message_intent":
            artifact["nli_statement_preprocessing_sha256"] = encoder_manifest[
                "provider_code_sha256"
            ]
            report["candidate_nli_statement_code_sha256"] = artifact[
                "nli_statement_preprocessing_sha256"
            ]
        elif encoder_manifest.get("provider_code_sha256"):
            artifact["nli_deberta_preprocessing_sha256"] = encoder_manifest["provider_code_sha256"]
            report["candidate_nli_deberta_code_sha256"] = artifact[
                "nli_deberta_preprocessing_sha256"
            ]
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
    write_json(output / "fitting.json", report)
    write_json(output / "manifest.json", artifact)
    if defer_evaluation:
        return {
            "manifest": artifact,
            "test_evaluated": False,
            "release_status": "pending_internal_evaluation",
        }
    return complete_evaluation(data, output, track)


def complete_evaluation(data, output, track=False, device="cpu"):
    data, output = Path(data), Path(output)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit evaluation code before resuming the fitted checkpoint")
    if (output / "metrics.json").exists() or (output / "failure_review.json").exists():
        raise ValueError(
            "Preserve the first internal evaluation; use verification for reproduction"
        )
    fitted = MessageModel(output, allow_pending_internal=True, device=device)
    artifact = fitted.manifest
    if artifact.get("evaluation_stage") != "pending_internal_evaluation":
        raise ValueError("Model is not a fitted checkpoint awaiting internal evaluation")
    report = json.loads((output / "fitting.json").read_text())
    manifest = json.loads((data / "splits/manifest.json").read_text())
    if (
        sha256(data / "splits/manifest.json") != artifact["split_manifest_sha256"]
        or sha256(data / "processed/messages.csv") != artifact["dataset_sha256"]
        or report["data"] != manifest
        or report["source_commit"] != artifact["source_commit"]
        or report["model_version"] != artifact["model_version"]
    ):
        raise ValueError("Fitted checkpoint data or provenance changed")
    for name in ["train", "validation", "test"]:
        if sha256(data / f"splits/{name}.csv") != manifest["splits"][name]["sha256"]:
            raise ValueError("Fitted checkpoint split changed")
    weak = manifest.get("conversation_development", {})
    if weak.get("rows") and sha256(data / "development-conversations.csv") != weak["sha256"]:
        raise ValueError("Fitted checkpoint weak diagnostic changed")
    for path, expected in manifest.get("evaluation_references", {}).items():
        if sha256(path) != expected:
            raise ValueError("Fitted checkpoint protected reference changed")
    if reserved_cohort_evidence(
        data, manifest, artifact.get("reserved_cohorts", {})
    ) != artifact.get("reserved_cohorts", {}):
        raise ValueError("Fitted checkpoint reserved cohort evidence changed")
    test = read_csv(data / "splits/test.csv")
    scores = fitted.scores([row["text"] for row in test])
    report["test_compute"] = fitted.scoring_compute()
    if device == "cuda":
        fitted.pipeline.named_steps["tfidf"].configure(output / "encoder", device="cpu")
    labels, threshold = [int(row["label"]) for row in test], artifact["threshold"]
    test_result = metrics(labels, scores, threshold)
    print(
        json.dumps({"internal_test": test_result, "next_stage": "CPU single-message latency"}),
        flush=True,
    )
    fitting = [
        row
        for row in read_csv(data / "splits/train.csv")
        if artifact["weak_negative_training"] or row["source"] not in WEAK_SOURCES
    ]
    majority = max(
        set(int(row["label"]) for row in fitting),
        key=lambda label: sum(int(row["label"]) == label for row in fitting),
    )
    report.update(
        {
            "test": test_result,
            "majority_baseline": metrics(labels, [majority] * len(test), 0.5),
            "latency": benchmark(fitted.pipeline, [row["text"] for row in test]),
            "release_status": "pending_independent_review",
            "internal_evaluation_source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "internal_evaluation_code_sha256": sha256(Path(__file__)),
        }
    )
    if artifact["training_scope"] == "broader":
        from message.selection import by_channel

        report["test_channels"] = by_channel(test, scores, threshold)
    failures = [
        {
            "message_id": row["message_id"],
            "label": int(row["label"]),
            "score": score,
            "reviewed": False,
        }
        for row, score in zip(test, scores, strict=True)
        if (score >= threshold) != bool(int(row["label"]))
    ]
    write_json(output / "failure_review.json", failures)
    write_json(output / "metrics.json", report)
    artifact["evaluation_stage"] = "pending_external_verification"
    write_json(output / "manifest.json", artifact)
    (output / "fitting.json").unlink()
    if track:
        from message.track import track as record_run

        record_run(output)
        artifact = json.loads((output / "manifest.json").read_text())
    return {
        "manifest": artifact,
        "test": report["test"],
        "release_status": report["release_status"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="message-0.1.0")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--broader", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--nli-encoder", type=Path)
    parser.add_argument("--nli-cache", type=Path)
    parser.add_argument("--nli-histogram", action="store_true")
    parser.add_argument("--nli-blend", action="store_true")
    parser.add_argument("--nli-source-balanced", action="store_true")
    parser.add_argument("--nli-channel-stability", action="store_true")
    parser.add_argument("--nli-row-count-balanced", action="store_true")
    parser.add_argument("--reserved-cohort", type=Path, action="append", default=[])
    parser.add_argument("--fitting-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--evaluation-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--contact-independent", action="store_true")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--defer-evaluation", action="store_true")
    stages.add_argument("--complete-evaluation", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            complete_evaluation(args.data, args.output, args.track, args.evaluation_device)
            if args.complete_evaluation
            else train(
                args.data,
                args.output,
                args.version,
                args.track,
                args.broader,
                args.encoder,
                args.contact_independent,
                args.defer_evaluation,
                args.nli_encoder,
                args.reserved_cohort,
                args.fitting_device,
                args.nli_cache,
                args.nli_histogram,
                args.nli_blend,
                args.nli_source_balanced,
                args.nli_channel_stability,
                args.nli_row_count_balanced,
            ),
            indent=2,
        )
    )
