"""Load an explicitly configured, checksum-verified model from trusted storage."""

import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import joblib
import sklearn

from contracts.models import MessageScore


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MessageModel:
    def __init__(self, directory, allow_pending_internal=False, device="cpu"):
        directory = Path(directory)
        if device not in {"cpu", "cuda"}:
            raise ValueError("Choose cpu or cuda for model scoring")
        self.device = device
        self._cpu_pipeline = None
        self.cpu_boundary_cases = 0
        self.gpu_cpu_max_score_difference = 0.0
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if (
            self.manifest.get("evaluation_stage") == "pending_internal_evaluation"
            and not allow_pending_internal
        ):
            raise ValueError("Complete internal evaluation before using the fitted checkpoint")
        model_path = directory / "pipeline.joblib"
        if model_path.is_symlink() or sha256(model_path) != self.manifest["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        if self.manifest["sklearn_version"] != sklearn.__version__:
            raise ValueError("Incompatible scikit-learn version")
        expected_preprocessing = self.manifest.get("preprocessing_sha256")
        if (
            expected_preprocessing
            and sha256(Path(__file__).with_name("features.py")) != expected_preprocessing
        ):
            raise ValueError("Incompatible message preprocessing code")
        expected_financial = self.manifest.get("financial_preprocessing_sha256")
        if (
            expected_financial
            and sha256(Path(__file__).with_name("financial_features.py")) != expected_financial
        ):
            raise ValueError("Incompatible financial preprocessing code")
        expected_intent = self.manifest.get("intent_preprocessing_sha256")
        if (
            expected_intent
            and sha256(Path(__file__).with_name("intent_features.py")) != expected_intent
        ):
            raise ValueError("Incompatible contact-independent preprocessing code")
        expected_nli = self.manifest.get("nli_preprocessing_sha256")
        if expected_nli and sha256(Path(__file__).with_name("nli_features.py")) != expected_nli:
            raise ValueError("Incompatible NLI feature code")
        expected_deberta = self.manifest.get("nli_deberta_preprocessing_sha256")
        statement_provider = (self.manifest.get("encoder") or {}).get("kind") == (
            "frozen_statement_nli_message_intent"
        )
        expected_statements = self.manifest.get("nli_statement_preprocessing_sha256")
        if statement_provider and not expected_statements:
            raise ValueError("Missing statement NLI code binding")
        if (
            expected_statements
            and sha256(Path(__file__).with_name("nli_statements.py")) != expected_statements
        ):
            raise ValueError("Incompatible statement NLI feature code")
        if (
            (self.manifest.get("encoder") or {}).get("provider_code_sha256")
            and not expected_deberta
            and not statement_provider
        ):
            raise ValueError("Missing DeBERTa NLI provider code binding")
        if (
            expected_deberta
            and sha256(Path(__file__).with_name("nli_deberta.py")) != expected_deberta
        ):
            raise ValueError("Incompatible DeBERTa NLI provider code")
        multiview = (
            self.manifest.get("model_version") == "message-0.24.0"
            or self.manifest.get("classifier_family") == "lexical_nli_multiview_blend"
            or self.manifest.get("training_objective_experiment") == "lexical_masked_multiview_loss"
        )
        conditional = (
            self.manifest.get("model_version") == "message-0.25.0"
            or self.manifest.get("classifier_family") == "lexical_nli_conditional_linear"
            or self.manifest.get("training_objective_experiment")
            == "conditional_lexical_nli_interactions"
        )
        unknown_objective = self.manifest.get("training_objective_experiment") and not (
            multiview or conditional
        )
        if (multiview and conditional) or unknown_objective:
            raise ValueError("Incompatible dedicated training objective")
        if multiview:
            from message.multiview import validate_manifest

            validate_manifest(self.manifest, device)
            if not statement_provider:
                raise ValueError("Multiview requires its frozen statement NLI provider")
        if conditional:
            from message.conditional_nli import validate_manifest

            validate_manifest(self.manifest, device)
            if not statement_provider:
                raise ValueError("Conditional NLI requires its frozen statement provider")
        blend = self.manifest.get("classifier_family") == "lexical_nli_convex_blend"
        row_count = (
            self.manifest.get("model_version") == "message-0.23.0"
            or self.manifest.get("training_weight_experiment") == "source_family_row_count_balance"
        )
        if row_count:
            from message.row_count_balance import (
                EXPERIMENT,
                POLICY_PATH,
                evidence_sha256,
                load_policy,
                validate_evidence,
            )

            policy = load_policy(self.manifest["model_version"])
            evidence = self.manifest.get("row_count_balance", {})
            validate_evidence(evidence)
            cache = self.manifest.get("training_feature_cache") or {}
            if (
                not blend
                or self.manifest.get("training_weight_experiment") != EXPERIMENT
                or self.manifest.get("row_count_balance_code_sha256")
                != sha256(Path(__file__).with_name("row_count_balance.py"))
                or self.manifest.get("source_balance_code_sha256")
                != sha256(Path(__file__).with_name("source_balance.py"))
                or self.manifest.get("experiment_protocol_sha256") != sha256(POLICY_PATH)
                or self.manifest.get("row_count_balance_sha256") != evidence_sha256(evidence)
                or evidence["power"] not in policy["source_row_count_power"][1:]
                or not self.manifest.get("training_feature_cache")
                or cache.get("device") != "cpu"
                or cache.get("dataset_sha256") != self.manifest.get("dataset_sha256")
                or cache.get("split_manifest_sha256") != self.manifest.get("split_manifest_sha256")
                or set(cache.get("sources", {})) != {"train", "validation", "weak"}
                or cache.get("sources", {}).get("train", {}).get("rows")
                != evidence["training_rows"]
                or not self.manifest.get("reserved_cohorts")
                or self.manifest.get("fitting_device") != "cpu"
                or self.manifest.get("blend_parameters", {}).get("histogram_weight") != 0.1
            ):
                raise ValueError("Incompatible row-count balance protocol binding")
            if (
                self.manifest.get("selection_experiment") != "channel_wilson_bounds"
                or self.manifest.get("channel_stability_code_sha256")
                != sha256(Path(__file__).with_name("channel_stability.py"))
                or self.manifest.get("channel_stability_policy_sha256")
                != sha256(Path(__file__).with_name("channel_stability_policy.json"))
                or self.manifest.get("channel_stability", {}).get("targets_met") is not True
            ):
                raise ValueError("Incompatible channel stability protocol binding")
        elif self.manifest.get("model_version") in {
            "message-0.21.0",
            "message-0.22.0",
        } or self.manifest.get("training_weight_experiment"):
            if self.manifest.get("model_version") == "message-0.22.0" or self.manifest.get(
                "selection_experiment"
            ):
                from message.channel_stability import POLICY_PATH, load_policy

                if (
                    self.manifest.get("selection_experiment") != "channel_wilson_bounds"
                    or self.manifest.get("channel_stability_code_sha256")
                    != sha256(Path(__file__).with_name("channel_stability.py"))
                    or self.manifest.get("channel_stability", {}).get("targets_met") is not True
                ):
                    raise ValueError("Incompatible channel stability protocol binding")
            else:
                from message.source_balance import POLICY_PATH, load_policy

            policy = load_policy(self.manifest["model_version"])
            evidence = self.manifest.get("source_balance", {})
            if (
                not blend
                or self.manifest.get("training_weight_experiment") != "source_family_balance"
                or self.manifest.get("source_balance_code_sha256")
                != sha256(Path(__file__).with_name("source_balance.py"))
                or self.manifest.get("experiment_protocol_sha256") != sha256(POLICY_PATH)
                or evidence.get("power") not in policy["source_balance_power"]
                or self.manifest.get("blend_parameters", {}).get("histogram_weight") != 0.1
            ):
                raise ValueError("Incompatible source balance protocol binding")
        if blend or self.manifest.get("feature_set", "").startswith("nli_blend_alpha"):
            if not blend or not statement_provider:
                raise ValueError("Missing blend classifier code binding")
            for module, key in [
                ("nli_blend.py", "blend_classifier_sha256"),
                ("nli_histogram.py", "histogram_classifier_sha256"),
            ]:
                if (
                    not self.manifest.get(key)
                    or sha256(Path(__file__).with_name(module)) != self.manifest[key]
                ):
                    raise ValueError("Incompatible blend classifier code")
            if device != "cpu":
                raise ValueError("Blend trial requires CPU scoring")
        histogram = self.manifest.get("classifier_family") == "histogram_gradient_boosting"
        if histogram or self.manifest.get("feature_set", "").startswith("nli_histogram_depth"):
            expected_histogram = self.manifest.get("histogram_classifier_sha256")
            if not histogram or not statement_provider or not expected_histogram:
                raise ValueError("Missing histogram classifier code binding")
            if sha256(Path(__file__).with_name("nli_histogram.py")) != expected_histogram:
                raise ValueError("Incompatible histogram classifier code")
            if device != "cpu":
                raise ValueError("Histogram trial requires CPU scoring")
        threshold = self.manifest["threshold"]
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError("Invalid threshold")
        if not 0 < threshold < 1 or self.manifest["positive_class"] != 1:
            raise ValueError("Invalid classifier metadata")
        if self.manifest.get("encoder"):
            if (
                sha256(Path(__file__).with_name("semantic.py"))
                != self.manifest["semantic_preprocessing_sha256"]
            ):
                raise ValueError("Incompatible semantic preprocessing code")
            for name, expected in self.manifest["semantic_dependency_versions"].items():
                if importlib.metadata.version(name).split("+")[0] != expected:
                    raise ValueError("Incompatible semantic dependency: " + name)
            for name, expected in self.manifest["encoder"]["files"].items():
                path = directory / "encoder" / name
                if Path(name).name != name or path.is_symlink() or sha256(path) != expected:
                    raise ValueError("Encoder checksum mismatch")
        self.pipeline = joblib.load(model_path)
        if multiview:
            from message.multiview import validate_fitted

            validate_fitted(self.pipeline, self.manifest)
        if conditional:
            from message.conditional_nli import validate_fitted

            validate_fitted(self.pipeline, self.manifest)
        if histogram:
            from message.nli_histogram import NliHistogramClassifier

            classifier = self.pipeline.named_steps["classifier"]
            if not isinstance(classifier, NliHistogramClassifier) or (
                classifier.configuration() != self.manifest.get("histogram_parameters")
            ):
                raise ValueError("Histogram classifier parameters changed")
        if blend:
            from message.nli_blend import NliBlendClassifier

            classifier = self.pipeline.named_steps["classifier"]
            if not isinstance(
                classifier, NliBlendClassifier
            ) or classifier.configuration() != self.manifest.get("blend_parameters"):
                raise ValueError("Blend classifier parameters changed")
            if (
                not row_count
                and self.manifest.get("training_weight_experiment")
                and getattr(classifier, "source_balance_", None) != self.manifest["source_balance"]
            ):
                raise ValueError("Fitted source balance evidence changed")
            if row_count and getattr(classifier, "row_count_balance_", None) != self.manifest.get(
                "row_count_balance"
            ):
                raise ValueError("Fitted row-count balance evidence changed")
            if row_count and getattr(classifier, "row_count_inputs_", None) != {
                key: self.manifest.get(key)
                for key in [
                    "dataset_sha256",
                    "split_manifest_sha256",
                    "training_feature_cache",
                    "reserved_cohorts",
                ]
            }:
                raise ValueError("Fitted row-count input evidence changed")
            if self.manifest.get("selection_experiment") and getattr(
                classifier, "channel_stability_", None
            ) != self.manifest.get("channel_stability"):
                raise ValueError("Fitted channel stability evidence changed")
        if device == "cuda":
            if not self.manifest.get("encoder"):
                raise ValueError("GPU scoring requires a verified neural encoder")
            import torch

            if not torch.cuda.is_available():
                raise ValueError("GPU scoring requires an available Colab GPU")
        if self.manifest.get("encoder"):
            self.pipeline.named_steps["tfidf"].configure(directory / "encoder", device=device)
        self._directory = directory
        self.positive_index = list(self.pipeline.classes_).index(1)

    def score(self, text):
        score = self.scores([text])[0]
        threshold = float(self.manifest["threshold"])
        return MessageScore(
            model_version=self.manifest["model_version"],
            score=score,
            threshold=threshold,
            label="suspicious" if score >= threshold else "low_risk",
        )

    def scores(self, texts, length_sorted=False):
        if not texts:
            return []
        order = (
            sorted(range(len(texts)), key=lambda i: len(texts[i]))
            if length_sorted and self.manifest.get("encoder")
            else list(range(len(texts)))
        )
        values = self.pipeline.predict_proba([texts[i] for i in order])[:, self.positive_index]
        scores = [0.0] * len(texts)
        for index, value in zip(order, values, strict=True):
            scores[index] = float(value)
        if getattr(self, "device", "cpu") == "cuda":
            threshold = self.manifest["threshold"]
            near = [i for i, value in enumerate(scores) if abs(value - threshold) <= 0.0002]
            if len(near) > 512:
                raise ValueError("Too many GPU scoring boundary cases; rerun this cohort on CPU")
            if near:
                if self._cpu_pipeline is None:
                    self._cpu_pipeline = copy.deepcopy(self.pipeline)
                    self._cpu_pipeline.named_steps["tfidf"].configure(
                        self._directory / "encoder", device="cpu"
                    )
                cpu = self._cpu_pipeline.predict_proba([texts[i] for i in near])[
                    :, self.positive_index
                ]
                difference = max(
                    abs(float(value) - scores[i]) for i, value in zip(near, cpu, strict=True)
                )
                if difference > 0.0002:
                    raise ValueError("GPU/CPU scoring agreement failed")
                self.gpu_cpu_max_score_difference = max(
                    self.gpu_cpu_max_score_difference, difference
                )
                self.cpu_boundary_cases += len(near)
                for index, value in zip(near, cpu, strict=True):
                    scores[index] = float(value)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores):
            raise ValueError("Invalid classifier output")
        return scores

    def scoring_compute(self):
        return {
            "device": self.device,
            "cpu_boundary_cases": self.cpu_boundary_cases,
            "gpu_cpu_max_score_difference": self.gpu_cpu_max_score_difference,
            "boundary_margin": 0.0002 if self.device == "cuda" else None,
        }
