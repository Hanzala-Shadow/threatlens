# ThreatLens ML research source index

[Verified research report](reports/threatlens-ml-research-final.md) · [Artifact inventory](reports/research-artifact-inventory-v1.json)

## Execution and prerequisites

Use Python 3.12 and a separate environment for each experiment's saved dependency set. Install the original lexical environment with requirements.lock and the later encoder environment with requirements-hybrid.in. CatBoost's exact version is in the C.2 training JSON. Required datasets are external licensed inputs. Acquire them under their original terms, following Phase A provenance and C.7–C.8 revision inventories. No raw datasets are published here.

C.8 depends on verified original-shard receipts and a frozen split CSV. The split SHA-256 is 9d4429e4ac4e3d550c2ae699bcab0aa98f3c79a99adff75d5d066349521eef8a. Original PhreshPhish test data are outside this procedure. The fitted checkpoints can be obtained from the private DagsHub catalog by authorized readers, then placed at their recorded paths.

Historical execution order from repository root follows. These commands fit models and should run only for an explicitly requested reproduction in a new output workspace. Existing first-run outputs use overwrite guards.

~~~powershell
python -m url_explain.phase_c1_manifest
python -m url_explain.phase_c2_train_catboost
python -m url_explain.phase_c3_comparison
python -m url_explain.phase_c4_urlbert
python -m url_explain.phase_c5_audit
python -m url_explain.phase_c8_verify_shards --help
python -m url_explain.phase_c8_splits
python -m url_explain.phase_c8_experiment
python -m url_explain.phase_c9_comparison
~~~

Publication verification used parsing and saved-count calculations only. Inference and fit results remain the original historical evidence. The bounded C.12 pilot is archived as feasibility code and is closed.

## Available Python source

| File | Purpose |
|---|---|
| [analyze_unique_corpus.py](analyze_unique_corpus.py) | Measure descriptive feature effects in the deduplicated corpus. |
| [audit_research_data.py](audit_research_data.py) | Audit the research cohorts offline, using the same rows the models see. |
| [benchmark_urlbert_architectures.py](benchmark_urlbert_architectures.py) | Compare saved URLBERT architectures at frozen validation operating points. |
| [benchmark_urlphish.py](benchmark_urlphish.py) | Measure frozen URLBERT policies on the URL-Phish v2 source-transfer cohort. |
| [boosted.py](boosted.py) | Offline URL features for the gradient-boosted candidate. |
| [compare_architectures.py](compare_architectures.py) | Compare a new gradient-boosted classifier against the saved logistic baseline. |
| [compare_deep_link_refits.py](compare_deep_link_refits.py) | Test calibration-only and deep-link refits of the original URL pipelines. |
| [compare_fresh_models.py](compare_fresh_models.py) | Fit two new URL models with shared features and domain-disjoint evaluation. |
| [compare_host_path.py](compare_host_path.py) | Compare separate hostname and path channels with validation-frozen thresholds. |
| [compare_hybrid_url_models.py](compare_hybrid_url_models.py) | Compare semantic and lexical URL models at the same warning budget. |
| [compare_url_components.py](compare_url_components.py) | Measure logistic regression with full URLs, hosts alone, and paths alone. |
| [compare_urlbert.py](compare_urlbert.py) | Evaluate a frozen URLBERT encoder with a new weighted logistic head. |
| [compare_urlbert_channels.py](compare_urlbert_channels.py) | Test URLBERT with separate hostname and path TF-IDF channels. |
| [consolidate_url_corpus.py](consolidate_url_corpus.py) | Build an observation-level URL corpus and audit its normalized population. |
| [data.py](data.py) | Prepare PhiUSIIL for offline lexical modeling. |
| [deduplicate_url_corpus.py](deduplicate_url_corpus.py) | Export one row per scheme-independent URL key from the observation archive. |
| [evaluate.py](evaluate.py) | Evaluate the frozen URL model on the held-out split. |
| [evaluate_external.py](evaluate_external.py) | Measure a frozen ThreatLens model on independently labeled URL text. |
| [evaluate_hannousse_holdout.py](evaluate_hannousse_holdout.py) | Score the unchanged URL candidates on the Hannousse–Yahiouche CSV. |
| [evaluate_rebuild.py](evaluate_rebuild.py) | Score a frozen rebuild on dated phishing and curated benign URL cohorts. |
| [experiment_warn_only.py](experiment_warn_only.py) | Compare the original training mix with a benign deep-link enrichment. |
| [hybrid_serving.py](hybrid_serving.py) | Serve the frozen hostname and path hybrid with its benchmark feature order. |
| [phase_a2_dataset_integrity.py](phase_a2_dataset_integrity.py) | Reconstruct the retained LegitPhish cohort and audit unresolved labels locally. |
| [phase_a3_split_integrity.py](phase_a3_split_integrity.py) | Verify PhiUSIIL partition integrity and construct a stricter development cohort. |
| [phase_a_dataset_audit.py](phase_a_dataset_audit.py) | Audit locally available ThreatLens URL datasets. Run from the repository root. |
| [phase_b1_frozen_comparison.py](phase_b1_frozen_comparison.py) | Read-only Phase B.1 comparison using saved model artifacts and development cohorts. |
| [phase_b2_score_diagnostics.py](phase_b2_score_diagnostics.py) | Compare saved models at retrospective benign-proxy warning budgets. |
| [phase_b3_source_analysis.py](phase_b3_source_analysis.py) | Phase B.3 source-aware, sanitized analysis of frozen URL detector scores. |
| [phase_c10_diagnose.py](phase_c10_diagnose.py) | Replay frozen C.9 inference and audit benign score distribution transfer. |
| [phase_c12_pilot.py](phase_c12_pilot.py) | Bounded, archive-only technical pilot. Emit aggregate evidence only. |
| [phase_c1_manifest.py](phase_c1_manifest.py) | Build and verify Phase C.1 row assignments without fitting models. |
| [phase_c2_train_catboost.py](phase_c2_train_catboost.py) | Fit the Phase C.2 CatBoost candidate using only verified Phase C.1 rows. |
| [phase_c3_comparison.py](phase_c3_comparison.py) | Compare frozen CatBoost and hybrid models on the verified Phase C cohort. |
| [phase_c4_urlbert.py](phase_c4_urlbert.py) | Fit and compare the prespecified Phase C.4 URLBERT candidate. |
| [phase_c5_audit.py](phase_c5_audit.py) | Read-only Phase C.5 score-transfer audit. |
| [phase_c7_intake.py](phase_c7_intake.py) | Audit the official PhreshPhish train projection against historical development sources. |
| [phase_c7_project.py](phase_c7_project.py) | Project pinned PhreshPhish training shards over HTTP without reading HTML. |
| [phase_c8_experiment.py](phase_c8_experiment.py) | Execute the frozen Phase C.8 comparison after all shard checks pass. |
| [phase_c8_splits.py](phase_c8_splits.py) | Freeze the historical Phase C.8 two-publisher split and audit its separation. |
| [phase_c8_verify_shards.py](phase_c8_verify_shards.py) | Verify all authenticated PhreshPhish training shards and their frozen projections. |
| [phase_c9_comparison.py](phase_c9_comparison.py) | Execute the preregistered Phase C.9 matched-publisher comparison. |
| [publish_research_artifacts.py](publish_research_artifacts.py) | Publish existing research weights to the verified private DagsHub bucket. |
| [rebuild_dataset.py](rebuild_dataset.py) | Build a new URL classifier and measure it on domain-disjoint development data. |
| [train.py](train.py) | Train and record the lexical URL baseline. |
| [urls.py](urls.py) | Offline normalization shared by dataset preparation and inference. |
| [validate_training_data.py](validate_training_data.py) | Compare training mixes on development data, then score one independent corpus. |

The hybrid_serving module is included because research replay imports its frozen artifact loader. Application entry points and browser code were excluded from this publication.

## Download models from the team repository

With boto3 installed and your own authorized DAGSHUB_USER_TOKEN set, run python -m url_explain.download_research_model --list from the repository root. Restore a chosen ID using --model ID --output-root . . The [team model catalog](https://dagshub.com/Hanzala-Shadow/threatlens/src/main/s3/threatlens/research-v1) holds shared dependencies and per-model manifests. The downloader verifies each file's digest and size.
