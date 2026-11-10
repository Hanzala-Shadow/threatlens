# Message model repair validation

Models through 0.13.0 remain rejected. Financial coverage and receipt normalization improved some cohorts but failed the full provisional targets. The first multilingual experiment (0.10.0) failed development gates without scoring test or external data. Later paired-family, broader financial, and adapted-encoder trials also failed external checks. Integration and deployment remain pending.

Targets are phishing precision at least 90%, recall at least 85%, and legitimate-message false positives at most 5%. Publisher labels are provisional evidence; independent human review has not been completed.

## Preserved failures

| Model | Cohort | Messages/captures | Precision | Recall | False positives |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.7.0 | roman-screen | 1000 | 42.24% | 53.09% | 49.41% |
| 0.8.0 | financial | 431 | 100.00% | 100.00% | 0.00% |
| 0.8.0 | sms | 5349 | 88.82% | 89.51% | 1.20% |
| 0.8.0 | exais | 2391 | 0.00% | undefined | 32.29% |
| 0.9.0 | financial | 431 | 100.00% | 100.00% | 0.00% |
| 0.9.0 | sms | 5349 | 97.50% | 68.16% | 0.19% |
| 0.9.0 | exais | 2391 | 0.00% | undefined | 12.80% |
| 0.9.0 | indian | 2888 | 64.22% | 94.56% | 68.85% |

For negative-only ExAIS, precision and recall cannot establish phishing detection; the false-positive gate is the applicable target. Zero precision is reported when false alarms exist and there are no positive labels. Undefined ratios remain null in JSON.

## Dataset roles

The 0.7.0 repair added a separate financial training file while excluding the already observed Roman Urdu benchmark. It still failed that observed benchmark. The new financial and Nigerian cohorts were not scored by 0.7.0.

For 0.8.0, the Roman Urdu benchmark was explicitly retired into training/development. Whole template groups remained reserved internally, but its full-corpus fitting score is never independent acceptance. Original 0.6.0 and 0.7.0 failures remain preserved. The financial holdout and ExAIS were first scored after fitting 0.8.0. Their subsequent results are observed external regressions.

For 0.9.0, compact financial fields were normalized and declared training-only receipt examples were paired with fraudulent requests. Reserved messages stayed out of fitting and threshold selection. A separate Indian publisher test was frozen against the fitted model, screened against prior observations, and scored once. It retained 2,888 messages: 1,252 benign and 1,636 fraud. Its collection/generation and independent labels are unaudited. Its result also failed.

These checks expose source/coverage failures and an operating-point tradeoff. They do not identify classical overfitting as the sole cause. A later passing regression would not make an observed source a fresh blind test.

## Reproducibility and storage

| Model | Fitted source commit | MLflow model run |
| --- | --- | --- |
| 0.7.0 | `09b2d74b0cd39f788acd8367424d840bb21dd89a` | [run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/8fc2d444451949888aea6d930670e89f) |
| 0.8.0 | `cf830f0d4d8f6591f770a94ed5c87e293681eabc` | [run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/cafd60e144d4419fb59ff2abf67f3b52) |
| 0.9.0 | `caf380a282d686d5b44db0d1a2c252eeafca1111` | [run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/9dfe3483a7e0496cae9775cb15f6d329) |

Each version retains its model, training metrics, data and evaluation manifests, service proof, and aggregate verification JSON. Versions 0.8.0 and 0.9.0 include private DVC publication and fresh-cache model retrieval checks. Temporary runtime credential configuration was removed. Source-only Git bundles and small reports were transferred to the laptop; raw messages, captures, predictions, and weights stayed in Colab/private DagsHub.

The actual service passed text, HTML email, screenshot/QR, QR-only partial-result, blank-image, and missing-file checks for versions 0.7.0 through 0.9.0. That verifies implementation behavior and exact model versions; it does not override failed model accuracy.

See [data provenance and limitations](../../data/README.md), [the original additional-source failure](external-validation.md), and each `repair-<version>-*.json` file for exact counts, confusion matrices, thresholds, hashes, timings, and roles.

## Controlled-family split correction

The 0.10.0 experiment compared six frozen-encoder candidates. Every candidate failed the controlled notification gate (precision 85.07%, recall 100%, false positives 50% on 77 development examples). The trainer refused to create a model artifact or evaluate any test/external cohort. Its [failed development run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/a80a78eedbb44c3c95a8925599a06c71), selection JSON, encoder manifest, GPU/CPU parity check, and split diagnosis are preserved.

The split audit found 16/20 authored receipt families crossing partitions. Later controls link ordinary receipts and their fraudulent-request variants into whole family groups, retain matched balanced pairs, and protect every earlier external cohort and the original 0.9.0 test. This corrects the training diagnostic; earlier internal scores from the flawed controls cannot establish generalization. External failures remain valid and unchanged.


## Paired-family result

Version 0.11.0 selected frozen multilingual features plus full-message word/character features, C=4 with unweighted classes, using development groups only. All ten declared candidates passed development gates. The saved artifact reproduced its internal test exactly and passed the service proof. Optional CPU length sorting preserved all 80 probe decisions; maximum score difference was 2.12e-9.

| Cohort | Count | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Current internal group test | 4268 | 99.34% | 95.59% | 0.78% |
| Financial text | 431 | 100.00% | 99.64% | 0.00% |
| Controlled financial OCR captures | 120 | 100.00% | 100.00% | 0.00% |
| Historical email | 2050 | 98.92% | 96.84% | 0.11% |
| Historical SMS | 5349 | 94.91% | 79.61% | 0.46% |
| Regional SMS | 685 | 100.00% | 95.81% | 0.00% |
| Previous internal group test | 5201 | 99.43% | 94.14% | 0.82% |
| ExAIS negatives | 2391 | 0.00% | undefined | 26.52% |
| Indian financial | 2888 | 65.67% | 96.70% | 66.05% |

The operating threshold is `0.7973622518846333`; pipeline SHA-256 is `8c9470783811898ac65630e6e80f46812eb867c13786f2a289cd0a153e14f370`; fitted source is `6d95186680516959d8dea5c84189987601cc4bf3`. Verification used source `66118330bf78dc814452d543ebf54635d7fac3ed` and passed 80 code tests. CPU single-message latency was median 60.61 ms and p95 226.88 ms in the recorded Colab runtime.

The paired-family repair fixes the flawed diagnostic but does not resolve external generalization. In particular, Nigerian false positives worsened relative to 0.9.0. Preserve that regression. The next trial adds separately identified weak financial notifications with their own development gate and reserves a new English source before fitting. None of the failed external messages are training inputs; their labels and cohort membership stay fixed.

The [0.11.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/56c49aedfc814a02afdcd84bbfc3d714) is tagged `failed_numerical_targets`. Its linked financial evaluation is run `c868738297f94e9faeca82921faadf80`. Private publication synchronized 34 objects and retrieved the complete model into an empty cache; checksum and CPU inference passed. Temporary runtime credential configuration was removed.


## Broader financial coverage result

Version 0.12.0 added 15,306 assumed-benign financial notifications for fitting and reserved 4,694 whole-group weak development messages. Each weak source had a separate false-positive gate. The original paired-family gold validation/test files stayed unchanged. All ten declared candidates passed development; the sparse word/character model at C=4, unweighted classes, won by the declared ranking. It carries no encoder weights.

| Cohort | Count | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Current internal group test | 4268 | 98.83% | 96.73% | 1.41% |
| Financial text | 431 | 100.00% | 100.00% | 0.00% |
| Controlled financial OCR captures | 120 | 100.00% | 100.00% | 0.00% |
| Historical email | 2050 | 96.37% | 97.89% | 0.38% |
| Historical SMS | 5349 | 92.32% | 84.08% | 0.74% |
| Regional SMS | 685 | 100.00% | 97.67% | 0.00% |
| Previous internal group test | 5201 | 99.21% | 96.27% | 1.16% |
| ExAIS negatives | 2391 | 0.00% | undefined | 32.16% |
| Indian financial | 2888 | 67.41% | 96.33% | 60.86% |
| Reserved English source | 284 | 92.73% | 90.27% | 4.68% |

The reserved English check passed, but the aggregate trial remains rejected. It is now observed regression evidence for subsequent work. That source retained 171 benign and 113 phishing messages after excluding three fragmented publisher rows, four other attack categories, and an exact duplicate. No overlap was detected against 285,842 earlier reference rows. Its labels and collection/generation remain unaudited.

The selected threshold is `0.48621398132487315`; pipeline SHA-256 is `a8a55c16a73fc01d8c7daed7e9cb95d7adb2016db300366e4604a60b24ea2941`; fitted source is `b0b4e7a6c3d2e9760cf17668f7630bd3bf76b595`. Verification used source `9399151ca5cbfbcb35ecb14411d19ac493b61967`, whose CI passed 87 tests, lint, formatting, and contract checks. Single-message CPU latency was median 2.82 ms and p95 13.03 ms. The saved artifact reproduced its test and channel metrics exactly and passed the actual service proof.

The [0.12.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/15f1fc5bf75b41b6aa87d88d41e163f7) is tagged `failed_numerical_targets`; linked financial evaluation is `9afcb0b64eb3414990371fe641229b9c`. Private publication synchronized 35 objects. A fresh empty-cache retrieval passed checksum and CPU inference checks, and temporary runtime credential configuration was removed. Only 162 KB of aggregate reports and DVC pointers were transferred to the laptop.

The post-evaluation contact diagnosis found 312 false alarms among 313 legitimate Indian messages with URL tokens. Neutral-link insertion also flipped an authored benign subscription probe from low risk to suspicious. Generic receipt probes were frequently flagged even without contacts, exposing a broader language-coverage gap. Contact coefficients and these diagnostics do not establish the sole cause. The next correction varies benign contact/numeric formats and fine-tunes the encoder on training groups; held-out messages, original labels, and earlier results remain preserved.

## Contact-format and adapted-encoder trial

Version 0.13.0 retains all 20,000 weak financial parents and applies one deterministic format variation to each. The gold development and test files remain byte-identical to 0.12.0. No evaluation messages enter fitting. After parent-group quarantine, 16,431 varied financial messages enter training; the full training split contains 68,310 messages. The private lineage file binds every varied message to its original parent.

The pinned multilingual encoder was actually fine-tuned on the Colab T4 for two fixed epochs. Development head cross-entropy rose from 0.0395954 after epoch one to 0.0422132 after epoch two while training loss fell from 0.0913786 to 0.0141987. Checkpoint selection therefore retained epoch one. This is a useful overfitting guard; it does not establish absence of overfitting. Test and external predictions did not enter checkpoint selection. Encoder training took 653.77 seconds, with 4,268 successful optimizer steps and two gradient-scaler reductions. Saved weights are float32; the training-only label head remains outside the inference bundle.

All ten downstream candidates passed the declared development gates. Adapted semantic plus full-message lexical features at C=0.1, unweighted classes, won the fixed ranking. The threshold is `0.7142851096330088`; pipeline SHA-256 is `83c4fbb962aaf3fac507a93f1571536f83d0bf8a61f83e68a800e8bd81f4720d`. Fitted source is `e03c6fa073f025ce60b8d39fcf114796ef0c6aee`; adapted encoder weights SHA-256 is `205abd6c772e6657716a856bd6b62e2522b909a898ee6e51c57900ebea8339fe`.

The saved model reproduced its 4,268-message internal test and both channel results exactly. It passed the real service proof. Single-message CPU latency was median 65.08 ms and p95 252.18 ms in the recorded Colab runtime.

| Cohort | Count | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Current internal group test | 4268 | 98.97% | 98.05% | 1.26% |
| Financial text | 431 | 100.00% | 100.00% | 0.00% |
| Controlled financial OCR captures | 120 | 100.00% | 100.00% | 0.00% |
| Historical email | 2050 | 98.94% | 98.42% | 0.11% |
| Historical SMS | 5349 | 87.87% | 91.46% | 1.34% |
| Regional SMS | 685 | 100.00% | 98.14% | 0.00% |
| Previous internal group test | 5201 | 99.12% | 97.20% | 1.31% |
| ExAIS negatives | 2391 | 0.00% | undefined | 32.33% |
| Indian financial | 2888 | 75.06% | 95.48% | 41.45% |
| English source regression | 284 | 84.13% | 93.81% | 11.70% |
| Fresh Malawian human-translated source | 728 | 60.22% | 83.94% | 45.98% |

The Malawian source was frozen after this model was saved and before any of its predictions. Of 824 publisher rows in the two human-translation sheets, exact deduplication left 729; one prior-reference overlap was removed before scoring. The remaining cohort has 330 fraud and 398 normal messages. Its balanced-source population separately failed (70.84% precision, 83.94% recall, 35.19% false positives), as did telecom negatives (69/74 false alarms). The full fresh-source failure confirms that internal performance does not establish generalization. Preserve these first predictions; this source is observed regression evidence for later versions.

The frozen contact diagnosis still found a neutral URL flipping a benign authored receipt from 0.0394 to 0.9295. Plain financial statements and ordinary telecom messages also failed, so destination shortcuts are not the sole coverage problem. No failed evaluation examples are relabelled or consumed as training data.

The [0.13.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/0f1d2b22321e410ca533b94ee47d8589) is tagged `failed_numerical_targets`; linked financial evaluation is `50e59f4785c34e938dda26c4be18ca59`. Private publication synchronized 42 objects and passed complete fresh-cache retrieval, checksum, and CPU inference. Temporary runtime credentials were removed. Only 200 KB of report/pointer contents were transferred to the laptop. GPU/CPU encoder parity differed by at most 1.05e-7; all 80 CPU batch-order probes kept the same decisions (maximum score difference 5.18e-10). Code at fitted source passed 97 tests; the separately committed fresh-source validator passed 102 tests before its first evaluation.

## Contact-independent experiment protocol

Version 0.14.0 removes normalized URL, telephone, email, and numeric tokens before both lexical and encoder representations. Requested actions and negation remain. Destination extraction and downstream service fields stay available. Earlier feature modules remain immutable; a separately checksummed implementation is used for the new model.

The pre-fit projection audit found 30 groups spanning the old training/validation partitions, 23 spanning training/test, three spanning validation/test, and 226 spanning training/weak-development. The old split cannot be reused with the changed representation. Regroup only the prior fitting pool under the new representation, preserve supplied parent/family links, and quarantine components touching every old reserved source and old weak development group. Conflicting projected labels and empty fitting projections are removed before prediction. Weak rows duplicating explicit groups cannot enter gold splits. Make new complete-group gold partitions from the remaining explicit fitting pool; weak negatives remain training/development only. Every previous gold validation/test remains protected, including the unchanged 4,268-message contact test, which gets a separate regression gate. This is a new partition of observed research data, not a fresh independent source.


## Interrupted 0.14.0 attempt

The first attempt prepared a new input with 57,356 training messages, 4,909 gold development messages, 2,943 gold test messages, and 10,930 weak development messages. Regrouping removed 812 fitting rows connected to reserved groups, 2,288 connected to weak development, and two conflicting projected labels. No previous evaluation messages were removed or fitted.

Two GPU epochs completed in 548.46 seconds. Gold-development head loss improved from 0.0530072 to 0.0467967, selecting epoch two. All ten downstream candidates passed development gates. These observations are preserved in [the interrupted-attempt record](repair-0.14.0-interrupted.json); they are saved notebook output rather than a recovered model artifact.

Colab disconnected the active runtime before a fitted model was published. Reconnection to the primary account's GPU was refused because of usage limits. A CPU reconnection opened a new VM with no project, environment, encoder checkpoint, or model artifact. The unpublished weights did not survive. The [interrupted MLflow run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/6e524a7e5d17494fa5ac3d83851db27f) is `KILLED` and explicitly tagged `interrupted_unverified`, with no recovered model artifact. Cached output also records a selected contact-independent semantic/lexical model at C=4, balanced classes, threshold `0.47184793272704023`, and pipeline SHA-256 `5ff07bf2e97ef69ec920d1d086e420463b8bdcdcc9802e7718aa5662fe1e19ee`. Its observed internal test reports 99.53% precision, 97.77% recall, and 0.49% false positives over 2,943 messages. These metrics were not reproduced from a recovered artifact. External verification started, but no completed external report or model publication was captured. The lost first artifact remains unverified; the separately recovered retry is reported below.

The retry workflow now uses CPU preparation, GPU fitting, and CPU verification. Private DVC checkpoints preserve prepared data, the adapted encoder and its parity evidence, and the selected classifier before CPU test scoring or latency measurement. Pending internal checkpoints cannot be used for normal inference or published as completed model runs. Internal evaluation resumes from the exact input and fitted pipeline hashes without refitting, preserves the first results, and records its evaluation source. Commit the printed pointers and receipt before switching runtimes.

## Recovered contact-independent result

The retry input contains 57,356 fitting rows, 4,909 gold development rows, 2,943 gold test rows, and 10,930 weak development rows. Training CSV SHA-256 is `da51db2686d052d6c99abe415bb38044b34b1a1d3ad83daad618bc4c1d22c994`; split-manifest SHA-256 is `9cb6db7d467e955c11da0ee2ee5d7b71322f48600a78b375554a4d0fec39ce3f`. Every prior gold validation/test and external cohort remains excluded from fitting. Prepared data and the newly reserved Bangladesh source were privately backed up before fitting.

The approved FAST student account's T4 completed two encoder epochs using fitted source `07d4ab1e5ff6d3b0fa154e144cc6078cc23c1050`. Development loss improved from 0.0530072 to 0.0467967, selecting epoch two; training took 544.63 seconds. GPU/CPU embedding parity passed with maximum absolute difference 1.27e-7. Encoder weights SHA-256 is `28c95d1e3e2118ed19967e15efcf7a4393519269e89d2a61e1e0e745fc547f18`. Separate encoder and fitted-classifier checkpoints were durable before CPU verification. The GPU was released after fitting.

All ten declared candidates passed development gates. The selected contact-independent semantic/lexical model uses C=4, balanced classes, threshold `0.47184793272704023`, and pipeline SHA-256 `d32598f4301c322f0d47b5aac4b822cc5b84bdd1da3656ebc698519120d7739d`. The primary CPU runtime completed verification without refitting, using evaluation source `c6f8430aee252bbffabce6ee7d9d2d45879fd3ce`. The saved artifact reproduced its internal test and both channel results exactly. It passed the real text, email, OCR/QR, QR-only, blank-image, and missing-file service proof. CPU single-message latency was median 51.28 ms and p95 335.02 ms. All 80 CPU batch-order probe decisions were unchanged; maximum score difference was 3.16e-11.

| Cohort | Count | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Current internal group test | 2943 | 99.53% | 97.77% | 0.49% |
| Financial text | 431 | 100.00% | 100.00% | 0.00% |
| Controlled financial OCR captures | 120 | 100.00% | 100.00% | 0.00% |
| Historical email | 2050 | 99.47% | 98.95% | 0.05% |
| Historical SMS | 5349 | 82.28% | 91.07% | 2.09% |
| Regional SMS | 685 | 100.00% | 99.07% | 0.00% |
| Previous internal group test | 5201 | 99.16% | 97.80% | 1.26% |
| Preserved contact internal test | 4268 | 98.59% | 97.79% | 1.73% |
| ExAIS negatives | 2391 | 0.00% | undefined | 35.88% |
| Indian financial regression | 2888 | 67.60% | 98.72% | 61.82% |
| English source regression | 284 | 81.02% | 98.23% | 15.20% |
| Malawian source regression | 728 | 58.82% | 93.94% | 54.52% |
| New Bangladesh financial source | 415 | 67.80% | 96.77% | 68.26% |

The Bangladesh cohort was reserved before retry fitting and first scored after the model and threshold were saved. Preparation retained 415 messages (248 scam, 167 legitimate), after exact deduplication and removal of four prior-overlap rows. Its full cohort failed, as did the independently selected campaign/label representatives (67.90% precision, 96.76% recall, 68.48% false positives). This fresh-source failure shows that the high internal score does not establish generalization. The first predictions and original labels remain fixed. Bangladesh is now observed regression evidence for subsequent work.

Contact removal eliminated the URL-only score change in the authored probes, but ordinary financial statements remained high-confidence false alarms. Appending the neutral authored information-desk footer could still reverse those decisions. This exposes residual context/source shortcuts; it does not establish a single cause or justify relabelling external failures.

The [0.14.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/4ef793b0381d483eba476c453c720319) is tagged `failed_numerical_targets`; linked financial evaluation is `55d72090dae944a68c4b9d5213ef8172`. Final private publication synchronized 29 further objects and passed complete fresh-cache model retrieval, checksum, and CPU inference. Temporary credential configuration was removed. Only 178,753 bytes of final JSON reports and DVC pointers were transferred to the laptop; raw messages, predictions, and model weights remain private remote artifacts. Earlier data, encoder, fit, and internal checkpoint receipts remain available separately.

## Development-only threshold result

Version 0.15.0 reused the exact 0.14.0 pipeline and encoder. Source `266d6951afdd2a5418b7f610cc98b23c6ef53ca5` and the committed policy fixed a stricter 0.5% development false-positive budget for every explicit population while retaining the original precision and recall gates. The agreed acceptance ceiling remains 5%; the extra development budget is an experimental selection constraint. Frequency scenarios were diagnostics only and could not select a threshold.

The approved FAST T4 scored only 4,909 gold development and 10,930 weak diagnostic messages. None of the 15,435 candidate thresholds was feasible. The failure report's diagnostic threshold is not an approved operating point. No model artifact was created, no internal test or external source was scored, and the parent model stayed unchanged. The [calibration failure](repair-0.15.0-calibration.json) preserves the fixed policy, input/code hashes, and failed selection.

The [0.15.0 development run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/9cc3f7516809472ea5238daea584acb4) is tagged `failed_development_targets`, with `model_artifact_verified=False`, `test_evaluated=False`, and `external_evaluated=False`. Private DVC synchronized two report objects and passed fresh-cache report retrieval. Temporary credentials were removed and the T4 was released. The metadata transfer was 10,411 bytes. Repository CI passed 134 tests, lint, formatting, and contracts at the calibration source.

A threshold-only correction has not established a usable model. Further fitting must address the remaining coverage and context shortcuts using training/development data, retain every failed result, and reserve a new source before claiming new independent acceptance. Independent human label review and genuine device captures remain outstanding.

## Inference-feature experiment in progress

Version 0.16.0 tests frozen multilingual MNLI/XNLI inference features instead of adapting the previous sentence embedding. Six hypotheses and the twelve-candidate comparison were committed before scoring its training/development data. The complete 0.14.0 input, source weights, gold splits, weak diagnostic and protected external references remain unchanged. Training and development use source `3d37673acdc971224d73fb1156c29ebc1acd0c51`. CPU rescoring of development boundary cases precedes each threshold freeze. The agreed acceptance gates remain unchanged.

The FAST student T4 restored 57,356 training and 4,909 gold development rows and passed all 141 code tests before fitting. The pinned provider is `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`, revision `0a71e92a985b6e1ad1828cf67ce9c459639c1dca`. Its weights SHA-256 is `91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b`; feature code SHA-256 is `638e79466feab9c130960082d434b23aafd5349e554058ead4c370817235c0fb`. Three authored GPU/CPU feature checks passed with maximum difference 1.13e-6, including retention of a long-message tail request. This checks implementation, not model accuracy.

The [provider checkpoint](repair-0.16.0-checkpoint-provider.json) synchronized nine private objects before classifier fitting and removed temporary credential configuration. Only 3,518 bytes of provider metadata, parity evidence and a DVC pointer were transferred to the laptop. The completed classifier and verification are reported below; the provider checkpoint does not approve a release.

## Completed inference-feature result

Four of the twelve 0.16.0 candidates passed development gates. The selected combined inference/lexical classifier uses C=4, balanced classes, threshold `0.5470898012926098`, and pipeline SHA-256 `949a0382ef6d63f29559032fdd5c8dca0c9c522316a2d942fc1ab20450ded932`. Development precision was 99.63%, recall 98.52%, and legitimate false positives 0.98%. Its fit and internal checkpoint pointers were committed before later evaluation.

The saved model reproduced the internal test and both channels. Actual CPU service checks passed text, email, OCR/QR, QR-only partial results, blank images and missing files. All 80 authored CPU batch-order probe decisions agreed, with maximum score difference 6.47e-10. Single-message CPU latency over 500 observations was median 101.66 ms and p95 768.41 ms. This is slower than the preceding trial and requires performance review before any handoff.

| Cohort | Count | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Current internal group test | 2943 | 98.92% | 95.80% | 1.13% |
| Financial text | 431 | 100.00% | 100.00% | 0.00% |
| Controlled financial OCR | 120 | 100.00% | 100.00% | 0.00% |
| Historical email | 2050 | 89.52% | 98.95% | 1.18% |
| Historical SMS | 5349 | 88.60% | 86.02% | 1.18% |
| Regional SMS | 685 | 100.00% | 99.07% | 0.00% |
| Previous internal test | 5201 | 98.88% | 95.22% | 1.65% |
| Preserved contact internal test | 4268 | 98.12% | 95.29% | 2.25% |
| ExAIS negatives | 2391 | 0.00% | undefined | 28.44% |
| Indian financial regression | 2888 | 67.53% | 97.37% | 61.18% |
| English regression | 284 | 90.99% | 89.38% | 5.85% |
| Malawian regression | 728 | 62.53% | 76.36% | 37.94% |
| Bangladesh regression | 415 | 65.05% | 97.58% | 77.84% |
| New NEST email bodies | 145 | 58.00% | 84.06% | 55.26% |
| New controlled NEST OCR | 80 | 58.33% | 70.00% | 50.00% |

The new NEST source was frozen and privately backed up before scoring. Of 146 publisher rows, deduplication retained 145 bodies (76 legitimate, 69 phishing), with no detected prior overlap among those retained bodies. Forty messages supply 80 light/dark renderings. NEST is synthetic enterprise email with publisher labels; it is not a representative inbox sample or independent ThreatLens human adjudication. Text counts were 58 true positives, 42 false positives, 11 false negatives and 34 true negatives. OCR produced usable text for every image, with normalized character error rate 0.52%; the classification failures remain with nearly correct extraction. Its original text, images, labels and first predictions remain preserved. NEST is observed regression evidence for later trials.

The larger provider comparison uses the same training/development/test bytes, hypotheses, candidate grid and targets. Authored diagnostic examples in the completed 0.16.0 trial include high-scoring routine confirmations and security warnings; they motivate a stronger provider comparison but do not establish the sole cause of errors. No external labels or scores select the next classifier or threshold. Independent human review and genuine device captures remain outstanding. No trial is accepted for integration or deployment.

The [0.16.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/8319e3a7ffd74d278f33938f8f7275d5) is FINISHED with `failed_numerical_targets` and `verification_targets_met=False`. The linked [financial evaluation](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/1/runs/cd49062d405b48918e8b0256987253d5) is FINISHED and remains `pending_independent_label_review`. Publication synchronized 50 objects and passed complete empty-cache model retrieval, checksum and CPU inference. Runtime credential configuration was removed. Final metadata transfer was 43,725 bytes; raw inputs, images, predictions and weights remain in private remote storage. The publication retry reused the same run IDs after correcting handling of numeric provider case counts; it changed no model or evaluation score.

## Larger multilingual provider checkpoint

The 0.17.0 FAST T4 runtime passed 159 checks before preparation. The pinned mDeBERTa provider uses float32 and batch size 16. Its weights SHA-256 is `65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e`; manifest SHA-256 is `28583543f38016cb53cc96aa45555916efd004ebf975610c805244d423972852`. Three authored GPU/CPU feature checks passed with maximum absolute difference 3.14e-6, including retention of the long-message tail request. Cached and uncached features agreed exactly on those checks. This is implementation evidence, not accuracy acceptance.

Private DVC synchronized eleven provider/checkpoint objects and removed temporary credential configuration. The model/feature source remains pinned; training, development, internal test and weak-label diagnostic inputs remain byte-identical to 0.14.0. Only 4,091 bytes of provider metadata and a DVC pointer were transferred to the laptop. The T4 classifier fit started from source `ed3268ddd0737e3c4808728f55a12a0ea0877580` after verifying those inputs and the committed provider pointer. Its 57,356 training rows contain 54,885 unique contact-independent inputs; caching restores all original rows and weights. The completed selection is recorded below; held-out accuracy verification remains pending.

The separately reserved manual English email source was backed up before classifier selection. Exact metadata filtering and deduplication produced 176 candidates (89 phishing, 87 legitimate). The [preselection overlap audit](repair-0.17.0-phishfuzzer-audit.json) compared them with 318,099 reference rows, including the complete fitting corpus and NEST, and quarantined one phishing overlap. The remaining 175 bodies contain 88 phishing and 87 legitimate messages across 173 campaign/label groups. Their CSV SHA-256 is `7605c8e3bd107632ec5f5974ec081f40f792fbc70ae290fcf7601202a2fcbdec`. No model predictions were made. Bind the final cohort to the frozen pipeline before scoring; its publisher labels and convenience-sample limitations do not establish independent human acceptance.

### Frozen larger-provider fit

Four of twelve 0.17.0 candidates passed development selection. The selected combined inference/lexical classifier uses C=4, balanced classes and threshold `0.8061479955438224`. Pipeline SHA-256 is `64854d0fd5b318236c5f7594d8eab31451139b8c73521082b2d832e83ebd06ab`; fitted source is `ed3268ddd0737e3c4808728f55a12a0ea0877580`. Development counts were 3,457 true positives, 7 false positives, 124 false negatives and 1,321 true negatives: precision 99.80%, recall 96.54%, false positives 0.53%. Two development boundary cases were checked on CPU before freezing the threshold. These are development results, not acceptance.

The [fit checkpoint](repair-0.17.0-checkpoint-fit.json) synchronized four new private objects before internal or external evaluation. The complete model pointer is `ddb970b73cfef0a94917bec34eebc3a6.dir`. Temporary credentials were removed. Only 137,254 bytes of fit metadata and pointers were transferred to the laptop. The fit manifest, full twelve-candidate comparison, environment and signature are preserved separately from later evaluation records.

Authored [provider probes](repair-0.17.0-authored-provider.json), [short-statement diagnostics](repair-0.17.0-atomic-diagnosis.json) and [direct NLI sanity calls](repair-0.17.0-direct-nli-sanity.json) are diagnostic evidence only. Direct identical/contradictory sentence pairs behaved as expected; several longer message-level hypotheses received weak entailment scores. The shorter statements warrant further study but did not change this fit, its hypotheses, candidate grid or threshold. No held-out source was scored by these diagnostics.

The [model-bound manual-email cohort](repair-0.17.0-phishfuzzer-data.json) reproduced the exact preselection audit hash and 175-row membership. Its [private checkpoint](repair-0.17.0-checkpoint-phishfuzzer.json) synchronized four new objects; pointer `bd9804631dd3a547daab43b0941cb6f4.dir` retains the source, messages, seed lineage and frozen-model manifest. The cohort remains unscored. Temporary credentials were removed, and the metadata transfer was 11,745 bytes. Existing regression checks must complete before consuming this additional blind source.

The [controlled wording comparison](repair-0.17.0-wording-comparison.json) uses the same eight authored premises, provider, contact-independent projection and CPU environment for both hypothesis sets. Entailment for the warning example rose from 0.334 with the compound warning hypothesis to 0.967 with the shorter security-code statement. The conditional-fee example rose from 0.353 to 0.910, and the password request in the account-threat example from 0.200 to 0.903. Not every statement improved: the ordinary-work statement weakened, and a routine bill incorrectly supported a completed-payment statement. These are relation-feature diagnostics, not phishing probabilities or an accuracy benchmark. They motivate a separately frozen hypothesis experiment if further repair is needed; 0.17.0 remains unchanged. The diagnostic transfer was 6,999 bytes.

### Internal evaluation of the larger provider

The first 0.17.0 internal test used evaluation source `b4f926b15dba6c828a7d01da0df845ee7dda4296`, with the exact fitted pipeline and threshold. On 2,943 rows it produced 1,393 true positives, 10 false positives, 132 false negatives and 1,408 true negatives: precision 99.29%, recall 91.34%, false positives 0.71%. Email separately passed at 93.62% precision, 92.63% recall and 0.71% false positives; SMS passed at 99.69%, 91.26% and 0.70%. All are internal research-corpus results. Compared with 0.16.0, fewer false alarms came with more missed phishing messages.

Bulk scoring used the T4 at the frozen threshold; no test cases needed the near-boundary CPU fallback. Five hundred actual single-message CPU predictions measured median 1,074.48 ms and p95 10,567.80 ms. This is materially slower than 0.16.0 and must be considered before deployment. The [internal checkpoint](repair-0.17.0-checkpoint-internal.json) synchronized four objects and removed temporary credentials. Its updated model pointer is `cd51b6f8ce39f730269c7d66cdfba2b4.dir`; pipeline SHA-256 remains unchanged. Metadata transfer was 134,109 bytes. Cross-source, OCR and real CPU service verification remain pending; no model is accepted.

### Larger-provider CPU service proof

The actual primary-account CPU service passed text, HTML email, screenshot/OCR with QR, QR-only partial output, blank-image and missing-file checks at source `45942d63ef4045d23d5e7e3281c734c613bf56fd`. Controlled text and email returned low-risk scores; the authored credential-request screenshot returned suspicious. QR-only output retained its link with no message score. Blank and missing files returned their expected error codes. The [HTTP proof](repair-0.17.0-service-proof.json) and [80-probe batch-order check](repair-0.17.0-cpu-batching.json) are preserved. All batch scores agreed exactly, with no decision differences. These validate implementation and controlled cases, not independent accuracy.

The [proof checkpoint](repair-0.17.0-checkpoint-proof.json) synchronized three private objects and removed temporary credentials. It retains the controlled artifacts and responses under pointer `46258fc9ddaaeccc510a3fcb03d8bd64.dir`; batch evidence is separately tracked. Proof metadata transfer was 8,045 bytes. The GPU regression run reproduced the saved internal metrics and passed financial text (431 rows) and all 120 controlled OCR renderings. Remaining external regressions are pending.

The [smaller-provider diagnostic](repair-0.17.0-small-short-diagnosis.json) applied the same eight short statements to the same authored premises using the cached original MiniLM provider. Warning, conditional-fee and account-threat relation scores were 0.836, 0.865 and 0.818 respectively. This is exploratory feature evidence, not a fitted model or held-out accuracy result. Its transfer was 4,458 bytes. The measured cost of the larger provider makes a separately frozen short-statement trial on the smaller provider worth evaluating if cross-source repair is needed.

### Short-statement repair protocol

The first observed 0.17.0 SMS regression produced 390 true positives, 15 false positives, 125 false negatives and 4,819 true negatives. Precision was 96.30%, recall 75.73% and false positives 0.31%; recall failed. The negative-only corpus produced 499 false positives among 2,391 legitimate rows (20.87%), also failing. Remaining first regression outputs are still being preserved. The separately reserved 175 manual-email bodies remain unscored. No threshold adjustment is being made to this rejected model.

The 0.18.0 experiment uses the original pinned MiniLM weights with the eight fixed short statements already studied on authored examples. Training, development, weak diagnostics and internal test retain the original 0.14.0 bytes. Contact projection, head/tail inference, float32, relation aggregation, classifier grid, weights and gates stay fixed; pair batch size is 32. No observed regression text or label is added to fitting. Provider parity, durable backup and fitting remain pending.

All 181 implementation checks passed in the primary Colab CPU environment from a clean committed checkout. New checks cover unchanged provider assets, protocol/code guards, tail aggregation, input deduplication with original-row restoration, serialization, and pre-fit reserved-source exclusion. The mocked deferred fit scores only training/development/weak-diagnostic rows, records reservation evidence and rejects missing or changed statement code before model deserialization. This verifies implementation; it supplies no 0.18.0 accuracy result.

The [actual CPU provider check](repair-0.18.0-cpu-provider-smoke.json) passed at source `edd230114578d5cd349abf0ca369097543e20654`: forty relation features, exact cached/uncached and reordered-duplicate agreement, retained tail request and float32 inference. The [provider manifest](repair-0.18.0-encoder.json) has SHA-256 `29fe94fe1a8267219a26fb03d7a7ea206ca9f1b5c7d92a7ef2d1a79f411d9a87`; original pretrained weight hashes are unchanged. The [CPU checkpoint](repair-0.18.0-checkpoint-provider-cpu.json) synchronized three new private objects under pointer `645af64dd1a6bd77a219583021227b8c.dir`. Temporary credentials were removed. Only 4,515 bytes of metadata and its pointer were transferred locally. GPU parity remains required before fitting.

### Completed 0.17.0 regressions and interrupted publication

The complete first [suite summary](repair-0.17.0-summary.json) rejects the larger provider. Its threshold and fitted pipeline remain unchanged.

| Cohort | Rows/images | Precision | Recall | Legitimate false positives |
| --- | ---: | ---: | ---: | ---: |
| Legacy email | 2,050 | 97.28% | 94.21% | 0.27% |
| Legacy SMS | 5,349 | 96.30% | 75.73% | 0.31% |
| Regional SMS | 685 | 100% | 95.35% | 0% |
| Negative-only ExAIS | 2,391 | — | — | 20.87% |
| Indian regression | 2,888 | 75.53% | 80.56% | 34.11% |
| English regression | 284 | 96.77% | 79.65% | 1.75% |
| Malawian regression | 728 | 67.19% | 51.52% | 20.85% |
| Bangladesh regression | 415 | 72.27% | 93.55% | 53.29% |
| NEST email bodies | 145 | 65.22% | 65.22% | 31.58% |

The saved notebook output retained the first reports and their original summary hashes. Fourteen complete first report files were recovered byte-for-byte, including the NEST text/OCR report; each matches its original SHA-256. MLflow retained eight aggregate artifacts and the fitted-model manifest before the student runtime was terminated. The [interrupted-publication notice](repair-0.17.0-interrupted-publication.json) records the two unavailable internal subset reports and the lost final row-level predictions. Their original checks and hashes remain in the first summary. No evaluations were rerun, thresholds changed, or missing evidence represented as recovered. Original model, input, provider and CPU proof checkpoints remain backed up privately. The 175 reserved manual-email bodies remain unscored.

### CPU fitting after GPU quota exhaustion

Both Google accounts subsequently reported exhausted GPU quota. The approved 0.18.0 continuation uses Colab CPU; no laptop training is required. The explicit CPU fitting option retains the same frozen provider, split bytes, twelve candidates, weighting, midpoint threshold search and numerical gates. CPU scores supply all development decisions, so GPU boundary rescoring is unnecessary for this path. Reports record the actual CPU compute. The provider's successful CPU parity checks remain applicable; GPU parity is required only when running the CUDA path.

All 182 checks passed in a clean Colab CPU checkout, including both CPU and CUDA dispatch, compute reporting, training-only feature extraction and reserved-source guards. CPU fitting is prepared; no 0.18.0 accuracy results exist yet.

The [recovered 0.17.0 checkpoint](repair-0.17.0-recovered-publication.json) synchronized 21 private objects and passed fresh empty-cache model retrieval plus actual CPU inference on a neutral probe. The pipeline and threshold are unchanged. Its current model pointer is `3b57d1c2d7418bab461dae94576e64e2.dir`; recovered first aggregate evidence is `2b25db3f08396dff88e81dec6a89a0cf.dir`. The existing [model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/f231607c3d234ed48a414d1ed3f80076) is FINISHED with `failed_numerical_targets`, `verification_targets_met=False`, and explicit missing-report/prediction tags. The [financial run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/1/runs/2d47c28edd7148b4bd550074625a2fe9) remains FINISHED and pending independent label review. No duplicate run was created. Runtime credentials were removed; 147,585 bytes of recovery metadata and pointers were transferred locally. This recovers the rejected checkpoint and available first aggregates, not the lost row-level predictions.

The 0.18.0 primary-account CPU fit started at source `06c620e712310ee5d001443af088cca64574afc8`, after all 182 checks and GitHub CI passed. Live checks verified 57,356 training rows, 4,909 gold development rows, the exact provider manifest and the unchanged unscored manual-email exclusion evidence. It is extracting training features; no test or external evaluation has occurred. The output-free [primary CPU fitting notebook](https://colab.research.google.com/drive/10QQo3IpchRUeBXkYdVWUIePnb_TujDCH) contains the pinned workflow and hidden temporary credential prompts. Its permission metadata contains only the primary owner.

The verification checkpoint path now accepts additional private stage targets and can log its receipt in the existing model run. It synchronizes DVC first, removes temporary storage configuration, writes and prints the recoverable pointer receipt, then performs the tracking upload. Completed stages can therefore retain recoverable predictions before slower tracking calls. Run metadata must match the model version, fitted source, dataset and threshold; new training runs also log the pipeline hash. All 186 checks passed, including storage failure, a tracking outage after durable backup, and rejection of a different model run. Live private receipt verification remains pending. These changes do not alter the active 0.18.0 fitting source, features, data or selection.

The [live stage receipt](repair-0.17.0-stage-receipt.json) subsequently verified this sequence on private storage at source `6f1efd945e6f6b37a74da1a0e8c88602ae0cad0c`. Existing model, fitting-data and recovered-evidence objects were already synchronized, so no new data objects were uploaded. Temporary storage credentials were removed before the 1,749-byte receipt was logged at `checkpoints/checkpoint-recovered-evidence-message-0.17.0.json` in the existing model run. The checkpoint still marks the model unverified for release and retains its failed evaluation stage.

The base regression runner can now checkpoint each completed cohort before continuing. Default historical scoring behavior remains unchanged; the explicit checkpoint option requires a tracked model and temporary runtime credentials. All 189 checks passed, covering receipt placement outside tracked snapshots and rejection of paths in checkpoint names as well as the earlier storage/tracking failure cases. The repository notebook now contains the current output-free CPU fitting workflow; later verification uses the current branch after fit metadata is committed. This changes evidence durability and documentation, not the active fit or acceptance targets.

The training-only feature cache at source `d61b3bac36a95e0acf924eb770f377c91393963a` passed all 195 implementation checks in Colab and GitHub CI. The [real CPU encoder check](repair-0.18.0-cache-parity.json) produced exact agreement between sharded and ordinary features on 66 training, two gold development and four weak development inputs. No test or external messages were embedded. The cache binds input, provider, preprocessing, code and runtime hashes; it restores original row order and duplicates and resumes completed shards. Later CPU fits can reuse its matrices with unchanged classifier selection. Preparation runs separately in the student account, with private DVC checkpoints and a dedicated MLflow preparation run. The active primary-account 0.18.0 fit retains source `06c620e712310ee5d001443af088cca64574afc8` and has no held-out result yet.

The [first preparation checkpoint](repair-0.18.0-cache-checkpoint-initial.json) synchronized ten private objects containing 8,192 unique training inputs: 1,314,257 bytes in nine files, pointer `8c902f01a1c5a9ac5878dfea7ba83aae.dir`. Storage credentials were removed before its receipt was logged in preparation run `a010d0cd247a4402b31937f3272c7534`. Remote retrieval verified the original receipt and its cache-manifest hash, transferring only 4,666 bytes of metadata and no arrays. The run has no accuracy metrics; anonymous run access returns no data. This is an incomplete preparation snapshot, not a model, a fresh-recovery proof or validation evidence. Preparation continues in Colab, and fitting refuses an incomplete cache.

## Short-statement CPU selection

The first 0.18.0 CPU fit completed from source `06c620e712310ee5d001443af088cca64574afc8` without changing the original 0.14.0 fitting snapshot. All twelve declared candidates were evaluated on development inputs only. The selected NLI/lexical classifier uses C=4, unweighted classes and threshold `0.7956291762774095`; pipeline SHA-256 is `0a12a62e4328007ad3e55f70069b5c532851521b05c36f4fd5f8150e35f10283`.

On the 4,909 development messages it produced 99.91% precision, 95.53% recall and 0.23% false positives (1,325 true negatives, three false positives, 160 false negatives and 3,421 true positives). Both declared channels passed development gates. These scores selected the classifier and threshold; they cannot establish generalization.

The [original fitting report](repair-0.18.0-fitting.json), [pre-test model manifest](repair-0.18.0-fit-model.json), environment and signature preserve the first selection. The [private checkpoint receipt](repair-0.18.0-checkpoint-fit.json) records successful storage synchronization and temporary credential removal. No test or external cohort was scored before this selection checkpoint. It precedes the first internal result below. The separate 175-message manual-email cohort remains reserved and unscored; external regression, service verification and independent acceptance remain pending.

## Completed private feature cache

The separate 0.18.0 preparation run completed all 54,885 unique training, 4,518 unique gold development and 10,763 unique weak development inputs. The completed matrices restore every original row, including duplicates, with shapes 57,356 by 40, 4,909 by 40 and 10,930 by 40. The [final manifest](repair-0.18.0-cache-manifest.json) has SHA-256 `e6f0516d2a98d67a1024c98abd5ce84e11714a35c64a6befa9f0e60e0caea462`; the [private checkpoint](repair-0.18.0-cache-checkpoint.json) contains 74 files totalling 22,955,604 bytes.

The [empty-cache recovery proof](repair-0.18.0-cache-recovery.json) verifies all 74 retrieved files, shard checksums, completed matrix shapes and the unchanged fingerprint in an isolated Colab checkout. Its first upload encountered a tracking-URI configuration error after recovery checks had passed. Setting the HTTP tracking URI uploaded the original proof unchanged; recovery was not repeated. The proof SHA-256 is `cdafd2ed8b570f8c90fa9778fce86b7b43708294a953936fc164cfce38860324`.

The preparation MLflow run is finished with zero accuracy metrics. No labels, test/external embeddings or fitted classifier are stored in the cache. The original 0.18.0 fit did not consume this persistent cache. Cache completion and recovery establish reusable computation, not model accuracy or independent acceptance.

## First 0.18.0 internal CPU result

The original pipeline and threshold were evaluated once after their pre-test checkpoint and source were committed. Evaluation source is `2e5af5f043cb7fda5f155e6047310fea63163268`; fitted source remains `06c620e712310ee5d001443af088cca64574afc8`. No refitting or threshold changes occurred.

| Internal population | Messages | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Complete group-held-out test | 2943 | 99.49% | 89.31% | 0.49% |
| Email | 939 | 95.51% | 89.47% | 0.47% |
| SMS | 2004 | 99.77% | 89.30% | 0.52% |

All three populations pass the provisional numerical targets. The full confusion matrix is 1,411 true negatives, seven false positives, 163 false negatives and 1,362 true positives. This internal research split does not establish independent generalization.

The [original metrics](repair-0.18.0-metrics.json) also record 500 actual single-message CPU calls: median 204.33 ms and p95 2,433.88 ms. The [internal model manifest](repair-0.18.0-internal-model.json) retains pipeline SHA-256 `0a12a62e4328007ad3e55f70069b5c532851521b05c36f4fd5f8150e35f10283` and threshold `0.7956291762774095`. The [checkpoint receipt](repair-0.18.0-checkpoint-internal.json) records four uploaded objects, synchronized private storage and temporary credential removal. The first failure-review rows remain inside the private model directory. External regressions, the reserved manual-email check, real service proof and fresh model recovery remain outstanding.

The [model MLflow run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/40325eb23b40489ab2f98308335f4495) was created once after the internal evidence was committed to both private repositories. Its acceptance and release tags are `pending_external_verification`. The [tracked model manifest](repair-0.18.0-model.json) differs from the internal manifest only by that run ID. The [tracked checkpoint](repair-0.18.0-checkpoint-tracked.json) synchronized two objects and logged its receipt in the model run after temporary storage-credential removal. No external cohort had been scored at this checkpoint.

## Initial 0.18.0 regression checkpoints

Verification source `4b2b3dfc8840c7e20fcdf55d09d21b0d79871161` reloaded the frozen artifact and reproduced every recorded internal metric and both channel results exactly. The [reproduction checkpoint](repair-0.18.0-checkpoint-base-current_internal.json) stores its original aggregate report and row-level predictions privately.

| Financial population | Messages/captures | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Financial text holdout | 431 | 100.00% | 100.00% | 0.00% |
| Controlled financial OCR screenshots | 120 | 100.00% | 100.00% | 0.00% |

The [financial checkpoint](repair-0.18.0-checkpoint-base-financial.json) synchronized five objects and logged its original receipt in the existing model run. This holdout comes from a separate file by the same author as added training; its rendered captures are controlled OCR checks. It does not establish fresh independent generalization or genuine-device performance.

| Internal subset | Messages | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Roman | 92 | 100.00% | 100.00% | 0.00% |
| Notifications | 80 | 100.00% | 100.00% | 0.00% |
| Financial | 363 | 100.00% | 100.00% | 0.00% |

Separate receipts preserve these internal subsets; their original aggregate files are [Roman](repair-0.18.0-roman_internal.json), [notifications](repair-0.18.0-notification_internal.json) and [financial](repair-0.18.0-financial_internal.json). They remain internal diagnostics, not independent acceptance.

The private verification-directory pointer contains all five completed aggregate files; the private data pointer includes their first row-level predictions. After their pointers were committed at `3bfe5c1bc74f1bf33fe5e5352eb37e21ced90448`, the five original reports were retrieved through DagsHub's private content API and verified against their DVC file hashes. Their combined size is 9,127 bytes. Raw messages, captures, predictions and weights stayed in private storage. Remaining external regressions, service verification, fresh model recovery and the reserved manual-email acceptance check remain pending.

At the owner's request, CPU verification was interrupted on 9 November 2026 before shutting down the local computer. The [stop audit](repair-0.18.0-pause.json) confirms no surviving verification process, no runtime reset and cleared temporary credentials. All five original report hashes still match the committed copies. Legacy-email scoring was unfinished and produced no saved predictions or aggregate; it supplies no result. Continuation must restore the existing checkpoint and score only unfinished cohorts, documenting the restarted email stage. Do not rerun the original full suite or overwrite completed evidence. The fitted model, threshold and acceptance status remain unchanged. Automatic continuation is paused until the owner returns.

The owner subsequently authorized continuation and unattended progress checks. The verifier's `--resume-evidence` option checks the stop audit's model, threshold, original report hashes and private prediction hashes before proceeding. Completed text reports are checked against their original rows and stored scores without inference; the financial/OCR report must match its committed original bytes. Completed files are neither rewritten nor scored again. Unfinished stages retain the existing private checkpoint sequence. Incomplete or unexpected first evidence stops continuation for publication repair. This changes recovery behavior only; it supplies no new accuracy result and does not alter the frozen provider, classifier or acceptance targets.

After Colab provisioning recovered, a fresh CPU runtime restored the frozen model, private verification snapshot and original evidence at source `9e9069cd02adaafd4bdec518da81edeccea07176`. The [recovery proof](repair-0.18.0-resume-recovery.json) verifies all five original reports and private prediction hashes through the stop audit, plus all 30 protected evaluation references. It also confirms unchanged reserved manual-email membership. No accuracy inference was repeated. The original 755-byte proof was logged in the existing model run, retrieved unchanged and verified by SHA-256 `c08d5426c8c890c58d839869957fbbc9d9cf02b1f5c0c76fd2b486e3300d4374`. Credentials were removed from temporary storage configuration. Raw inputs, predictions, features and model weights stayed in Colab/private storage. Continuation resumes the unfinished email stage and later regressions without repeating completed tests; independent acceptance remains pending.

## Resumed 0.18.0 regression results

The resumed verifier retains source `9e9069cd02adaafd4bdec518da81edeccea07176`, the original fitted pipeline and threshold. It reused the first five reports and private scores without inference. The interrupted email stage had no saved result and was restarted explicitly; the following results are its first completed email and SMS reports for this model.

| Population | Messages | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Legacy email | 2050 | 97.75% | 91.58% | 0.22% |
| Legacy SMS | 5349 | 97.12% | 72.04% | 0.23% |
| Regional SMS | 685 | 100.00% | 94.42% | 0.00% |
| Previous internal group test | 5201 | 99.64% | 88.18% | 0.48% |
| Preserved contact internal test | 4268 | 99.39% | 89.18% | 0.68% |
| ExAIS negatives | 2391 | 0.00% | undefined | 18.28% |
| Indian financial regression | 2888 | 79.51% | 77.81% | 26.20% |
| English source regression | 284 | 97.73% | 76.11% | 1.17% |
| Malawian source regression | 728 | 68.27% | 43.03% | 16.58% |
| Malawian human-translated subset | 654 | 80.68% | 43.03% | 10.49% |
| Malawian negative-only telco subset | 74 | 0.00% | undefined | 43.24% |
| Bangladesh financial regression | 415 | 71.29% | 89.11% | 53.29% |
| Bangladesh campaign representatives | 412 | 71.43% | 89.07% | 53.33% |
| NEST email bodies and group representatives | 145 | 67.53% | 75.36% | 32.89% |
| NEST controlled OCR screenshots | 80 | 68.42% | 65.00% | 30.00% |

Email passes all three numerical targets. SMS fails the 85% recall target, missing 144 of 515 phishing messages; its confusion matrix is 4,823 true negatives, 11 false positives, 144 false negatives and 371 true positives. The current model therefore fails the agreed cohort requirements even though its internal test passed. These previously observed external sources stayed excluded from fitting; passing them would not establish fresh independent acceptance.

The original aggregate files are [email](repair-0.18.0-email.json) and [SMS](repair-0.18.0-sms.json). Their separate [email](repair-0.18.0-checkpoint-base-email.json) and [SMS](repair-0.18.0-checkpoint-base-sms.json) receipts record private DVC synchronization before the next cohort and receipt logging in the existing model run. The aggregate bytes were retrieved through committed DVC pointers and verified against their original file hashes; row-level predictions remain private. Remaining diagnostics continue with the frozen artifact. The separate 175-message manual-email set remains unscored, and subsequent repairs must use training/development data. No release is approved.

The following [regional report](repair-0.18.0-regional.json) passes its numerical gates with no false positives among 470 legitimate messages and 12 missed phishing messages among 215. Its [private checkpoint receipt](repair-0.18.0-checkpoint-base-regional.json) preserves the first report and predictions before the previous-internal cohort starts. The original 640-byte aggregate was retrieved through the committed DVC pointer and verified against its file hash. This result does not remedy the separate legacy-SMS recall failure.

The [previous internal report](repair-0.18.0-previous_internal.json) passes its numerical gates; it remains a historical internal regression. Its [checkpoint](repair-0.18.0-checkpoint-base-previous_internal.json) preserves the first aggregate and private predictions. The following [ExAIS report](repair-0.18.0-exais.json) fails the applicable false-positive gate: 437 of 2,391 publisher-labelled legitimate messages were flagged, against a maximum rate of 5%. This negative-only source cannot establish phishing recall. Its [checkpoint](repair-0.18.0-checkpoint-base-exais.json) preserves that failure before contact-internal scoring. Both original aggregate files were retrieved through committed private DVC pointers and verified against their file hashes. No scores, labels, threshold or model weights were changed.

The [contact internal report](repair-0.18.0-contact_internal.json) passes, but the [original base summary](repair-0.18.0-base-summary.json) records failed SMS recall and ExAIS false positives. Its [checkpoint](repair-0.18.0-checkpoint-base-summary.json) fixes the exact first base-summary snapshot before later sources extend the cumulative suite. The original 2,641-byte summary was retrieved from that committed snapshot and its eleven report hashes matched the preserved original aggregates. The continuation record confirms that five earlier reports were reused without inference or rewriting.

The subsequent [Indian report](repair-0.18.0-indian.json) fails all three targets: 328 false positives among 1,252 legitimate messages and 363 missed phishing messages among 1,636. The [English report](repair-0.18.0-english.json) fails recall, missing 27 of 113 phishing messages. Both cohorts retain their previous membership and publisher labels, remain excluded from fitting and are observed regressions. Their [Indian](repair-0.18.0-checkpoint-regression-indian.json) and [English](repair-0.18.0-checkpoint-regression-english.json) checkpoints preserve original predictions and reports before the next source. Aggregate bytes were retrieved through committed DVC pointers and verified against original file hashes. The reserved manual-email source stays unscored.

The complete [first suite summary](repair-0.18.0-summary.json) rejects version 0.18.0. It includes the later [Malawian](repair-0.18.0-malawi.json), [Bangladeshi](repair-0.18.0-bangladesh.json) and [NEST text/OCR](repair-0.18.0-nest.json) failures, including human-translated, negative-only and campaign-representative populations. Their private checkpoints were synchronized before the next source. The final [checkpoint receipt](repair-0.18.0-checkpoint-regressions-complete.json) preserves all sixteen cohort reports, the cumulative summary, source predictions and the [contact diagnostic](repair-0.18.0-contact-diagnostic.json). All sixteen original cohort hashes in the final summary match the retrieved aggregate bytes. The earlier base summary remains a separate original file. No accuracy evaluation was repeated to recover publication.

All 80 controlled NEST images were scored. OCR had 96 character edits across 18,594 reference characters, a normalized error rate of 0.52%; image extraction latency was median 4,062.12 ms and p95 6,698.22 ms. These are controlled renderings of 40 messages in two themes, with publisher labels that can require sender or attachment context. They do not establish genuine-device performance or independent acceptance. Both body-text and OCR classification fail the agreed targets. No threshold, label or pipeline changes were made during verification, and the separate 175-message manual-email source remains unscored.

The existing [model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/40325eb23b40489ab2f98308335f4495) remains FINISHED and is tagged `failed_numerical_targets`, with `verification_targets_met=False` and independent acceptance not evaluated. The [tracking receipt](repair-0.18.0-mlflow-failure-record.json) verifies readback of 19 unchanged original artifacts and 75 metrics copied from the saved reports. An initial request for an absent artifact returned a server error; listing existing directories repaired that publication check. No completed scoring or model run was repeated. Original first-stage receipts retain their historical pending status, while the final summary and run tags record rejection.

## Histogram classifier protocol

Version 0.19.0 tests whether shallow tree interactions between the existing forty NLI features improve development selection. The [fixed protocol](../nli_histogram_policy.json) declares twelve candidates: depths 2, 3 or 4, L2 regularization 1 or 10, and unweighted or balanced classes. Each uses 200 boosting iterations, learning rate 0.1, at least 30 rows per leaf, 63 histogram bins and seed 43. Random-row early stopping is disabled; all training and development groups keep their existing roles. This hypothesis does not establish improved generalization.

The experiment reuses the verified training/development cache, unchanged provider weights, 57,356 fitting rows, 4,909 gold development rows and 10,930 weak development rows. Source-confidence weights are unchanged. Candidate and threshold choice use only the existing development gates and ranking. The trainer requires CPU, the complete cache, unscored reservation evidence and deferred evaluation. It binds classifier code, parameters, protocol and cache hashes in the selected artifact. A failed grid preserves its development report without creating a model or scoring internal/external data. No 0.19.0 accuracy or acceptance result exists at this protocol checkpoint.


All twelve 0.19.0 candidates failed the existing development requirements. The [unchanged selection report](repair-0.19.0-selection.json) is 107,420 bytes, SHA-256 `dd62a3cc9f715e8ad4be5f3214f4df973d5afaddb60e1f0e3f172bc76a9b975b`. Its [checkpoint](repair-0.19.0-checkpoint-development.json) synchronizes report-only DVC snapshot `9b5a60ad24a5fdd7bb2d888adfcd14d3.dir`; no pipeline, internal predictions or external results were created. The [development run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/e98c030b25584a18a3c4955557956e5b) is FINISHED with `failed_development_targets`. Its [tracking receipt](repair-0.19.0-mlflow-development-record.json) verifies readback of the original selection, protocol and checkpoint. It is a development selection record, not an accuracy acceptance run.

The first cloud implementation preflight stopped because the DejaVu font package was missing, before any fitting or data restoration. Installing the official Ubuntu `fonts-dejavu-core` package repaired that environment prerequisite; full implementation checks then passed. Fitting reused the verified cache without recomputing NLI embeddings. Temporary credentials were kept in process environment and cleared without writing a credential file.

## Lexical and nonlinear blend protocol

The [0.20.0 protocol](../nli_blend_policy.json) addresses the email and notification development separation lost in the NLI-only trial by retaining the lexical representation. It predeclares twelve convex blends of a linear lexical-plus-NLI classifier and a shallow NLI histogram classifier: histogram contribution 0.1, 0.25 or 0.5, linear C 1 or 4, and unweighted or balanced classes. The tree is fixed at depth 3 and L2 regularization 10; other tree parameters match 0.19.0. Both components fit training data with unchanged source weights. The blend has no trained meta-classifier and uses no in-sample stacking targets.

All candidates share one training-fitted lexical basis plus the verified forty-column cache. The original explicit-channel and weak-source development gates select a candidate and threshold; external regressions and the reserved 175 messages cannot enter selection. The manifest binds both classifier modules, parameters, protocol and cache. CPU, complete cache, reservation evidence and deferred evaluation are required. A selected model must be frozen and privately backed up before held-out inference. A failed grid preserves its full selection report and creates no pipeline. No 0.20.0 fitting or acceptance result exists at this protocol checkpoint.


The 0.20.0 CPU grid completed from source `89b6d66a53b9d806df6702321d9b180803328f7a` after all 228 cloud implementation tests passed. Eight of twelve candidates met development gates. The [original fitting report](repair-0.20.0-fit-fitting.json) selects linear C 4, unweighted classes and histogram contribution 0.1 at threshold `0.7749011605400795`. The [frozen manifest](repair-0.20.0-fit-manifest.json) binds pipeline SHA-256 `97850e14c3903c183a28053e0894b3b9bc67bb9ed5de4427d1593074d03bafe7`. The [private fit checkpoint](repair-0.20.0-checkpoint-fit.json) preserves DVC snapshot `e7e1c703d1129098af536bc210ed2ab3.dir` before any held-out inference. No internal/external evaluation or reserved-source scoring had occurred at this checkpoint. Development selection does not establish acceptance.


The [first internal checkpoint](repair-0.20.0-checkpoint-internal.json) records 2,943 held-out rows at 99.56% precision, 88.52% recall and 0.42% legitimate false positives. Email and SMS channel gates pass. The original first aggregate was privately checkpointed before latency testing, then the completed model/report stage was backed up before tracking. The single [0.20.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/9be4c94dce774e3aa7763f08de00976a) is FINISHED and pending external verification. The unchanged threshold is `0.7749011605400795`. The real 500-call CPU benchmark records median 213.51 ms and p95 2,112.86 ms. These internal results do not establish independent acceptance.

Cohort checkpoint publication now supplies private S3 credentials through temporary process environment only, validates the committed private storage endpoint and restores the prior environment after success or failure. It writes no credential configuration file. This publication change preserves the frozen classifier, provider, threshold and data. Fresh cloud model recovery precedes the frozen regression suite; its internal reproduction is a separate saved-artifact verification check, with the original internal report retained unchanged. The reserved manual-email source remains unscored until every earlier gate passes.


The [0.20.0 tracking verification](repair-0.20.0-mlflow-internal-record.json) read back the original model manifest, internal metrics and all three internal checkpoint receipts unchanged from the same model run. Its six recorded internal/latency metrics match the preserved report. No additional model run or accuracy scoring was performed for this publication check.


The [0.20.0 recovery proof](repair-0.20.0-recovery.json) verifies actual empty-cache retrieval in a separate Colab checkout, all 14 model files, seven OCR assets and 30 protected evaluation references. Model, threshold and original internal report hashes match. The unchanged 175-message membership is bound to this selected model, privately checkpointed and remains unscored. Proof creation initially assumed a nonexistent OCR manifest filename; it was repaired using the actual seven-file inventory. A subsequent MLflow artifact upload required the global tracking URI to be set explicitly. Only metadata creation/upload was repaired: the saved original proof was read back byte-for-byte from the existing model run, with no repeated restoration, membership preparation or inference. Fresh-recovery regression verification follows this committed checkpoint.

The [recovered-artifact internal report](repair-0.20.0-current_internal.json), produced at verification source `61a0ddd5253f808a72dc9f0280b2c420965d79fb`, reproduces the original 2,943-message metrics and both channel results exactly. It has its own [private checkpoint](repair-0.20.0-checkpoint-base-current_internal.json) and predictions; the first internal evidence remains unchanged. The fitted source is still `89b6d66a53b9d806df6702321d9b180803328f7a`, with the same pipeline and threshold.

The [financial report](repair-0.20.0-financial.json) records 100% precision and recall with no false positives for 431 texts and 120 controlled screenshots. The [Roman Urdu internal report](repair-0.20.0-roman_internal.json), covering 92 messages, and [notification internal report](repair-0.20.0-notification_internal.json), covering 80 messages, also achieve 100% precision and recall with no false positives. Each original report and its predictions were synchronized privately and its receipt logged in the existing model run before the next cohort. These internal and controlled checks do not establish independent acceptance.

All four original aggregate files were retrieved through the committed private DVC snapshot `0da046d8936875bfada8e9b8b351c911.dir` after its pointers and receipts were synchronized to both Git mirrors in `648b81669cb3cc0bf01e2d0a9e1c531dabfd4eca`. Original file hashes, protected input membership, frozen model and threshold were verified; no report was reconstructed and no accuracy computation was repeated for publication. The remaining frozen regressions are pending, and the separate 175-message source remains unscored.

The subsequent [financial internal report](repair-0.20.0-financial_internal.json) covers 363 messages and also records 100% precision and recall with no false positives. Its [original checkpoint](repair-0.20.0-checkpoint-base-financial_internal.json) was synchronized to both mirrors in `4573506e1ea0187189eb7b2eb6979786611cb316` before retrieving the 616-byte aggregate from private DVC snapshot `998ed4c6a6a0a1fc3ff79a39172c81be.dir`. The original aggregate SHA-256 is `62cec445bb3b116948db89ac9d5a59e9eb67f671a1b2d41eac0932e8dc0caabf`. Earlier report bytes, model and threshold remain unchanged. This is an internal regression; external verification and independent acceptance remain pending.

The first [0.20.0 email regression](repair-0.20.0-email.json) passes the numerical targets on 2,050 messages: 97.74% precision, 91.05% recall and 0.22% legitimate false positives. Its confusion matrix contains 1,856 true negatives, four false positives, 17 false negatives and 173 true positives. This observed source remains excluded from fitting and does not establish fresh independent acceptance.

The [email checkpoint](repair-0.20.0-checkpoint-base-email.json) privately preserved its first predictions and report before SMS scoring. Its thin pointers were synchronized to both mirrors in `b4d0143cf160820d94f0e283a68b03cb1c320fb2` before retrieving the original 675-byte report from DVC snapshot `b132d6838de6cf74fb612d1c4edbda8d.dir`. Aggregate SHA-256 is `6dd58c0fbe0253a361965d03b5c2ffd6fa098bb0410dc0e8296dbd76b7942c0d`. Original file hash, protected dataset membership, model and threshold were verified without repeating accuracy computation. The remaining frozen cohorts are pending, and the reserved 175-message source stays unscored.

The first [0.20.0 SMS regression](repair-0.20.0-sms.json) fails the recall requirement: 69.71% against the required 85%, with 156 missed phishing messages among 515. Precision is 97.03% and the legitimate false-positive rate is 0.23%; the full confusion matrix is 4,823 true negatives, 11 false positives, 156 false negatives and 359 true positives across 5,349 messages. This observed external source remains excluded from fitting. Version 0.20.0 therefore fails the agreed cohort targets already: release remains blocked and its reserved 175-message source must stay unscored even if later cohorts pass.

The [SMS checkpoint](repair-0.20.0-checkpoint-base-sms.json) preserves the original first report and private predictions before regional scoring. Receipt and pointers were synchronized to both mirrors in `8c8b2bb16a71b0f048655744042a13d822062843` before retrieving the original 678-byte aggregate from DVC snapshot `397ed598363b8a2731f441ddc209fbd4.dir`. Aggregate SHA-256 is `ea0251c8fb422ae760f0822bc924299f431f65919c54f08216fd6a9fe8668c82`. Original hashes, protected membership, frozen model and threshold were verified without repeating inference or changing labels. The active suite continues to preserve its remaining first results; any later repair must use training/development data under a new protocol committed before fitting.

The [0.20.0 regional report](repair-0.20.0-regional.json) passes on 685 messages with 100% precision, 94.42% recall and no false positives: 470 true negatives, zero false positives, 12 false negatives and 203 true positives. Its [original checkpoint](repair-0.20.0-checkpoint-base-regional.json) preserved first predictions and aggregate before previous-internal scoring. Pointers and receipt were synchronized to both mirrors in `e468817510e0ecec4466ba9d62ff90ca09c49f9d` before retrieval from DVC snapshot `69917024c8a2f25ca66a6c36974715d1.dir`. The original 640-byte aggregate has SHA-256 `c649fa93bbb4d890b437835c1ef1d5a73defc6ffc7001af5a163822c2dc818dd`; original DVC hash, protected membership, frozen model and threshold were verified. This observed regression does not remedy the SMS recall failure or establish independent acceptance. No inference was repeated for publication.

The [0.20.0 previous-internal report](repair-0.20.0-previous_internal.json) passes on 5,201 messages with 99.64% precision, 87.29% recall and 0.48% legitimate false positives. Its confusion matrix is 2,052 true negatives, ten false positives, 399 false negatives and 2,740 true positives. This remains a historical internal regression and does not establish independent acceptance or remove the SMS release block.

Its [original checkpoint](repair-0.20.0-checkpoint-base-previous_internal.json) privately preserved first predictions and report before ExAIS scoring. Receipt and pointers were synchronized to both mirrors in `457a16747611b8653623572a76bd20e0c79cdc8f` before retrieving the original 672-byte aggregate from DVC snapshot `5f80d2ef2a0dbcd3686d0f29a4ff19d8.dir`. Aggregate SHA-256 is `16fa3872d82c74432475018e10dcf41f221afde17e20eeaccc266e957a0789c9`. Original DVC hash, protected input membership, frozen model and threshold were verified without repeating accuracy computation.

The first [0.20.0 ExAIS report](repair-0.20.0-exais.json) fails the applicable false-positive target: 418 of 2,391 publisher-labelled legitimate messages were flagged, a rate of 17.48% against the maximum 5%. The confusion matrix contains 1,973 true negatives and 418 false positives, with no positive-labelled messages. Phishing recall is therefore undefined. This observed negative-only source remains excluded from fitting; its failure adds to the existing SMS recall failure and keeps release blocked.

The [ExAIS checkpoint](repair-0.20.0-checkpoint-base-exais.json) privately preserved the first report and predictions before contact-internal scoring. Receipt and pointers were synchronized to both mirrors in `2444115d91d50041983ed9a5662d5c3de4673e3f` before retrieving the original 628-byte aggregate from DVC snapshot `7f59a58041fe005c32a4e9256faa701e.dir`. Aggregate SHA-256 is `5602f1a3746b64f10aa3afdc37ca5d215bf853a188077007c2ce97544dced017`. Original DVC hash, protected input membership, model and threshold were verified without repeating inference or changing labels. The remaining first results continue under the frozen protocol, and the reserved 175-message source stays unscored.

The [0.20.0 contact-internal report](repair-0.20.0-contact_internal.json) passes with 99.29% precision, 89.05% recall and 0.78% legitimate false positives across 4,268 messages. Its confusion matrix is 1,896 true negatives, 15 false positives, 258 false negatives and 2,099 true positives. This remains a historical internal regression.

The separate [first base summary](repair-0.20.0-base-summary.json) preserves all eleven original cohort hashes and records failed SMS recall and ExAIS false positives. Its 2,301 original bytes have SHA-256 `1e50ccff904fddc3153f398cce77dd644f46887e784328cac8d71a9b57e457b7`. The [dedicated checkpoint](repair-0.20.0-checkpoint-first-base-summary.json) backs up the unchanged copy at `artifacts/base-summary-message-0.20.0.json`, DVC MD5 `dbb70677e6ac05460da226d2b77a900c`, before later cumulative summary updates. All eleven hashes and fourteen gate decisions were verified against the original aggregates. This first summary must remain separate from the later final cumulative summary.

The [Indian report](repair-0.20.0-indian.json) fails all three targets: 79.78% precision, 76.47% recall and 25.32% legitimate false positives across 2,888 messages, with confusion matrix `[[935,317],[385,1251]]`. The [English report](repair-0.20.0-english.json) fails recall at 76.11%, missing 27 of 113 phishing messages; precision is 97.73% and the legitimate false-positive rate is 1.17%. Both sources retain their original membership and publisher labels, remain excluded from fitting and are observed regressions. No model, threshold or label changes were made.

Original contact, first-summary, Indian and English receipts and thin pointers were synchronized to both private mirrors in `213d9436b2ca6ea85b0f6413df32375899d5e71e` before original Content/Raw retrieval. Original aggregate byte/hash checks passed: contact 672 bytes, SHA-256 `5248028b6f502a5f650f4cb97f107eef5b66cbb4df9d513e849cc1ad711a8a4c`; Indian 1,314 bytes, `a3904d851f341c964282ec60053bceec52563e88d528975313ee873cfc4dc819`; English 1,233 bytes, `43daff16015849699d9071fdfb852dc3ad3725ee8524bd3433cfeace670a4eb9`. Private predictions were checkpointed before each next source. No completed inference was repeated for publication, and release remains blocked with the reserved source unscored.

The [0.20.0 Malawian report](repair-0.20.0-malawi.json) fails all three targets across 728 messages: 68.09% precision, 38.79% recall and 15.08% legitimate false positives, with confusion matrix `[[338,60],[202,128]]`. Its human-translation and negative-only telecom subgroup results remain intact in the original report. Translation and publisher annotation limitations prevent treating it as independent acceptance.

The [Bangladeshi report](repair-0.20.0-bangladesh.json) fails precision and false-positive targets across 415 messages: 71.19% precision, 86.69% recall and 52.10% legitimate false positives, with confusion matrix `[[80,87],[33,215]]`. The complete campaign-representative results and selection policy remain unchanged in the original report. Both sources retain their protected original membership and labels and remain excluded from fitting.

Their [Malawi](repair-0.20.0-checkpoint-regression-malawi.json) and [Bangladesh](repair-0.20.0-checkpoint-regression-bangladesh.json) first checkpoints were privately synchronized before each next source. Thin pointers and receipts were committed to both mirrors in `7b34dec0fbf9e2c0201542773c77fd6775f1ad6a` before original Content/Raw retrieval. The original Malawian aggregate is 2,143 bytes, SHA-256 `446b3704a6e6a3f55724c0fdc0f8b987c90283b2aa722dab911993e80adf12bc`; the Bangladeshi aggregate is 1,897 bytes, `3183506ad381f44ba55107565a917cde9d147e3552f65e99fd0f6cbdd3930d54`. All original subgroup results, file hashes, protected membership and frozen model/threshold bindings were preserved without repeating inference. NEST/OCR diagnostics remain pending and cannot remove the existing release block.

The [complete first 0.20.0 summary](repair-0.20.0-summary.json) rejects this candidate. Its 3,344 original bytes have SHA-256 `df4cec6614ddb00888d7b37a1ab8cb8e57a5e83b0fbcdd32cd07831bf75e424f`; all sixteen original report hashes and twenty-four gate decisions were verified. The eleven-cohort [first base summary](repair-0.20.0-base-summary.json) remains separate and unchanged. The completed Colab cell confirmed private checkpoints, the reserved source remaining unscored and temporary credentials cleared.

The final [NEST report](repair-0.20.0-nest.json) fails all three classification targets. Body text and campaign representatives have 67.57% precision, 72.46% recall and 31.58% legitimate false positives across 145 messages, with confusion matrix `[[52,24],[19,50]]`. All eighty controlled OCR images were scored: precision 66.67%, recall 60.00% and false positives 30.00%, with matrix `[[28,12],[16,24]]`. OCR itself made 96 character edits across 18,594 reference characters (0.52% normalized error rate), with median extraction latency 4,058.89 ms and p95 6,830.53 ms. These light/dark renderings of forty synthetic messages do not establish genuine-device performance or independently reviewed acceptance. All source limitations and nested populations remain intact.

The [NEST checkpoint](repair-0.20.0-checkpoint-regression-nest.json) and [final checkpoint](repair-0.20.0-checkpoint-regressions-complete.json), including the final report snapshot and [contact diagnostic](repair-0.20.0-contact-diagnostic.json), were synchronized to both private mirrors in `091e8efb7e90f5e0fb1abf66d4815704391e1d93` before original Content/Raw retrieval. Final report snapshot DVC MD5 is `926d2eb64a56395e2df92aa37f80fb09.dir`, with 26,894 bytes across seventeen files. The original NEST aggregate is 3,862 bytes, SHA-256 `90e3b877ade967841e2bfe95e237d27a2fc992bfe5df98652b4af4012548b65c`; the original diagnostic is 3,839 bytes, SHA-256 `35a3e259e2dd5e27bd9163966716bdf8660f4e0b70abc8e390938d254c3acee1`. No inference, fitting or threshold selection was repeated for publication. The frozen model and threshold are unchanged; release remains blocked and this candidate must never score the reserved 175-message source.

The existing [0.20.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/9be4c94dce774e3aa7763f08de00976a) remains FINISHED and now records `failed_numerical_targets`, `verification_targets_met=False`, independent acceptance not evaluated and the reserved source unscored. The [publication receipt](repair-0.20.0-mlflow-failure-record.json), SHA-256 `b65a6d81eb046237c23e8902f7fc3358858a6d9513f0057ac6af4d56b5384076`, confirms readback of nineteen unchanged original aggregate artifacts, seventy-five metrics copied from them and all nineteen original stage receipts. The first pending receipts retain their original bytes. No model run, fitting, accuracy inference or threshold selection was repeated for this record.

## Training-source balance protocol

Version 0.21.0 tests a training-metadata hypothesis: source volume can dominate the objective when one weak-negative source supplies 29,287 rows and a phishing-email source supplies 342. The [fixed protocol](../source_balance_policy.json) retains the frozen provider, preprocessing, lexical basis, cache, labels, exclusions and original development gates. It compares twelve candidates: training-source balance powers 0, 0.5 or 1, linear C of 1 or 4, and unweighted or balanced classes. The unchanged convex blend fixes histogram contribution at 10%. The four power-zero candidates are controls and do not advance to held-out scoring if selected.

Family membership uses training source names only. FINEE variants, financial variants, Pakistan variants and notification variants each share a family; other source names remain distinct. For original confidence-weight mass M_g and mean family mass mean_M, each row's original weight is multiplied by `(mean_M/M_g)^power`. A global rescaling preserves the original total confidence-weight mass; power zero preserves every original weight exactly. Neither labels nor scores determine these factors. Class balancing, where selected, multiplies these supplied weights as in the original classifier. The report records each family's row count and weight mass, and the saved classifier binds the selected weighting evidence.

Only the original training and development roles may fit, select candidates or select the threshold. Tests use synthetic fixtures to verify weighting, exact cache reuse, exclusion of test/reserved text from fitting, failed-development isolation, inference parity and loader guards. This protocol must be committed before actual fitting; no 0.21.0 accuracy or independent-acceptance result is established here. Any selected non-control requires its own private freeze before first internal scoring. All prior first evidence and rejections remain unchanged.

The 0.21.0 CPU fitting experiment completed at source `789e1c746582fc0c87b20c7c67a7d97a7e8e3530` after 247 local and cloud implementation checks passed. All twelve candidates passed the unchanged development gates. Development ranking selected source-balance power 1, linear C=4, no class balancing and the fixed 10% histogram contribution. Threshold `0.40845782315089807` was chosen solely from the existing development roles; pipeline SHA-256 is `dd73954f6f564ee1520588e77da35cf55377f0d13b20d64893ff5a6a92a54f25`. This is a non-control development selection, not an acceptance result.

The [original fitting checkpoint](repair-0.21.0-checkpoint-fit.json), SHA-256 `a29a03e85fe5f6ff25bfdd0a7830a8236478cda20867fe4176e5f5b58b2f2a14`, confirms private DVC snapshot `9ae6d112712d7f992ff01726d7d20f5d.dir`, 453,917,862 bytes across thirteen files. Receipt and pointer were synchronized to both private mirrors in `134ffcfda36cfc372709ca31186f258ba5ec6bc7` before original Content/Raw retrieval. No internal, external or reserved-source inference preceded this freeze. Temporary credentials were cleared.

The unchanged [fitting report](repair-0.21.0-fit-fitting.json) is 154,302 bytes, SHA-256 `2fdfd758658345db0c858931c23f758a60631d8e176e1422044f3c1245c8659b`; the [pretest manifest](repair-0.21.0-fit-manifest.json) is 8,752 bytes, SHA-256 `44fa67796a5712f37dbb1c45c519fae7ebe2631bc994d55cb948872a3ac8f033`. Original DVC file hashes, all twelve grid points, selection ranking, original training counts and confidence-weight mass formula were verified. Weights, raw inputs and matrices stayed in Colab/private storage. These originals remain separate from any later internal report, and the reserved 175-message source remains unscored.

The [first 0.21.0 internal report](repair-0.21.0-internal-first-report.json) and [full original metrics](repair-0.21.0-internal-metrics.json) reject the candidate because email precision is 87.85%, below 90%. Its 939-message email channel has 831 true negatives, thirteen false positives, one false negative and 94 true positives: recall 98.95%, legitimate false positives 1.54%. The 2,943-message aggregate passes with precision 98.66%, recall 96.59% and false positives 1.41%; SMS also passes with precision 99.49%, recall 96.43% and false positives 1.22%. Passing aggregate/SMS results do not override the failed email requirement. Version 0.21.0 must not advance to external or reserved-source scoring.

The first aggregate was privately checkpointed before 500 single-message CPU latency calls, whose median was 223.59 ms and p95 2,402.08 ms. The original first report is 348 bytes, SHA-256 `8b9ddb72c2ccead2bb30d2691bf358249ef5292a6663aac88a0578aaf6bfecad`; metrics are 156,604 bytes, `1d89b3957bdca7649c74afcfa3bb31023771e60cbf2eacea3c50a39248aeb921`; the [updated manifest](repair-0.21.0-internal-manifest.json) is 8,784 bytes, `d423ac052209f0ad1cf77684581e425635cc157c02ada7a9d9a2f36ceb854d8b`. All three original internal receipts and DVC pointers were synchronized to both private mirrors in `116649e4496f04d7340688e75c1d66552564902e` before Content/Raw retrieval. The final model snapshot is `b4bb26fe2db441e8d020682942173dd8.dir`, 453,932,199 bytes across fourteen files. Pipeline and threshold remain unchanged; pretest evidence stays separate.

The single [0.21.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/3b88ce6047954ec18e4b6b63750fd9e6) is FINISHED with `failed_internal_targets`, `internal_targets_met=False`, independent acceptance not evaluated and external/reserved scoring false. The [readback receipt](repair-0.21.0-mlflow-internal-record.json), SHA-256 `dee526e363dda2ca7c0cbf07c6d7b950146684e302ef147884a1f625763c14eb`, verifies six unchanged original artifacts and six original metrics in that same run. It also records the failed email gate. No model run, fitting, scoring or threshold selection was repeated for publication. Release remains blocked; further repairs must fit and select only on training/development data under a new committed protocol.

## Gold development channel uncertainty protocol

Version 0.22.0 adds a fixed development-selection filter. The [committed protocol](../channel_stability_policy.json) uses the original development evidence as its motivation: the selected 0.21.0 development email result had 78 true positives and eight false positives, precision 90.70% on only 86 flagged messages. The experiment retains the twelve source-weighted training configurations, original confidence weights and normalization, frozen features/provider/blend/tree, input groups and exclusions. It fits new candidates; no rejected model is recalibrated or rewritten.

Every existing point-estimate development gate remains. For the overall gold development population and separately email/SMS, the new filter additionally requires the two-sided 95% Wilson lower bounds for precision and recall, and upper bound for legitimate false positives, to meet the existing 90%/85%/5% targets. The fixed normal quantile is `1.959963984540054`. Zero denominators fail. Existing authored/weak-label subset gates remain unchanged. Threshold candidates and ranking stay unchanged; only development rows and scores enter the added filter. No internal, regression or blind labels choose the filter, fit, candidate or threshold.

Wilson bounds here are a stricter development heuristic. Related campaigns, source shifts and uncertain annotations limit binomial interpretations; they do not establish independent acceptance. The selected pipeline binds its development-bound evidence and policy/code hashes. Synthetic tests verify known bounds, rejection of tiny perfect populations and missing channels, preservation of original gates, exact cache reuse, failed-selection isolation, inference parity and loader checks. The protocol and implementation must be committed before fitting. If every candidate fails, preserve only its selection report. Power-zero controls do not advance to held-out scoring; any selected non-control needs a private freeze and committed original metadata before first internal scoring. All prior failures remain immutable and the reserved source stays unscored.

The 0.22.0 CPU experiment completed at the precommitted source `34a9f4fa5b5b3b8c9257d011b0a2a3db62e2fa3e` after all 260 local and cloud implementation checks passed. Ten of twelve candidates met the stricter development requirements. Development ranking selected the non-control source-balance power 1, linear C=4, no class balancing and the fixed 10% histogram contribution. The development-only threshold is `0.620304612594196`; pipeline SHA-256 is `84ebf8c386683003408790f19990335681b2dacafbe3214d01cd32b492973c58`. This is development selection, with internal and independent acceptance still pending.

The [original fit receipt](repair-0.22.0-checkpoint-fit.json), SHA-256 `3e8264d823ee9805c48a2c1821b24411489878b12373bebc8fe820ac1a5c1dee`, confirms private DVC snapshot `430d26cc86bfb3a73867d048dd64fe24.dir`, 453,936,991 bytes across thirteen files. Receipt and pointer were synchronized to both private mirrors in `eb58d1679dfe5d49db35548a5e92ca1d55ad3660` before original Content/Raw retrieval. The [unchanged fitting report](repair-0.22.0-fit-fitting.json) is 171,704 bytes, SHA-256 `4ef09502f2afb749467c97c26d12f55dbcb7a5fa8310c791497b697660f20bb3`; the separate [pretest manifest](repair-0.22.0-fit-manifest.json) is 10,093 bytes, SHA-256 `f60a38a11e900778df335973e5c82580dd1f5f3253ab7f6f45ebd3692c7d023a`. Original DVC file hashes, all twelve grid points, selection ranking, training-only weight normalization and Wilson arithmetic were verified from the originals. No internal, external or reserved-source inference preceded this freeze; fitting credentials were cleared. These originals must be synchronized before the first internal evaluation, and remain separate from its later evidence.

The [first 0.22.0 internal aggregate](repair-0.22.0-internal-first-report.json) and [full original metrics](repair-0.22.0-internal-metrics.json) pass the aggregate and both channel requirements at the unchanged threshold. The 2,943-message aggregate records precision 99.24%, recall 94.30% and legitimate false positives 0.78%, with confusion matrix `[[1407,11],[87,1438]]`. Email covers 939 messages: precision 93.94%, recall 97.89%, false positives 0.71%, matrix `[[838,6],[2,93]]`. SMS covers 2,004 messages: precision 99.63%, recall 94.06%, false positives 0.87%, matrix `[[569,5],[85,1345]]`. These are internal checks; external regression and independent acceptance remain pending, and the reserved 175-message source remains unscored.

The synchronous output hook saved the exact first aggregate and completed its private checkpoint before latency testing began. The actual 500-call CPU benchmark records median 229.90 ms and p95 1,969.18 ms. All three original internal receipts and thin DVC pointers were synchronized to both private mirrors in `753c069f408fbfb64b6037bc39a109dfd73a1f60` before original Content/Raw retrieval. The unchanged first report is 348 bytes, SHA-256 `8bb52d99775e6fecddcbc9f220ffe069218360ad853c75b86c8c409acea39c2f`; metrics are 174,006 bytes, SHA-256 `3ecce357c94de0a5b08e76861b8b8c8533568584a046c6616eac26c3dd30b532`; the [updated manifest](repair-0.22.0-internal-manifest.json) is 10,125 bytes, SHA-256 `b5cb1a5b59d2883909ae5282f63907afe87dc333f6744c22ac56efce8b69e1b4`. Final model snapshot `ed9c0fd3ec7276e92901875b403761d9.dir` contains 453,955,647 bytes across fourteen files, with pipeline and threshold unchanged. Original pretest evidence remains separate. The single [model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/484126968bb24a21bfd3cad2b7d5900c) is FINISHED and pending external verification; independent acceptance is not evaluated.

The [same-run readback receipt](repair-0.22.0-mlflow-internal-record.json), SHA-256 `765046effe9f8310b69ee064979ec6005a50a2c529e27c3e4961071ca3e6e9b8`, verifies six unchanged original files and six internal/latency metrics. Its aggregate, email and SMS checks all pass. No additional model run, fitting or accuracy inference was performed for publication. Fresh empty-cache model/OCR recovery and selected-model membership preservation must precede the first frozen regression suite; none of these stages establish independent human or genuine-device acceptance.

The first 0.22.0 recovery attempt was interrupted by loss of the Colab runtime during publication. Its saved output records 260 passing implementation checks, successful model/OCR retrieval and DVC add messages for the verification and selected-model reservation directories, but no final proof or completion marker. At the 2026-11-10 08:05 UTC check, Colab required reconnection. A separate read-only audit of the replacement runtime found Python 3.13.18 and none of the prior model roots or isolated environment. The existing model run had no recovery artifact. This attempt therefore does not establish completed recovery. Original fitting, first internal results, model artifacts and prior rejected evidence remain privately backed up; fitting and internal scoring must not be repeated. Restoration on the replacement CPU runtime uses the committed Python 3.11.14 environment and dependency lock, retrieves the original model and protected data, and leaves partial private publication objects intact for inspection before membership repair. Regression and reserved-source scoring remain unstarted.

The [original replacement-runtime restoration proof](repair-0.22.0-runtime-restoration.json), 1,173 bytes, SHA-256 `65baf98c840c8092ec038c148f07e80936b7789a25d47e88253d0039c3e04b57`, confirms restoration of fourteen model files, seven OCR files and all thirty protected references from an empty cache at source `ae9d7f1a57419f3762484a7df19f29163bbdde8a`. Python 3.11.14 and the committed semantic dependency lock were restored; all 260 implementation checks passed. The model, threshold, first internal metrics and manifest hashes match their originals. The unchanged proof was uploaded and read back at `recovery/runtime-restoration-message-0.22.0.json` in the same existing model run. No fitting, accuracy inference or reserved-source scoring was repeated. Selected-model reservation publication is a separate pending repair; this restoration proof alone does not unlock regressions or the reserved source.

The [final fresh-recovery proof](repair-0.22.0-recovery.json), 3,214 bytes, SHA-256 `592d8577ac7470c6b2f2bbff6fffbe2ae5dd72e685efef45ef14984256fb4693`, completes the publication repair. The expected content-addressed 0.22.0 binding manifest object was absent. The repair retrieved the preserved 0.20.0 membership manifest, verified unchanged preparation/preprocessing/quarantine code and all protected references, copied the original 175 message, lineage and publisher-source files byte-for-byte, and replaced only the frozen-model/preparation-source metadata. It did not repeat filtering, quarantine, fitting or accuracy inference, and left partial remote objects intact. The new binding manifest SHA-256 is `1f5a4f3c43319580465447518434a74d64cea67fd2f4d5d5f142f1d893a6b537`; membership messages remain `7605c8e3bd107632ec5f5974ec081f40f792fbc70ae290fcf7601202a2fcbdec` and unscored. Private reservation snapshot `eb36ab0d99225c338247dcd1a2b41325.dir` contains 8,427,344 bytes across four files. Verification data snapshot `3f24f3ba6e0e67f7bb0b350b816c5cee.dir` retains the original 140-file, 71,595,658-byte data snapshot. Both proofs were read back unchanged from the same existing model run. This checkpoint enables the frozen first regression suite after its thin pointers are committed and synchronized; it does not approve release or reserved-source scoring.

The [recovered-artifact 0.22.0 internal report](repair-0.22.0-current_internal.json) exactly reproduces the original 2,943-message aggregate and both email/SMS channels from the recovered pipeline at verification source `ae9d7f1a57419f3762484a7df19f29163bbdde8a`. Its [first stage checkpoint](repair-0.22.0-checkpoint-base-current_internal.json), SHA-256 `0d85eb5b604823942ff7e084f32ab946e8fd201bd59688a06342d51d80547d9b`, preserves the report and private predictions before the financial cohort. Receipt and pointers were synchronized to both mirrors in `945e83933213e5182cdda9506686a4574c3d866d` before original Content/Raw retrieval. The original aggregate is 1,645 bytes, SHA-256 `8a079e39793a1bce54db4fe2bacc7da6dfd97f2adef19c36189669374747845b`; report snapshot is `211fa53f5cc07bb5fdef07349d983f06.dir`, and verification-data snapshot is `26f217fc6b8745b35c8c7a47a994643e.dir`. No accuracy computation was repeated for publication. Fitted source, model and threshold remain unchanged, the frozen suite continues, and the reserved source stays unscored. This reproduction does not establish independent acceptance.

The first [0.22.0 financial report](repair-0.22.0-financial.json) records 100% precision and recall with no false positives for 431 texts and 120 controlled screenshots. The [Roman Urdu internal report](repair-0.22.0-roman_internal.json), 92 messages, and [notification internal report](repair-0.22.0-notification_internal.json), 80 messages, also record 100% precision and recall with no false positives. Original nested OCR diagnostics and limitations remain unchanged. Each report and its predictions were privately checkpointed in the same model run before the next stage. These controlled/internal checks do not establish independent acceptance.

All three new original receipts and pointers were synchronized to both mirrors in `fe6a5188ced72df6864725ffa5315a2d2365636d` before Content/Raw retrieval. The original financial aggregate is 5,654 bytes, SHA-256 `bb2d0b277d39bd525f528260b8360611a6a9e4e2cd68e81a547d166446584abe`; Roman internal is 609 bytes, `22667a5e37d2cb42782629344089845470ee612fb3d9abf53c7edca72320a341`; notification internal is 609 bytes, `7320806f6e553091ae39cc0fdb916ab27e96068f0fdc79b00fc815adddfb3bbe`. Their cumulative report snapshot is `eaf514ec678c3da1097a62b09a3f9f81.dir`, 8,517 bytes across four reports; verification data is `dd700d7035715e00654ee24752f5258d.dir`, 72,217,420 bytes across 147 files. Original hashes, cohort membership/counts, model and threshold were verified without repeating accuracy for publication. Remaining frozen stages continue, and the reserved 175-message source remains unscored.
