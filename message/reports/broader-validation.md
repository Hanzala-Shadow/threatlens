# Broader message and image validation

`message-0.6.0` completed training and verification in Google Colab on 8 November 2026. It meets the provisional numerical targets on the earlier source-reviewed regional text and controlled OCR cohorts. A subsequent, previously unseen Roman Urdu/English source exposes a severe generalization failure: text precision 10.33%, recall 11.60%, and false-positive rate 68.57%. See [the additional external test](external-validation.md). Historical SMS recall also remains below target. Integration and deployment remain pending model improvement, fresh external validation, source/rights review, human handoff review, and genuine device screenshot validation.

## Frozen model and selection

The selected pipeline combines word unigrams/bigrams and character 3–5-grams with Logistic Regression, C=4.0, balanced classes, and a frozen threshold of `0.5948973281925909`. URL, telephone, and email destinations share contact features. The preprocessor is identical during fitting and inference and its file checksum is verified before loading the artifact. Scores are uncalibrated signals.

Twenty development comparisons cover word, word/character, and shared-contact variants, with explicit-only and weak-negative training phases. Explicit email, SMS, and reviewed regional SMS development populations must pass separately. Weak conversation diagnostics cannot dilute an explicit-source failure. Candidate and threshold selection finish before either test is scored.

The selected fit used 63,051 messages. 29,305 NUS conversations have assumed-benign labels and weight 0.5; they never enter the gold test. Other labels come from the pinned corpus sources described in [the dataset documentation](../../data/README.md). Actual source/class counts, all candidate results, split hashes, and exclusions are in [the broader metrics](broader-metrics.json) and [split manifest](broader-data-manifest.json).

The regional source's remaining groups supply training/development data, while a separate group holdout is frozen first. Its source paper reports two independent annotators and adjudication; no new ThreatLens human reannotation is claimed. The holdout excludes groups touching prior observations and contains 470 Normal and 215 Fraud messages. A separate 238-message Promotional challenge retains its own category. See [cohort provenance](reviewed-pool-manifest.json) and [evaluation sampling](reviewed-evaluation-manifest.json).

## Measured results

Targets: precision >=90%, recall >=85%, legitimate-message false-positive rate <=5%. Matrix rows are true legitimate/phishing; columns are predicted legitimate/phishing.

| Cohort | Observations | Precision | Recall | False-positive rate | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Reviewed regional text | 685 | 100.00% | 96.74% | 0.00% | `[[470, 0], [7, 208]]` |
| Controlled OCR images | 120 | 100.00% | 93.33% | 0.00% | `[[60, 0], [4, 56]]` |
| Preserved email regression | 2,050 | 98.96% | 100.00% | 0.11% | `[[1858, 2], [0, 190]]` |
| Historical SMS regression | 5,349 | 91.60% | 84.66% | 0.83% | `[[4794, 40], [79, 436]]` |

Regional text counts are precision 208/208, recall 208/215, and false positives 0/470. OCR counts are precision 56/56, recall 56/60, and false positives 0/60 renderings. The 120 images are paired light/dark renderings of 60 distinct messages, 30 per class. Pairs are not independent messages and are not real phone captures. All images yielded scores. Normalized OCR error was 13 edits / 13,308 characters = 0.10%, ignoring case and whitespace.

The historical Mendeley result is precision 436/476, recall 436/515 = 84.66%, and false positives 40/4,834. Its recall fails the 85% target. Technical inspection found some source-smishing examples describing property advertisements or explicitly priced subscription services without sufficient text evidence to establish fraud. This does not establish that all misses are mislabelled. Original labels, failed results, and predictions remain unchanged for adjudication. These observed messages are regression evidence, not a fresh blind acceptance set. Ten of 238 regional promotional messages were flagged; no phishing precision/recall is assigned to that challenge.

Classifier latency over 500 single-message observations was median 1.425 ms and p95 5.276 ms. OCR plus classification was median 1788.1 ms and p95 2713.5 ms. Hardware: AMD EPYC 7B12, 2 logical CPUs, two OpenBLAS threads, Python 3.11.14. Classifier timing excludes OCR, HTTP, initialization, and network time. Logistic Regression used Colab CPU; no GPU training is claimed.

## Service and private storage proof

All 60 tests passed in Colab and GitHub CI. The actual standalone service passed health, text, HTML email, screenshot plus QR, QR-only partial-result, blank-image error, and missing-artifact error checks. Each scored response identifies `message-0.6.0`. Exact sanitized responses are in [the service proof](broader-service-proof.json). Paddle's termination message in the temporary server log occurs during the proof's intentional server shutdown after its assertions.

Training run: [75707a10bb664df790926657dbf95630](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/75707a10bb664df790926657dbf95630), `message-broader-training`, FINISHED. Evaluation run: [ea7eecf866a54a309b3e77c2ac1ca411](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/1/runs/ea7eecf866a54a309b3e77c2ac1ca411), `message-validation`, FINISHED. The latter records dataset ID `pakistan_reviewed_sms_v1` and the new group-holdout role, separately from older benchmark runs.

Private DVC publication uploaded 154 objects and verified synchronization. An empty temporary DVC cache downloaded the model, checked its checksum, and ran inference successfully. Runtime credential configuration was removed. Data, images, private predictions, and weights stayed in Colab/private DagsHub; the laptop received only aggregate JSON and pointer files. See [publication evidence](broader-publication.json), [the model manifest](broader-model-manifest.json), and [preserved development history](development-history.json).

The artifact source is `9a427a534f8f8a90479831d958335149958ed0fd`. Model SHA-256: `8af84be84cfd1b9d9fd7e9eface95c226481d5e82c8a058ea91b9da5d6be3ab1`. Exact environment versions, dependency-lock hash, preprocessing hash, data hashes, and signature are preserved alongside the reports. Use the recorded source when reproducing a historical artifact; preprocessing changes intentionally reject incompatible artifacts.

## Remaining handoff conditions

The source authors' annotation/consent claims have not received a new independent audit. Regional collection dates and redistribution rights remain unresolved; NUS is research input without explicit redistribution clearance. Historical source-label ambiguity, approximate campaign matching, real device captures, rotation, poor-quality images, and non-Latin OCR require further review. No model score establishes safety. The pull request remains a draft for that handoff.
