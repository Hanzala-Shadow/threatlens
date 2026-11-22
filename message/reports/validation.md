# Message baseline validation

Current broader candidate and retained regression results: [message-0.6.0 validation](broader-validation.md). This page preserves the original baseline evidence.

`message-0.1.0` was trained and tested in Google Colab on 8 November 2026. The fitted model uses word TF-IDF unigrams and bigrams and Logistic Regression with C=1.0, max_iter=1000, and balanced class weights. Validation F1 selected the threshold 0.48449803848468975, with precision and then the higher threshold breaking ties. No test-set tuning was performed.

| Split | Legitimate | Phishing | Groups |
| --- | ---: | ---: | ---: |
| Train | 11,392 | 1,150 | 11,177 |
| Validation | 2,222 | 210 | 2,230 |
| Test | 1,860 | 190 | 1,969 |

The split seed is 42. Exact duplicates were removed and template/near-duplicate groups were separated before fitting. Group overlap is zero under the recorded approximation. The actual ratio is approximately 74/14/12 by rows because group sizes differ; the five/one/one assignment of seven group-disjoint folds targets approximately 71/14/14. The counts above are authoritative. Source and grouping details, hashes, and class counts are in `metrics.json` and private DVC split storage.

The frozen historical test result is precision 0.97927 (189/193), recall 0.99474 (189/190), F1 0.98695, and false-positive rate 0.00215 (4/1,860). The confusion matrix is `[[1856, 4], [1, 189]]`, with rows true legitimate/phishing and columns predicted legitimate/phishing. The majority baseline has phishing F1=0. Model scores are uncalibrated signals.

Inference latency over 500 single-message predictions was median 0.615 ms and p95 1.258 ms. The same Colab runtime used an AMD EPYC 7B12 with two logical CPUs and two OpenBLAS threads, Python 3.11.14, and scikit-learn 1.7.2. This measures classifier inference, excluding OCR, HTTP, model loading, and network time.

## Standalone service proof

The real service was started on 127.0.0.1:8011 with the trained artifact, PaddleOCR 3.3.2, the named mobile detection and English recognition checkpoints, and OpenCV 4.10.0. Its health check returned 200. Text and HTML email returned valid assessments. A screenshot returned both OCR regions in original pixels, a suspicious message score of 0.99566, and the QR destination with a box. QR-only input returned a partial result with no message score. Blank images and missing artifacts returned explicit errors. Exact responses are in `service-proof.json`.

The model checksum is recorded in `model-manifest.json`; OCR checkpoint hashes are in `ocr-checkpoints.json`. The training source is commit `b114ab81aa8fb73787fc14992e1a7ae3aeb5776e`. The recorded service proof source is `22e361152ce874545b88ae8257815d05be2befc1`. Subsequent storage and ignore-rule fixes do not change the fitted model. The original training environment is preserved in `training-environment.json`; the DVC pathspec compatibility pin was applied after training.

## Storage verification

MLflow run: [315e8b2730384968874d7c14ba1880f1](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/0/runs/315e8b2730384968874d7c14ba1880f1), experiment `message-baseline`, status FINISHED.

The five DVC pointers cover raw data, processed data, splits, the model artifact, and OCR checkpoints. Their bytes were pushed directly from Colab to the private DagsHub S3 endpoint. A separate empty DVC repository retrieved the model into a fresh cache, verified its checksum, and ran inference successfully. `publication.json` records the result. Temporary credential configuration was removed. The laptop received only small metadata reports and pointers.

## Failure review and remaining validation

`failure-review.json` records two examined mistakes without raw message bodies: a legitimate access-request notification flagged as suspicious and a predominantly Chinese phishing message missed by the model. Corpus labels were retained; this is a technical review of sanitized excerpts, not independent label verification.

The historical split passes the owner's provisional numerical targets of precision >=0.90, recall >=0.85, and false-positive rate <=0.05. The separate SMS evaluation below fails them. The historical archives have source-label confounding, approximate campaign grouping, and limited multilingual coverage. Keep the pull request in draft; this model is not accepted for integration or deployment.

## Separate SMS and screenshot evaluation

The frozen model and threshold were evaluated on a separate source: Mishra and Soni's [SMS phishing dataset, version 1](https://data.mendeley.com/datasets/f45bkkt8pr/1), CC BY 4.0. Its original CSV checksum is verified. After deduplication and conflicting-label exclusions, the binary set has 4,834 legitimate and 515 explicitly smishing-labelled messages across 5,193 approximate groups. Ordinary spam is a separate 423-message challenge. Combined grouping against all 17,024 original corpus messages found zero shared groups under the recorded approximation. The source contains 34 conflicting exact-message IDs and another 11 contradictory template groups (25 rows); these were excluded rather than relabelled. See `independent-manifest.json` for the complete accounting.

Screenshot selection was frozen before scoring: 30 messages per class, one per approximate group, selected by content hash from 40–500-character, predominantly ASCII messages. Two renderings per message produce 120 images: light PNG and dark JPEG at quality 80, using DejaVu Sans 24px. They are controlled renderings of source messages, not real phone captures. The 60 unique messages are the independent sampling units; paired renderings do not double the number of independent messages.

| Evaluation | Precision | Recall | False-positive rate | Confusion matrix |
| --- | ---: | ---: | ---: | --- |
| Separate SMS text, 5,349 messages | 71.76% (94/131) | 18.25% (94/515) | 0.765% (37/4,834) | `[[4797,37],[421,94]]` |
| OCR output, 120 images / 60 messages | 100% (4/4) | 6.67% (4/60 renderings) | 0% (0/60 renderings) | `[[60,0],[56,4]]` |

The text and screenshot metrics cover different populations and must not be used as a direct before/after OCR comparison. The screenshot sample is balanced, so its precision also reflects a different class prevalence. OCR returned usable text for all 120 images; normalized character error was 24 edits / 14,816 reference characters = 0.162%, ignoring case and whitespace. OCR plus classifier latency was median 1,897.8 ms and p95 2,796.2 ms on the same two-vCPU Colab runtime, excluding model initialization and HTTP. Four of 423 ordinary spam messages were flagged; no phishing precision or recall is assigned to that challenge.

Both evaluation channels fail the provisional acceptance targets. The strong historical email score does not generalize to this SMS source. These results are preserved without changing the threshold or training on the external set. The source-author labels have not received new independent human adjudication, and controlled renderings do not establish real-device screenshot performance.

The validation report is `independent-validation.json`. MLflow experiment `message-validation` contains [run aab997673978422c942382ebab1de1d6](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/1/runs/aab997673978422c942382ebab1de1d6), linked to the original training run by its ID and model checksum. Preparation and evaluation source: `f55500a113b4b18480f31e04f9f7ba19b0a2c985`. The independent DVC directory contains 127 files totalling 4,781,033 bytes, including the verified CSV, frozen selection, images, manifest, and private predictions. Publication synchronized all six DVC targets and repeated fresh model retrieval successfully. Temporary credential configuration was removed. No datasets, screenshots, or weights were copied to the laptop.

Before another acceptance attempt, obtain additional explicitly labelled, source-independent training messages covering SMS and contemporary email, inspect source quality and leakage, and select the next model using development data only. Retain this external set as a frozen regression benchmark. A newly collected, independently adjudicated message and real-screenshot set is required for final acceptance; repeatedly fitting to these observed test results cannot establish readiness. Team integration and deployment remain gated.
