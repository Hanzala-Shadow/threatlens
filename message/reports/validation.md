# Message baseline validation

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

The historical split passes the owner's provisional numerical targets of precision >=0.90, recall >=0.85, and false-positive rate <=0.05. Independent reviewed message and screenshot evaluation remains pending. The historical archives have source-label confounding, approximate campaign grouping, and limited multilingual coverage. Controlled OCR/QR proof does not establish screenshot accuracy across real devices, rotations, or layouts. Keep the pull request in draft and complete that independent evaluation before team integration or deployment.
