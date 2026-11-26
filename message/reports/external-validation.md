# Additional external validation

The frozen `message-0.6.0` fails a previously unseen Roman Urdu/English SMS source. The strong internal and earlier regional scores do not establish generalization. This test exposes a distribution/coverage failure; it does not identify overfitting as the sole cause. The model is not ready for integration or deployment.

## Source and protocol

The source is Ghufran Siddiq's [Roman Urdu Phishing SMS Dataset](https://zenodo.org/records/21810885), published 5 August 2026. Zenodo API metadata declares CC BY 4.0. Its workbook has 1,000 publisher-labelled messages: 595 legitimate and 405 phishing. Collection dates, authenticity, and independent annotation are unestablished. The advertised Template_ID field is absent. All messages and original labels were retained; no failure-driven exclusions or relabelling occurred.

The model was fitted before this source was acquired or scored. Model SHA-256 remains `8af84be84cfd1b9d9fd7e9eface95c226481d5e82c8a058ea91b9da5d6be3ab1`; threshold remains `0.5948973281925909`. No features, coefficients, class weights, or thresholds were fitted or selected using this source. Only raw message content enters inference. Publisher normalization, IDs, labels, and source categories are excluded from inputs.

The full fitted pool, preceding broader pool, original email corpus, historical SMS/spam benchmark, and earlier regional fitting/holdout data supply 185,977 reference rows, including repeated rows across pools. Combined supplied groups, shared-contact canonical templates, and confirmed MinHash candidates found no overlap or contradictory candidate groups. This audit is recomputed before inference. Approximate grouping can miss related campaigns. The manifest was frozen before scoring with SHA-256 `6d7b7acdc77a26c99817b7530258e3402bbdf6e1860ee51f0d58c4ffd2d074be`.

The cohort has 469 approximate groups: 178 legitimate and 291 phishing. A second summary selects the first content hash per group before scoring. Controlled OCR sampling selects 30 eligible groups per class, each rendered in light PNG and dark JPEG. The 120 images represent 60 messages and are paired observations, not genuine phone captures.

## Results

Targets remain precision >=90%, recall >=85%, and legitimate-message false-positive rate <=5%. Matrix rows are true legitimate/phishing; columns are predicted legitimate/phishing.

| Cohort | Observations | Precision | Recall | False-positive rate | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Additional source, all text | 1,000 | 10.33% | 11.60% | 68.57% | `[[187, 408], [358, 47]]` |
| One fixed representative per group | 469 | 23.28% | 9.28% | 50.00% | `[[89, 89], [264, 27]]` |
| Controlled OCR renderings | 120 | 16.00% | 13.33% | 70.00% | `[[18, 42], [52, 8]]` |

Text counts are precision 47/455, recall 47/405, and false positives 408/595. Group-representative counts are precision 27/116, recall 27/291, and false positives 89/178. Repeated messages alone do not explain the failure. The existing internal test had precision 99.35%, recall 97.16%, and false-positive rate 0.97%; the earlier regional holdout had precision 100%, recall 96.74%, and false-positive rate 0%. Those results remain preserved and are not pooled with this source.

OCR counts are precision 8/50, recall 8/60, and false positives 42/60 renderings. All images yielded scores. OCR error was 15 edits / 13,168 reference characters = 0.11%, ignoring case and whitespace. Median OCR plus classification time was 1560.3 ms and p95 2414.2 ms in the Colab CPU runtime. The failures therefore persist with near-correct extraction; poor OCR alone does not explain the classification failure. The paired images are not 120 independent messages.

Category diagnostics show all publisher-labelled bank OTP messages (143), wallet transfer confirmations (143), salary credit notices (60), and deposit notifications (56) were flagged. The model missed 108/120 account-block threats, 110/118 reward/lottery scams, and all 11 wrong-number refund scams. These are source-category observations, not independently adjudicated claims about authenticity or a proven causal diagnosis. Single-class category precision can be misleading; use negative-category false-positive rates and positive-category recall in the aggregate JSON.

## Interpretation and preservation

This is evidence against claiming robust generalization or absence of overfitting. Language, notification coverage, source construction, label quality, and distribution shift need review. No failed examples were used to modify the evaluated model. This now-observed dataset must be treated as regression evidence during future development; final acceptance requires another untouched, reviewed cohort and genuine device screenshots.

Code and aggregate evidence are on the message feature branch. Source messages, images, category mapping, and predictions remain private in Colab/DVC. The separate MLflow evaluation links to the original fitted model run. The clean Colab notebook documents reproduction without saved outputs or credentials. The evaluation and overlap safeguards pass all 63 tests; source/preprocessing checksums remain unchanged.

Exact aggregate results and category counts are in [the evaluation JSON](external-validation.json), input hashes and grouping evidence in [the frozen manifest](external-evaluation-manifest.json), and storage/run verification in [the publication evidence](external-publication.json).

The [additional evaluation run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/1/runs/e764268d12b14f2ca6a8ca9c6460d1c9) is FINISHED with status `failed_numerical_targets`, dataset ID `roman_urdu_external_v1`, and the unchanged model hash and threshold, verified through the MLflow API. The existing fitted model run links back to it. DVC uploaded 135 objects for the new cohort and preceding overlap-reference pool and verified cloud synchronization. Runtime credential configuration was removed and the actual model file checksum remained unchanged. Only 21,136 bytes of sanitized JSON and pointers were exported to the laptop. Existing model/data pointers and failed historical reports remain unchanged.
