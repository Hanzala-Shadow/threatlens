# ThreatLens URL detection results

**Selected research baseline:** supplemented logistic regression (`url-rebuild-dev-2`). Deployment approval remains pending. This report combines the saved evaluations and the calibration diagnostic discussed in chat.

**Selection target:** at most 1% false warnings on each relevant benign cohort, then highest phishing recall on the same comparison set.

Counts are events divided by available examples. A dash means that metric was unavailable for the cohort. Repeated benchmarks share examples. Precision and F1 depend on the class mix.

## Model decision and validation protocol

ThreatLens currently scores a normalized HTTP(S) URL string. The classifier receives the host, path, and query. It has no page, sender, or reputation evidence. Its output should be evaluated as a URL-based risk score.

The supplemented logistic model is the baseline for the next experiment. On the earlier comparison, it caught 21,861 of 60,301 LegitPhish phishing URLs and raised 270 false warnings on 8,167 Akamai benign deep links. The original boosted model caught more LegitPhish phishing URLs and raised 1,535 false warnings on the same Akamai links. Under the stricter shared validation protocol, the boosted refit caught only 162 of 60,300 phishing URLs. The tested configurations leave a substantial gap between phishing recall and the false-warning budget.

LegitPhish has a label-associated URL-shape imbalance in our filtered cohort. A rule that marks every non-root path as phishing scores 99.77% accuracy from the observed path counts alone. Use that rule as a diagnostic for dataset bias. Keep the larger Akamai result visible and use a separate source for a future final test because parts of Akamai have already been used for model development.

For the next benchmark, reserve later-collected phishing and benign URLs, group by domain and campaign or near-duplicate clusters, and include benign homepages and deep links from several sources. Report recall at the fixed warning budget, false warnings by source and path type, and domain-clustered uncertainty. PhreshPhish provides a candidate benchmark design with temporal partitioning, similarity filtering, and several phishing base rates. Its coverage of ThreatLens’s expected traffic still needs verification. [PhreshPhish](https://arxiv.org/abs/2507.10854)

Keep the sparse character n-gram logistic baseline for the URL-only comparison. URLNet provides a richer lexical comparator once the benchmark is fixed. If the product later supplies webpage evidence, evaluate that separately. PhishIntention illustrates how brand and credential-taking evidence can support a different kind of decision. [URLNet](https://arxiv.org/abs/1802.03162) · [PhishIntention](https://www.usenix.org/conference/usenixsecurity22/presentation/liu-ruofan)

## Decision snapshot

The six operating points below use the same comparison populations. Akamai here is the 1,641-link development test. Section 5 preserves the separate 8,167-link benchmark.

| Model | Operating point | LegitPhish recall | Akamai false warnings | Self-Hosted false warnings | DMOZ false warnings |
| --- | --- | --- | --- | --- | --- |
| Boosted deep-link refit | Refit + calibration | 0.27% | 0.79% | 0.00% | 0.00% |
| Original gradient boosting | Original threshold | 71.45% | 19.50% | 1.76% | 0.79% |
| Original gradient boosting | Threshold change only | 0.14% | 0.73% | 0.00% | 0.00% |
| Logistic deep-link refit | Refit + calibration | 0.14% | 0.43% | 0.44% | 0.00% |
| Supplemented logistic | Original threshold | 36.25% | 2.62% | 3.08% | 1.05% |
| Supplemented logistic | Threshold change only | 0.11% | 0.37% | 0.00% | 0.00% |

LegitPhish included only 65 eligible benign deep links. The larger Akamai benchmark and the two smaller benign catalogs measure false warnings on deep links. No tested configuration demonstrated both adequate recall and reliable adherence to the false-warning target.

## 1. Published baseline and first external test

The three PhishDetecting cohorts overlap. Use domain-disjoint as the strict external comparison. The external runtime exactly reproduced the published internal confusion matrix.

| Cohort | URLs | Domains | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhiUSIIL internal holdout | 34,434 | 28,244 | 15,024/15,132 | 99.29% | 11/19,302 | 0.06% | 99.93% | 99.61% |
| PhishDetecting all valid unique | 93,657 | 31,259 | 41,904/42,206 | 99.28% | 47,164/51,451 | 91.67% | 47.05% | 63.84% |
| PhishDetecting domain disjoint | 57,753 | 24,443 | 17,187/17,465 | 98.41% | 38,444/40,288 | 95.42% | 30.89% | 47.03% |
| PhishDetecting url disjoint | 89,836 | 27,908 | 39,853/40,147 | 99.27% | 47,164/49,689 | 94.92% | 45.80% | 62.68% |

| Benign cohort | URL paths | False warnings | False-warning rate |
| --- | --- | --- | --- |
| external domain disjoint | non root path | 37,945/39,278 | 96.61% |
| external domain disjoint | root or empty path | 499/1,010 | 49.41% |
| phiusiil test | root or empty path | 11/19,302 | 0.06% |

## 2. Warn-only experiment

The two training mixes were tested at validation-selected cutoffs and at the published cutoff. PhishStorm used an assumed HTTPS scheme and is a stress test.

| Training mix | Operating point | Threshold | Test cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhiUSIIL only | Calibrated | 0.999951262 | PhishStorm | 0/40,791 | 0.00% | 0/27,144 | 0.00% | — | 0.00% |
| PhiUSIIL only | Calibrated | 0.999951262 | PhishTank/Common Crawl | 61/17,465 | 0.35% | 69/40,288 | 0.17% | 46.92% | 0.69% |
| PhiUSIIL only | Published | 0.216759791 | PhishStorm | 39,554/40,791 | 96.97% | 20,074/27,144 | 73.95% | 66.33% | 78.78% |
| PhiUSIIL only | Published | 0.216759791 | PhishTank/Common Crawl | 17,187/17,465 | 98.41% | 38,444/40,288 | 95.42% | 30.89% | 47.03% |
| PhiUSIIL + benign deep links | Calibrated | 0.983006739 | PhishStorm | 2,337/40,791 | 5.73% | 8/27,144 | 0.03% | 99.66% | 10.84% |
| PhiUSIIL + benign deep links | Calibrated | 0.983006739 | PhishTank/Common Crawl | 5,375/17,465 | 30.78% | 226/40,288 | 0.56% | 95.97% | 46.61% |
| PhiUSIIL + benign deep links | Published | 0.216759791 | PhishStorm | 35,553/40,791 | 87.16% | 5,288/27,144 | 19.48% | 87.05% | 87.11% |
| PhiUSIIL + benign deep links | Published | 0.216759791 | PhishTank/Common Crawl | 16,960/17,465 | 97.11% | 18,998/40,288 | 47.16% | 47.17% | 63.49% |

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhiUSIIL only | Validation | Ebbu2017 | 281/5,884 | 4.78% | 38/3,841 | 0.99% | 88.09% | 9.06% |
| PhiUSIIL only | Validation | PhiUSIIL | 202/13,218 | 1.53% | 0/19,221 | 0.00% | 100.00% | 3.01% |
| PhiUSIIL + benign deep links | Validation | Ebbu2017 | 2,097/5,884 | 35.64% | 38/3,841 | 0.99% | 98.22% | 52.30% |
| PhiUSIIL + benign deep links | Validation | PhiUSIIL | 4,759/13,218 | 36.00% | 0/19,221 | 0.00% | 100.00% | 52.95% |

## 3. Scratch logistic rebuild

The model trained on 88,935 URLs. The external check uses dated PhishTank positives and a curated public API benign cohort.

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch logistic rebuild | Validation | Ebbu2017 | 4,046/4,946 | 81.80% | 59/5,972 | 0.99% | 98.56% | 89.40% |
| Scratch logistic rebuild | Validation | PhishTank/Common Crawl | 4,751/8,441 | 56.28% | 84/10,286 | 0.82% | 98.26% | 71.57% |
| Scratch logistic rebuild | Development test | Ebbu2017 | 4,059/4,945 | 82.08% | 102/5,972 | 1.71% | 97.55% | 89.15% |
| Scratch logistic rebuild | Development test | PhishTank/Common Crawl | 3,932/8,442 | 46.58% | 58/10,286 | 0.56% | 98.55% | 63.26% |

| External cohort | URL paths | Domains | Warnings / URLs | Reported metric | Rate |
| --- | --- | --- | --- | --- | --- |
| Dated PhishTank | all | 5,533 | 4,610/6,878 | Recall | 67.03% |
| Dated PhishTank | deep paths | 2,792 | 2,126/3,468 | Recall | 61.30% |
| Dated PhishTank | root or empty paths | 2,970 | 2,484/3,410 | Recall | 72.84% |
| Public API links | all | 1,782 | 184/1,875 | False-warning rate | 9.81% |
| Public API links | deep paths | 1,100 | 76/1,152 | False-warning rate | 6.60% |
| Public API links | root or empty paths | 691 | 108/723 | False-warning rate | 14.94% |

## 4. Supplemented logistic training

| Training mix | Training URLs | Solver iterations | Threshold | Mean validation recall |
| --- | --- | --- | --- | --- |
| Supplemented logistic | 94,187 | 17 | 0.859222334 | 57.39% |
| Two-source logistic control | 88,935 | 31 | 0.944296536 | 33.50% |

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supplemented logistic | Validation | Dated PhishTank | 950/1,375 | 69.09% | — | — | — | — |
| Supplemented logistic | Validation | Ebbu2017 | 3,465/4,945 | 70.07% | 17/5,973 | 0.28% | 99.51% | 82.24% |
| Supplemented logistic | Validation | PhishTank/Common Crawl | 2,786/8,441 | 33.01% | 18/10,286 | 0.17% | 99.36% | 49.55% |
| Supplemented logistic | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Supplemented logistic | Development test | Dated PhishTank | 955/1,376 | 69.40% | — | — | — | — |
| Supplemented logistic | Development test | Ebbu2017 | 3,411/4,945 | 68.98% | 16/5,972 | 0.27% | 99.53% | 81.49% |
| Supplemented logistic | Development test | PhishTank/Common Crawl | 2,369/8,442 | 28.06% | 24/10,286 | 0.23% | 99.00% | 43.73% |
| Supplemented logistic | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Two-source logistic control | Validation | Dated PhishTank | 396/1,375 | 28.80% | — | — | — | — |
| Two-source logistic control | Validation | Ebbu2017 | 2,503/4,945 | 50.62% | 1/5,973 | 0.02% | 99.96% | 67.20% |
| Two-source logistic control | Validation | PhishTank/Common Crawl | 1,780/8,441 | 21.09% | 3/10,286 | 0.03% | 99.83% | 34.82% |
| Two-source logistic control | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Two-source logistic control | Development test | Dated PhishTank | 414/1,376 | 30.09% | — | — | — | — |
| Two-source logistic control | Development test | Ebbu2017 | 2,425/4,945 | 49.04% | 2/5,972 | 0.03% | 99.92% | 65.79% |
| Two-source logistic control | Development test | PhishTank/Common Crawl | 1,677/8,442 | 19.86% | 5/10,286 | 0.05% | 99.70% | 33.13% |
| Two-source logistic control | Development test | Public APIs | — | — | 6/375 | 1.60% | — | — |

| Model | Test | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Supplemented logistic | LegitPhish | 21,861/60,301 | 36.25% | 1/34,734 | 0.00% | 100.00% | 53.21% |

| Benign paths on LegitPhish | False warnings | False-warning rate |
| --- | --- | --- |
| deep | 1/65 | 1.54% |
| root or empty | 0/34,669 | 0.00% |

## 5. Full Akamai benign deep-link benchmark

8,167 labeled benign deep links across 7,858 unseen domains. This cohort measures false warnings.

| Model | Threshold | False warnings | False-warning rate | Domain-averaged rate |
| --- | --- | --- | --- | --- |
| Scratch logistic rebuild | 0.744731500 | 870/8,167 | 10.65% | 10.65% |
| Supplemented logistic | 0.859222334 | 270/8,167 | 3.31% | 3.30% |

## 6. Original gradient boosting versus supplemented logistic

The models used identical development rows and weights. Both the classifiers and the feature representations differed.

| Model | Threshold | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 | Akamai false warnings | Akamai false-warning rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original gradient boosting | 0.939806901 | 43,082/60,301 | 71.44% | 1/34,734 | 0.00% | 100.00% | 83.34% | 1,535/8,167 | 18.80% |
| Supplemented logistic | 0.859222334 | 21,861/60,301 | 36.25% | 1/34,734 | 0.00% | 100.00% | 53.21% | 270/8,167 | 3.31% |

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original gradient boosting | Validation | Dated PhishTank | 772/1,375 | 56.15% | — | — | — | — |
| Original gradient boosting | Validation | Ebbu2017 | 2,838/4,945 | 57.39% | 30/5,973 | 0.50% | 98.95% | 72.65% |
| Original gradient boosting | Validation | PhishTank/Common Crawl | 3,536/8,441 | 41.89% | 32/10,286 | 0.31% | 99.10% | 58.89% |
| Original gradient boosting | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Supplemented logistic | Validation | Dated PhishTank | 950/1,375 | 69.09% | — | — | — | — |
| Supplemented logistic | Validation | Ebbu2017 | 3,465/4,945 | 70.07% | 17/5,973 | 0.28% | 99.51% | 82.24% |
| Supplemented logistic | Validation | PhishTank/Common Crawl | 2,786/8,441 | 33.01% | 18/10,286 | 0.17% | 99.36% | 49.55% |
| Supplemented logistic | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |

## 7. Akamai threshold sensitivity

This retrospective diagnostic was reported in chat. The calibration and check populations were disjoint by domain.

| Model | Calibration false warnings | Check false warnings | Check false-warning rate | LegitPhish recall |
| --- | --- | --- | --- | --- |
| Supplemented logistic | 40/4,028 | 40/4,139 | 0.97% | 0.169% |
| Original gradient boosting | 30/4,028 | 31/4,139 | 0.75% | 0.139% |

## 8. Fresh models with matched features

Both fresh models used the same 99,086 training URLs, features, and sample weights. Akamai contributed development data. Self-Hosted and DMOZ were held out. LegitPhish was a repeated benchmark.

| Model | Threshold | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fresh gradient boosting | 0.976525529 | 158/60,300 | 0.26% | 0/34,713 | 0.00% | 100.00% | 0.52% |
| Fresh logistic | 0.958068430 | 543/60,300 | 0.90% | 1/34,713 | 0.00% | 99.82% | 1.78% |
| Supplemented logistic | 0.859222334 | 21,861/60,300 | 36.25% | 1/34,713 | 0.00% | 100.00% | 53.21% |

| Model | Benign catalog | False warnings | False-warning rate |
| --- | --- | --- | --- |
| Fresh gradient boosting | Self-Hosted | 1/227 | 0.44% |
| Fresh gradient boosting | DMOZ | 0/381 | 0.00% |
| Fresh logistic | Self-Hosted | 1/227 | 0.44% |
| Fresh logistic | DMOZ | 5/381 | 1.31% |
| Supplemented logistic | Self-Hosted | 7/227 | 3.08% |
| Supplemented logistic | DMOZ | 4/381 | 1.05% |

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fresh gradient boosting | Validation | Akamai LUDA | — | — | 10/1,634 | 0.61% | — | — |
| Fresh gradient boosting | Validation | Dated PhishTank | 599/1,376 | 43.53% | — | — | — | — |
| Fresh gradient boosting | Validation | Ebbu2017 | 1,352/4,945 | 27.34% | 2/5,973 | 0.03% | 99.85% | 42.93% |
| Fresh gradient boosting | Validation | PhishTank/Common Crawl | 2,621/8,441 | 31.05% | 1/10,286 | 0.01% | 99.96% | 47.38% |
| Fresh gradient boosting | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Fresh gradient boosting | Development test | Akamai LUDA | — | — | 15/1,633 | 0.92% | — | — |
| Fresh gradient boosting | Development test | Dated PhishTank | 498/1,376 | 36.19% | — | — | — | — |
| Fresh gradient boosting | Development test | Ebbu2017 | 1,422/4,945 | 28.76% | 3/5,973 | 0.05% | 99.79% | 44.65% |
| Fresh gradient boosting | Development test | PhishTank/Common Crawl | 1,604/8,441 | 19.00% | 2/10,286 | 0.02% | 99.88% | 31.93% |
| Fresh gradient boosting | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Fresh logistic | Validation | Akamai LUDA | — | — | 14/1,634 | 0.86% | — | — |
| Fresh logistic | Validation | Dated PhishTank | 450/1,376 | 32.70% | — | — | — | — |
| Fresh logistic | Validation | Ebbu2017 | 1,271/4,945 | 25.70% | 30/5,973 | 0.50% | 97.69% | 40.70% |
| Fresh logistic | Validation | PhishTank/Common Crawl | 1,756/8,441 | 20.80% | 76/10,286 | 0.74% | 95.85% | 34.19% |
| Fresh logistic | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Fresh logistic | Development test | Akamai LUDA | — | — | 26/1,633 | 1.59% | — | — |
| Fresh logistic | Development test | Dated PhishTank | 374/1,376 | 27.18% | — | — | — | — |
| Fresh logistic | Development test | Ebbu2017 | 1,292/4,945 | 26.13% | 21/5,973 | 0.35% | 98.40% | 41.29% |
| Fresh logistic | Development test | PhishTank/Common Crawl | 1,279/8,441 | 15.15% | 57/10,286 | 0.55% | 95.73% | 26.16% |
| Fresh logistic | Development test | Public APIs | — | — | 11/375 | 2.93% | — | — |

## 9. Refits of original pipelines with Akamai deep links

The original feature configurations were preserved. The refits added 4,979 Akamai training links. A separate 1,547 links were used for validation and 1,641 for development testing.

| Model | Operating point | Threshold | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Boosted deep-link refit | Refit + calibration | 0.973561507 | 162/60,300 | 0.27% | 1/34,713 | 0.00% | 99.39% | 0.54% |
| Original gradient boosting | Original threshold | 0.939806901 | 43,082/60,300 | 71.45% | 1/34,713 | 0.00% | 100.00% | 83.34% |
| Original gradient boosting | Threshold change only | 0.994385290 | 84/60,300 | 0.14% | 0/34,713 | 0.00% | 100.00% | 0.28% |
| Logistic deep-link refit | Refit + calibration | 0.966875518 | 87/60,300 | 0.14% | 0/34,713 | 0.00% | 100.00% | 0.29% |
| Supplemented logistic | Original threshold | 0.859222334 | 21,861/60,300 | 36.25% | 1/34,713 | 0.00% | 100.00% | 53.21% |
| Supplemented logistic | Threshold change only | 0.979352614 | 68/60,300 | 0.11% | 0/34,713 | 0.00% | 100.00% | 0.23% |

| Model | Benign catalog | False warnings | False-warning rate |
| --- | --- | --- | --- |
| Boosted deep-link refit (Refit + calibration) | Self-Hosted | 0/227 | 0.00% |
| Boosted deep-link refit (Refit + calibration) | DMOZ | 0/381 | 0.00% |
| Original gradient boosting (Original threshold) | Self-Hosted | 4/227 | 1.76% |
| Original gradient boosting (Original threshold) | DMOZ | 3/381 | 0.79% |
| Original gradient boosting (Threshold change only) | Self-Hosted | 0/227 | 0.00% |
| Original gradient boosting (Threshold change only) | DMOZ | 0/381 | 0.00% |
| Logistic deep-link refit (Refit + calibration) | Self-Hosted | 1/227 | 0.44% |
| Logistic deep-link refit (Refit + calibration) | DMOZ | 0/381 | 0.00% |
| Supplemented logistic (Original threshold) | Self-Hosted | 7/227 | 3.08% |
| Supplemented logistic (Original threshold) | DMOZ | 4/381 | 1.05% |
| Supplemented logistic (Threshold change only) | Self-Hosted | 0/227 | 0.00% |
| Supplemented logistic (Threshold change only) | DMOZ | 0/381 | 0.00% |

| Model | Split | Cohort | Phishing caught | Recall | False warnings | False-warning rate | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Boosted deep-link refit (Refit + calibration) | Validation | Akamai LUDA | — | — | 15/1,547 | 0.97% | — | — |
| Boosted deep-link refit (Refit + calibration) | Validation | Dated PhishTank | 590/1,375 | 42.91% | — | — | — | — |
| Boosted deep-link refit (Refit + calibration) | Validation | Ebbu2017 | 1,562/4,945 | 31.59% | 2/5,973 | 0.03% | 99.87% | 48.00% |
| Boosted deep-link refit (Refit + calibration) | Validation | PhishTank/Common Crawl | 2,557/8,441 | 30.29% | 6/10,286 | 0.06% | 99.77% | 46.47% |
| Boosted deep-link refit (Refit + calibration) | Validation | Public APIs | — | — | 1/375 | 0.27% | — | — |
| Boosted deep-link refit (Refit + calibration) | Development test | Akamai LUDA | — | — | 13/1,641 | 0.79% | — | — |
| Boosted deep-link refit (Refit + calibration) | Development test | Dated PhishTank | 598/1,376 | 43.46% | — | — | — | — |
| Boosted deep-link refit (Refit + calibration) | Development test | Ebbu2017 | 1,588/4,945 | 32.11% | 10/5,972 | 0.17% | 99.37% | 48.54% |
| Boosted deep-link refit (Refit + calibration) | Development test | PhishTank/Common Crawl | 3,013/8,442 | 35.69% | 3/10,286 | 0.03% | 99.90% | 52.59% |
| Boosted deep-link refit (Refit + calibration) | Development test | Public APIs | — | — | 4/375 | 1.07% | — | — |
| Original gradient boosting (Original threshold) | Validation | Akamai LUDA | — | — | 284/1,547 | 18.36% | — | — |
| Original gradient boosting (Original threshold) | Validation | Dated PhishTank | 772/1,375 | 56.15% | — | — | — | — |
| Original gradient boosting (Original threshold) | Validation | Ebbu2017 | 2,838/4,945 | 57.39% | 30/5,973 | 0.50% | 98.95% | 72.65% |
| Original gradient boosting (Original threshold) | Validation | PhishTank/Common Crawl | 3,536/8,441 | 41.89% | 32/10,286 | 0.31% | 99.10% | 58.89% |
| Original gradient boosting (Original threshold) | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Original gradient boosting (Original threshold) | Development test | Akamai LUDA | — | — | 320/1,641 | 19.50% | — | — |
| Original gradient boosting (Original threshold) | Development test | Dated PhishTank | 775/1,376 | 56.32% | — | — | — | — |
| Original gradient boosting (Original threshold) | Development test | Ebbu2017 | 2,952/4,945 | 59.70% | 42/5,972 | 0.70% | 98.60% | 74.37% |
| Original gradient boosting (Original threshold) | Development test | PhishTank/Common Crawl | 4,730/8,442 | 56.03% | 19/10,286 | 0.18% | 99.60% | 71.72% |
| Original gradient boosting (Original threshold) | Development test | Public APIs | — | — | 7/375 | 1.87% | — | — |
| Original gradient boosting (Threshold change only) | Validation | Akamai LUDA | — | — | 12/1,547 | 0.78% | — | — |
| Original gradient boosting (Threshold change only) | Validation | Dated PhishTank | 301/1,375 | 21.89% | — | — | — | — |
| Original gradient boosting (Threshold change only) | Validation | Ebbu2017 | 906/4,945 | 18.32% | 1/5,973 | 0.02% | 99.89% | 30.96% |
| Original gradient boosting (Threshold change only) | Validation | PhishTank/Common Crawl | 957/8,441 | 11.34% | 0/10,286 | 0.00% | 100.00% | 20.37% |
| Original gradient boosting (Threshold change only) | Validation | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Original gradient boosting (Threshold change only) | Development test | Akamai LUDA | — | — | 12/1,641 | 0.73% | — | — |
| Original gradient boosting (Threshold change only) | Development test | Dated PhishTank | 286/1,376 | 20.78% | — | — | — | — |
| Original gradient boosting (Threshold change only) | Development test | Ebbu2017 | 987/4,945 | 19.96% | 0/5,972 | 0.00% | 100.00% | 33.28% |
| Original gradient boosting (Threshold change only) | Development test | PhishTank/Common Crawl | 1,343/8,442 | 15.91% | 0/10,286 | 0.00% | 100.00% | 27.45% |
| Original gradient boosting (Threshold change only) | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Logistic deep-link refit (Refit + calibration) | Validation | Akamai LUDA | — | — | 15/1,547 | 0.97% | — | — |
| Logistic deep-link refit (Refit + calibration) | Validation | Dated PhishTank | 572/1,375 | 41.60% | — | — | — | — |
| Logistic deep-link refit (Refit + calibration) | Validation | Ebbu2017 | 1,530/4,945 | 30.94% | 1/5,973 | 0.02% | 99.93% | 47.25% |
| Logistic deep-link refit (Refit + calibration) | Validation | PhishTank/Common Crawl | 1,414/8,441 | 16.75% | 1/10,286 | 0.01% | 99.93% | 28.69% |
| Logistic deep-link refit (Refit + calibration) | Validation | Public APIs | — | — | 1/375 | 0.27% | — | — |
| Logistic deep-link refit (Refit + calibration) | Development test | Akamai LUDA | — | — | 7/1,641 | 0.43% | — | — |
| Logistic deep-link refit (Refit + calibration) | Development test | Dated PhishTank | 606/1,376 | 44.04% | — | — | — | — |
| Logistic deep-link refit (Refit + calibration) | Development test | Ebbu2017 | 1,385/4,945 | 28.01% | 2/5,972 | 0.03% | 99.86% | 43.75% |
| Logistic deep-link refit (Refit + calibration) | Development test | PhishTank/Common Crawl | 1,387/8,442 | 16.43% | 1/10,286 | 0.01% | 99.93% | 28.22% |
| Logistic deep-link refit (Refit + calibration) | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Supplemented logistic (Original threshold) | Validation | Akamai LUDA | — | — | 62/1,547 | 4.01% | — | — |
| Supplemented logistic (Original threshold) | Validation | Dated PhishTank | 950/1,375 | 69.09% | — | — | — | — |
| Supplemented logistic (Original threshold) | Validation | Ebbu2017 | 3,465/4,945 | 70.07% | 17/5,973 | 0.28% | 99.51% | 82.24% |
| Supplemented logistic (Original threshold) | Validation | PhishTank/Common Crawl | 2,786/8,441 | 33.01% | 18/10,286 | 0.17% | 99.36% | 49.55% |
| Supplemented logistic (Original threshold) | Validation | Public APIs | — | — | 3/375 | 0.80% | — | — |
| Supplemented logistic (Original threshold) | Development test | Akamai LUDA | — | — | 43/1,641 | 2.62% | — | — |
| Supplemented logistic (Original threshold) | Development test | Dated PhishTank | 955/1,376 | 69.40% | — | — | — | — |
| Supplemented logistic (Original threshold) | Development test | Ebbu2017 | 3,411/4,945 | 68.98% | 16/5,972 | 0.27% | 99.53% | 81.49% |
| Supplemented logistic (Original threshold) | Development test | PhishTank/Common Crawl | 2,369/8,442 | 28.06% | 24/10,286 | 0.23% | 99.00% | 43.73% |
| Supplemented logistic (Original threshold) | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Supplemented logistic (Threshold change only) | Validation | Akamai LUDA | — | — | 15/1,547 | 0.97% | — | — |
| Supplemented logistic (Threshold change only) | Validation | Dated PhishTank | 422/1,375 | 30.69% | — | — | — | — |
| Supplemented logistic (Threshold change only) | Validation | Ebbu2017 | 1,457/4,945 | 29.46% | 0/5,973 | 0.00% | 100.00% | 45.52% |
| Supplemented logistic (Threshold change only) | Validation | PhishTank/Common Crawl | 979/8,441 | 11.60% | 0/10,286 | 0.00% | 100.00% | 20.79% |
| Supplemented logistic (Threshold change only) | Validation | Public APIs | — | — | 0/375 | 0.00% | — | — |
| Supplemented logistic (Threshold change only) | Development test | Akamai LUDA | — | — | 6/1,641 | 0.37% | — | — |
| Supplemented logistic (Threshold change only) | Development test | Dated PhishTank | 449/1,376 | 32.63% | — | — | — | — |
| Supplemented logistic (Threshold change only) | Development test | Ebbu2017 | 1,374/4,945 | 27.79% | 1/5,972 | 0.02% | 99.93% | 43.48% |
| Supplemented logistic (Threshold change only) | Development test | PhishTank/Common Crawl | 919/8,442 | 10.89% | 1/10,286 | 0.01% | 99.89% | 19.63% |
| Supplemented logistic (Threshold change only) | Development test | Public APIs | — | — | 0/375 | 0.00% | — | — |

## 10. Host, path, and full-URL ablation

The three logistic regressions used the same 99,166 training URLs, sample weights, feature settings, and domain-disjoint splits. Only the input component varied. Each threshold was frozen on validation using the 1% false-warning budget per benign source. Full-URL results reproduce the earlier logistic refit.

| Input | Mean validation recall | LegitPhish phishing caught | LegitPhish recall | Akamai development false warnings | Self-Hosted false warnings | DMOZ false warnings |
| --- | --- | --- | --- | --- | --- | --- |
| Full URL | 29.76% | 87/60,300 | 0.14% | 7/1,641 (0.43%) | 1/227 (0.44%) | 0/381 (0.00%) |
| Host only | 27.00% | 496/60,300 | 0.82% | 6/1,641 (0.37%) | 0/227 (0.00%) | 1/381 (0.26%) |
| Path only | 18.71% | 65/60,300 | 0.11% | 6/1,641 (0.37%) | 5/227 (2.20%) | 3/381 (0.79%) |

Host only led on repeated LegitPhish. Full URL led on mean validation recall, and recall rankings varied across development phishing sources. No ablation demonstrates adequate recall under the false-warning target. The comparison uses repeated external cohorts. Historical training collection dates remain unverified, so the results do not establish temporal generalization. Domain-cluster bootstrap intervals and per-source counts are available in the result JSON.

## 11. Frozen URLBERT-tiny v6 versus host-only logistic regression

URLBERT's encoder was frozen. A new weighted logistic head used standardized CLS and masked-mean embeddings from the same 99,166 training URLs. The threshold was frozen on the same validation split using the 1% false-warning budget per source. The comparison sets were reused from prior rounds. Encoder pretraining overlap has not been ruled out.

| Model | Mean validation recall | LegitPhish phishing caught | LegitPhish recall | LegitPhish false warnings | Akamai development false warnings | Self-Hosted false warnings | DMOZ false warnings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| URLBERT-tiny v6 with a fresh head | 41.69% | 548/60,300 | 0.91% | 1/34,713 | 10/1,641 (0.61%) | 2/227 (0.88%) | 1/381 (0.26%) |
| Host-only logistic regression | 27.00% | 496/60,300 | 0.82% | 17/34,713 | 6/1,641 (0.37%) | 0/227 (0.00%) | 1/381 (0.26%) |

Both models stayed within the observed false-warning budget on every measured benign cohort. URLBERT caught 52 additional phishing URLs, a 0.086-percentage-point gain on LegitPhish. It also flagged six additional links across the Akamai and Self-Hosted cohorts. Its recall remains below 1% on the repeated phishing benchmark.

## 12. Hybrid semantic and lexical URL models

All candidates used the same 99,166 training URLs, domain-disjoint splits, and sample weights. Each threshold was fixed on validation. The boosted embedding-and-structure model was selected on development data before the repeated external comparison was scored.

| Model | Mean development recall | LegitPhish phishing caught | LegitPhish recall | Akamai development false warnings | Self-Hosted false warnings | DMOZ false warnings | Within 1% on all observed benign cohorts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Host-only logistic control | 26.02% | 496/60,300 | 0.82% | 6/1,641 (0.37%) | 0/227 (0.00%) | 1/381 (0.26%) | Yes |
| Previous URLBERT logistic head | 30.16% | 548/60,300 | 0.91% | 10/1,641 (0.61%) | 2/227 (0.88%) | 1/381 (0.26%) | Yes |
| Embedding-only linear refit | 29.01% | 521/60,300 | 0.86% | 9/1,641 (0.55%) | 2/227 (0.88%) | 1/381 (0.26%) | Yes |
| URLBERT, hostname n-grams, and structure | 37.21% | 434/60,300 | 0.72% | 11/1,641 (0.67%) | 1/227 (0.44%) | 0/381 (0.00%) | Yes |
| Boosted embeddings and structure | 42.40% | 538/60,300 | 0.89% | 12/1,641 (0.73%) | 4/227 (1.76%) | 0/381 (0.00%) | No |
| Equal-weight blend of the two hybrid models | 39.28% | 356/60,300 | 0.59% | 12/1,641 (0.73%) | 1/227 (0.44%) | 0/381 (0.00%) | Yes |

The previous URLBERT head still leads on repeated LegitPhish within the observed warning budget. The blend leads on mean development recall among rows that meet the external warning budget. The development winner failed the Self-Hosted cap. No candidate demonstrated adequate external recall. A later-collected test and encoder pretraining-overlap audit are still pending.

## 13. Data audit before the next comparison

The audit rebuilt the existing cohorts with the pinned inputs and shared URL normalizer. The results cover 165,145 development URLs, 95,013 LegitPhish URLs, and 608 additional benign deep links from the two catalogs. In this study a deep link is an HTTP(S) URL with a non-root path. The model takes the raw URL and computes its own features. An incoming dataset needs the URL and label, with dates and provenance for evaluation.

| Cohort | Benign URLs with a deep path | Phishing URLs with a deep path |
| --- | ---: | ---: |
| Training | 51,867 / 54,880 (94.51%) | 34,046 / 44,286 (76.88%) |
| Validation | 17,140 / 18,181 (94.27%) | 8,855 / 14,761 (59.99%) |
| Development test | 17,269 / 18,274 (94.50%) | 12,286 / 14,763 (83.22%) |
| Reused LegitPhish | 65 / 34,713 (0.19%) | 60,145 / 60,300 (99.74%) |

- **URL depth reverses across sources.** A fixed rule that flags every deep link scored 99.77% accuracy and 99.78% balanced accuracy on LegitPhish. The same rule scored 40.23% accuracy on the development test and falsely flagged 94.50% of its benign URLs and all 608 benign catalog deep links.
- **Scheme and domain concentration are also source-specific.** Every eligible Akamai URL has an HTTP scheme. Ebbu2017 has 504 HTTPS phishing URLs out of 24,726 (2.04%), while PhishTank/Common Crawl has 40,465 out of 42,206 (95.87%). The latter also gets 19,823 of its 42,206 phishing URLs (46.97%) from its ten largest domain groups.
- **Domain isolation is working.** The three development partitions share zero exact URLs or registrable domains. Their filtered external cohorts also share zero exact URLs or domains with development. Across training and the development test, 1,145 distinct exact path-and-query patterns recur after ignoring scheme and host on paths of at least 12 characters. Some patterns can be ordinary site paths. LegitPhish shares 3 domains with Self-Hosted and 19 with DMOZ, so treat these as separate benchmark views without pooling their domain counts.
- **Dates only partly support a time split.** The pinned PhishTank supplement records phishing submissions from July 1 through August 26, 2025. The full development mix lacks verified row-level collection dates. These rerun benchmarks establish neither a later-than-training claim nor the absence of pretrained encoder overlap.

### Intake and selection for the next run

1. Acquire raw URLs, labels, collection dates and source provenance for both classes. [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish) documents the first three fields and is a candidate for a source-transfer test. Its model-relevant rows and benign deep-link coverage remain unverified. A cohort collected prospectively after candidate freeze can support a strict timing claim.
2. Measure availability by source, date, registrable domain, class, HTTP(S) scheme and path depth before splitting. Report exact duplicates, label conflicts and rejected URLs. Require meaningful coverage of both classes in the deep-path slice. Measure source-specific coverage and keep legitimate roots as a separate slice. Inspect repeated templates and, where campaign IDs are available, group those campaigns as well as domains. Keep the naturally sampled cohort alongside the structure-matched slice.
3. Freeze a hostname baseline, a freshly trained host-and-path character model, and the strongest existing development comparator before external scoring. Fit and tune on development data. Rank by mean balanced accuracy across mixed-label sources, with results for root and deep-path URLs separately. Also compare phishing recall at thresholds selected on validation for the 1% false-warning limit and report uncertainty by resampling registrable domains. The final cohort stays out of model selection and threshold tuning.

## 14. URL patterns by source and path depth

The audit measured 11 structural indicators within each source and label. The table compares only URLs with non-root paths from the two mixed-label development sources. Rates average each domain's URL-level fraction with equal weight per domain within each class, to reduce the influence of high-volume hosts.

| Indicator | Ebbu2017 benign / phishing | PhishTank/Common Crawl benign / phishing |
| --- | ---: | ---: |
| Digit in hostname | 5.8% / 7.1% | 3.7% / 52.7% |
| Hyphen in hostname | 7.4% / 10.3% | 6.1% / 50.6% |
| Digit in path | 39.6% / 24.9% | 39.9% / 29.2% |
| URL at least 80 characters | 21.5% / 16.3% | 32.2% / 15.0% |
| Nonempty query | 3.4% / 9.4% | 30.0% / 12.4% |
| At least three path segments | 35.6% / 58.4% | 44.9% / 12.6% |
| HTTPS | 27.8% / 2.5% | 69.2% / 93.3% |

- **Literal-IP hosts expose another LegitPhish shortcut.** A rule that flags literal-IP hosts detects 48,833 of 60,300 LegitPhish phishing URLs (80.98%) and zero of its 34,713 benign URLs. It detects 47 of 14,763 development-test phishing URLs (0.32%) and flags 5 of 18,274 benign URLs (0.03%). Report future external scores separately for hostname URLs and literal-IP URLs.
- **Hostname digits and hyphens increase among phishing deep links in both mixed-label sources.** The effect sizes differ sharply. Akamai's benign deep links have an 88.2% domain-weighted hostname digit rate on the development test. This limits the value of digits in isolation.
- **Long and numeric paths are common in benign deep links.** Within both mixed-label sources, benign deep links more often have digits in their paths and reach 80 characters. HTTPS, query strings and path segment count reverse direction by source.
- A compact next comparison can test a hostname-only baseline and a host-and-path model on the same frozen domains. Report performance for root and deep paths, literal-IP and hostname URLs, and each source. These descriptive patterns are hypotheses for the comparison.

## 15. Separate hostname and path model comparison

Two fresh L2 logistic regressions were fitted on the same 99,166 training URLs with identical source and class weights. Both used character 3–5 gram TF-IDF. The second model added a separately vectorized path channel. Neither lexical model used the scheme or query. Both thresholds were frozen on their shared validation split under a 1% false-warning limit per benign source. The saved URLBERT comparison supplies the incumbent's aggregate results on the same cohorts.

| Model | Development balanced accuracy | Development recall | Development false warnings | Reused LegitPhish recall | Self-Hosted false warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh hostname only | 58.91% | 18.21% | 72/18,274 (0.39%) | 759/60,300 (1.26%) | 0/227 (0.00%) |
| Fresh hostname + path | 61.46% | 22.97% | 9/18,274 (0.05%) | 114/60,300 (0.19%) | 3/227 (1.32%) |
| Historical URLBERT + logistic head | 62.32% | 24.79% | 29/18,274 (0.16%) | 548/60,300 (0.91%) | 2/227 (0.88%) |

Development values in the table pool the development test. The JSON includes per-source rates. On development deep links, path features raised recall from 8.70% to 16.69% while reducing the false-warning rate from 0.41% to 0.05%. Root URL recall fell from 65.40% to 54.10%. With LegitPhish's literal-IP URLs excluded, the hostname-only model still led the path model, detecting 281/11,467 (2.45%) versus 101/11,467 (0.88%).

Hostname-only is the stronger new candidate for another external test. It led on the reused external phishing cohort and stayed within 1% on each observed benign cohort. URLBERT led on pooled development balanced accuracy among these three candidates. The path model missed the limit on Self-Hosted. The independent Hannousse–Yahiouche CSV was identified but the download did not complete. A fresh holdout and a generalization winner remain pending.

## 16. Hannousse–Yahiouche domain-disjoint holdout

The May 2020 [Hannousse–Yahiouche dataset](https://data.mendeley.com/datasets/c2gw7fy2j4/3) contained 11,430 labeled rows. Filtering removed 5,097 rows with development-domain overlap, 45 with domains from LegitPhish or the two benign catalogs, 11 malformed or unsupported URLs, and 4 duplicates. The remaining 6,273 URLs span 4,621 domain groups. The deep-link slice contains 181 benign URLs and 3,342 phishing URLs. There are 92 literal-IP phishing URLs and zero literal-IP benign URLs. Treat the false-warning rates for the small benign deep-link slice as descriptive.

The comparison uses the historical validation thresholds for all candidates. The lexical models were loaded from the exact saved artifacts. The URLBERT head was reconstructed from the pinned encoder and original training split. This is a different-source test. The corpus predates some training sources, and URLBERT pretraining overlap remains unverified.

| Model | Balanced accuracy | Phishing recall | False warnings | Deep-link recall | Deep-link false warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hostname only | 51.98% | 223/4,276 (5.22%) | 25/1,997 (1.25%) | 117/3,342 (3.50%) | 1/181 (0.55%) |
| Hostname + path | 56.64% | 574/4,276 (13.42%) | 3/1,997 (0.15%) | 514/3,342 (15.38%) | 1/181 (0.55%) |
| URLBERT + logistic head | 64.97% | 1,291/4,276 (30.19%) | 5/1,997 (0.25%) | 1,092/3,342 (32.68%) | 2/181 (1.10%) |

URLBERT reproduced its historical cutoff and validation warning counts before scoring. It led on balanced accuracy and recall and stayed within the 1% false-warning limit overall. It exceeded 1% on the benign deep-link slice by one warning. Hostname + path led among candidates within 1% on that slice and reproduced its benefit on phishing deep links. URLBERT's recall on hostname URLs was 30.35% and on literal-IP URLs 22.83%. Ranking remains sensitive to dataset choice. On reused LegitPhish the best recall among these candidates was 1.26%.

## 17. Holdout composition and model disagreement

Domain exclusion had a much larger effect on benign deep links than on the other slices. The table counts valid, deduplicated rows before and after the domain filter.

| Class and URL depth | Before domain filter | Retained |
| --- | ---: | ---: |
| Benign root | 2,211 | 1,816 (82.1%) |
| Benign deep | 3,499 | 181 (5.2%) |
| Phishing root | 1,128 | 934 (82.8%) |
| Phishing deep | 4,577 | 3,342 (73.0%) |

The benign deep-link share fell from 61.3% to 9.1%, and the phishing share of the full set grew from about 50% to 68.2%. A classifier that labels everything phishing would therefore score 68.2% raw accuracy and raise false warnings on all benign URLs. Just 1 of the 4,621 retained domain groups contains both labels. The holdout gives limited coverage of phishing and legitimate URLs sharing a domain.

Among retained deep links with named hosts, non-`www` subdomains appear in 29.0% of phishing URLs and 5.5% of benign URLs. Hostname digits and hyphens again occur more often in phishing. Numeric paths occur in 46.4% of phishing versus 11.0% of benign deep links. In the earlier equal-domain development analyses, both sources showed the opposite direction for numeric paths. These comparisons use different weighting and the holdout excludes literal IP hosts.

Weighting alone can reverse a signal. In the PhishTank/Common Crawl development deep-link slice, queries appear in 56.5% of phishing URLs and 10.9% of benign URLs when every URL counts equally. When each domain has equal weight within its class, the rates are 12.4% and 30.0%. Report both weighting schemes when evaluating such features.

At their frozen thresholds, the lexical models both caught 62 deep phishing URLs. Hostname + path uniquely caught 452, and hostname-only uniquely caught 55. The path-free model uniquely caught 46 root phishing URLs. The models each flagged one benign deep link, and those two warnings were on different URLs. These are paired counts at each model's chosen threshold.

## 18. Consolidated corpus analysis

The downloadable corpus was subsequently deduplicated to 563,366 distinct URL keys. There are 282,335 benign, 280,237 phishing, 200 of unspecified malicious type, and 594 unverified entries. The export collapsed 118,335 repeat observations, excluded 6,126 unparseable observations, and withheld 106 keys with incompatible labels. Each surviving row retains its source list and observation count. The key preserves host, explicit port, path and nonempty query, and collapses scheme variants and the empty root path. The [deduplication audit](deduplicated-corpus-audit.json) reconciles these counts. The analysis below describes the original observation archive.

The Parquet corpus contains 688,101 URL observations from 13 locally available sources. It preserves each source's raw URL, reported label, source label and row number, and any supplied per-URL observation timestamp. It adds the normalized URL key, hostname, registrable domain and URL structure flags. The [audit](consolidated-corpus-audit.json) includes source checksums and pairwise overlap. Duplicate files and prior filtered extracts are represented through their underlying source, and each source's original feature columns remain in its original file.

| Population | Count |
| --- | ---: |
| All source observations | 688,101 |
| Binary-label observations with an explicit, valid HTTP(S) URL | 544,131 |
| Distinct normalized URLs among those observations | 475,595 |
| Distinct normalized URLs with conflicting binary labels | 55 |
| Distinct benign URLs after withholding conflicts | 235,563 |
| Distinct phishing URLs after withholding conflicts | 239,977 |

- **Sources overlap substantially.** PhiUSIIL and LegitPhish share 36,935 exact normalized URLs and 36,487 domain groups. Hannousse–Yahiouche and Ebbu2017 share 4,022 exact normalized URLs. Carry source provenance into future splits and check domain overlap before evaluating.
- **Path depth remains source-dependent.** In the pooled unique binary data, 38.7% of benign and 61.7% of phishing URLs have deep paths. Equal domain weighting lowers these rates to 19.6% and 46.1%. PhiUSIIL contributes 134,850 benign URLs with zero deep paths, whereas the raw PhishTank/Common Crawl source has deep paths on 94.5% of benign and 65.1% of phishing URLs.
- **Literal-IP phishing is concentrated in one source.** Eligible LegitPhish rows account for 48,833 of the 49,802 distinct phishing URLs with literal IP hosts in the combined population. Report the IP and hostname slices separately.
- **Nearly balanced pooled classes hide unequal domain coverage.** Just 444 registrable domain groups contain both labels after exact conflicts are withheld. The ten largest phishing domain groups account for 26,288 distinct URLs, about 11.0% of all phishing URLs.
- **Scheme and label uncertainty remain visible.** The corpus preserves scheme-free PhishStorm and WHOIS-cache rows without assigning a transport, and retains Akamai's generic malicious label and the unverified WHOIS benign proxy. Those observations are outside the strict binary analysis. Treat the consolidated file as a research archive. Keep previously evaluated source cohorts out of any new final evaluation.

## 19. Dominant patterns in the deduplicated corpus

The analysis covers 562,572 of 563,366 unique URL keys with binary labels. The remaining 794 have unspecified malicious or unverified labels. Rates below are benign / phishing percentages. Equal-domain rates average each registrable domain's URL-level rate separately by class. Comparisons are descriptive and use data that previously contributed to training or evaluation.

| Pattern | URL-weighted, full corpus | Equal-domain, full corpus | Equal-domain, named-host deep links |
| --- | ---: | ---: | ---: |
| Hostname contains digits | 5.8 / 39.3 | 6.7 / 41.9 | 16.9 / 21.3 |
| Hostname contains hyphens | 6.4 / 20.8 | 7.4 / 23.7 | 6.8 / 23.9 |
| Hostname at least 30 characters | 2.1 / 15.3 | 2.4 / 17.6 | 1.4 / 17.2 |
| Hostname has at least three dots | 12.3 / 31.9 | 11.4 / 29.8 | 8.0 / 13.8 |
| Non-root path | 49.0 / 66.6 | 26.5 / 51.9 | 100 / 100 |
| At least three path segments | 21.8 / 19.1 | 7.6 / 13.7 | 29.3 / 39.7 |
| Path at least 25 characters | 24.0 / 23.9 | 13.0 / 13.6 | 49.4 / 39.3 |
| Path contains digits | 20.7 / 25.4 | 9.8 / 10.6 | 36.9 / 29.3 |
| Query present | 3.6 / 12.1 | 3.0 / 5.8 | 10.9 / 14.7 |
| Query has at least three ampersand-delimited fields | 0.6 / 3.9 | 0.6 / 1.3 | 2.1 / 3.5 |
| URL key at least 80 characters | 5.6 / 13.6 | 6.2 / 6.9 | 22.9 / 18.8 |
| Percent-encoded path or query | 0.9 / 1.1 | 0.7 / 0.6 | 2.8 / 1.7 |

- **Hostname length, digits and hyphens travel best across the measured sources.** Each occurred more often in phishing in all five source profiles with at least 100 named-host deep links per label, using equal domain weights. These profiles use pooled labels and can share URL keys. Hostname digits had a particularly large root-URL gap, 2.7% vs. 34.5%, and a smaller gap on deep links, 16.9% vs. 21.3%.
- **Path and query signals depend on the cohort.** On named-host deep links, numeric paths changed direction between URL weights (42.2% vs. 47.6%) and domain weights (36.9% vs. 29.3%). A key length of 80 or more did the same (11.4% vs. 26.2%, then 22.9% vs. 18.8%). Queries were more common in phishing in four of five source profiles. PhishTank/Common Crawl was the exception under domain weighting.
- **IP hosts explain the apparent port signal.** Explicit ports occurred in 14.6% of phishing URLs overall and 0.1% of phishing URLs with named hosts. Literal IPs occurred in 17.7% of phishing URLs. The preceding source audit found that almost all known literal-IP phishing came from LegitPhish.
- **Shared domains reward page-level features.** The 530 mixed-label domains contain 8,229 benign and 20,719 phishing URL keys. Within these domains, equal-domain rates show the largest class gaps for keys at least 80 characters (8.7% vs. 24.8%), queries (11.5% vs. 24.7%), and numeric paths (18.8% vs. 31.6%).
- **Provenance is itself imbalanced.** About 30.9% of benign keys and 2.0% of phishing keys appear in multiple sources. Source membership and observation count are audit attributes and can encode how the corpus was assembled.

The [complete pattern audit](unique-corpus-patterns.json) contains 14 indicators across pooled, hostname, root, deep-link, mixed-label-domain and source slices. The observed directions motivate feature tests on unseen domains.

## 20. URLBERT with separate hostname and path channels

The challenger concatenates the same frozen URLBERT CLS and masked-mean embeddings with separate hostname and path character 3–5 gram TF-IDF vectors. The lexical channels use the parsed hostname and path. URLBERT still receives the full normalized URL. The challenger uses a liblinear logistic head, while the previous URLBERT head used scikit-learn's default solver. Both use the original 99,166 training URLs and source-class weights. Each cutoff comes from the same validation split under the 1% false-warning limit per benign source.

The comparison reuses the 6,273 domain-disjoint Hannousse–Yahiouche URLs. This benchmark informed the decision to test the challenger, so the result measures the head-to-head performance on a known evaluation cohort.

| Model | Balanced accuracy | Overall recall | Overall false warnings | Deep-link recall | Deep-link false warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| URLBERT + logistic head | 64.97% | 1,291/4,276 (30.19%) | 5/1,997 (0.25%) | 1,092/3,342 (32.68%) | 2/181 (1.10%) |
| URLBERT + hostname and path | 60.97% | 949/4,276 (22.19%) | 5/1,997 (0.25%) | 733/3,342 (21.93%) | 0/181 (0.00%) |

The hybrid caught 17 more root phishing URLs and 359 fewer deep phishing URLs. It met the observed 1% limit both overall and on the deep-link slice. That slice contains 181 benign URLs, so its false-warning rate remains imprecise. Keep the original URLBERT head as the lead for overall recall.

## 21. URLBERT with root and deep-link heads

The routed model uses the frozen URLBERT embeddings and a shared logistic score. A root or deep-link residual head adds route-specific weights. Both heads are trained jointly with L2 regularization on the original training data. One global threshold was frozen on validation under the 1% cap per benign source.

| Model | Balanced accuracy | Overall recall | Overall false warnings | Deep-link recall | Deep-link false warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original URLBERT | 64.97% | 30.19% | 5/1,997 (0.25%) | 32.68% | 2/181 (1.10%) |
| Routed URLBERT | 70.63% | 43.22% | 39/1,997 (1.95%) | 39.56% | 5/181 (2.76%) |

On the reused Hannousse holdout, routing caught 557 more phishing URLs and produced 34 more false warnings. Root recall rose from 21.31% to 56.32%. The routed model exceeded the holdout warning budget overall and on deep links. The original URLBERT remains the lead for the overall warning budget.

## 22. Warning calibration for routed URLBERT

The saved routed head was reused. Two policies used a 0.5% false-warning target on validation to leave margin for the 1% holdout budget. The global policy applied the target per source. The route-specific policy applied it per source within the root and deep-link cohorts. The validation data alone determined the thresholds.

| Model or policy | Overall recall | Overall false warnings | Root recall | Deep-link recall | Deep-link false warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original URLBERT | 30.19% | 5/1,997 (0.25%) | 21.31% | 32.68% | 2/181 (1.10%) |
| Routed, original global threshold | 43.22% | 39/1,997 (1.95%) | 56.32% | 39.56% | 5/181 (2.76%) |
| Routed, stricter global threshold | 14.57% | 10/1,997 (0.50%) | 27.62% | 10.92% | 1/181 (0.55%) |
| Routed, stricter thresholds by route | 8.58% | 1/1,997 (0.05%) | 0.21% | 10.92% | 1/181 (0.55%) |

The recalibration reproduced the original routed scores at its previous threshold. Both new policies met the observed warning limit on the reused Hannousse holdout overall and on deep links. Both lost substantial recall. A route-specific root threshold of 0.999998629 caught only two of 934 root phishing URLs. The stricter global policy retained 256 more phishing detections than the stricter route-specific policy. Original URLBERT remains the strongest tested choice for overall recall under the overall 1% cap. The benign deep-link sample contains 181 URLs.

## 23. Cross-cohort URLBERT architecture benchmark

Three model heads and five frozen model-threshold configurations were evaluated. The original logistic head was reconstructed from the original training split. The hybrid and routed heads were loaded from verified artifacts. All three reproduced their previous Hannousse counts. This benchmark covers development test, Hannousse, two benign catalogs, and LegitPhish. These are previously used project cohorts.

The JSON reports frozen-threshold recall and false-warning rates by cohort, source, root path, deep link, hostname, and literal IP. ROC AUC, average precision, and retrospective recall at 1% false warnings describe score ranking where both classes are present. Retrospective recall uses test labels to choose an operating point, so it is a diagnostic only.

The run covered 134,931 URL records across five cohorts and 674,655 model-policy decisions. Mixed-label cells below show phishing recall / benign false-warning rate. The benign-only catalog cells show false-warning rate.

| Frozen configuration | Development test | Hannousse | LegitPhish | Awesome Selfhosted | DMOZ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original URLBERT | 24.79% / 0.16% | 30.19% / 0.25% | 0.91% / 0.003% | 0.88% | 0.26% |
| Hostname-and-path hybrid | 24.39% / 0.08% | 22.19% / 0.25% | 0.28% / 0.00% | 0.88% | 0.26% |
| Routed URLBERT | 33.85% / 0.23% | 43.22% / 1.95% | 1.75% / 0.03% | 2.20% | 0.26% |
| Routed, stricter global threshold | 14.51% / 0.06% | 14.57% / 0.50% | 0.15% / 0.00% | 0.00% | 0.26% |
| Routed, stricter thresholds by route | 6.45% / 0.05% | 8.58% / 0.05% | 0.09% / 0.00% | 0.00% | 0.26% |

Original URLBERT has the highest recall on all three mixed-label cohorts among configurations that stay within the overall 1% warning cap on all five cohorts. The hybrid has the highest recall under the additional requirement that every measured benign deep-link slice stay within 1%. On Hannousse, that comparison includes only 181 benign deep links.

The hybrid has the highest ROC AUC and retrospective recall at 1% on all three mixed-label cohorts. Retrospective recall was 67.97% on development test, 51.59% on Hannousse and 85.76% on LegitPhish. Its frozen-cutoff recall on LegitPhish was only 0.28%. This gap shows that the validation-selected operating point transfers poorly to that dataset despite strong within-cohort ranking. The retrospective thresholds do not establish expected performance on unseen data.

## 24. URL-Phish v2 source-transfer benchmark

The uploaded [URL-Phish v2 dataset](https://data.mendeley.com/datasets/65z9twcx3r/2) contained 116,600 rows. The benchmark excluded 26,204 rows sharing domain groups with development or the collected corpus, 1,994 duplicate URL observations, and 25 invalid URLs. The remaining 88,377 URLs include 82,357 benign and 6,020 phishing URLs. The deep-link slice includes 17,260 benign and 2,835 phishing URLs. All model thresholds were frozen before scoring.

| Configuration | Balanced accuracy | Phishing recall | Benign false warnings | Benign deep-link false warnings |
| --- | ---: | ---: | ---: | ---: |
| Original URLBERT | 74.15% | 48.47% | 149/82,357 (0.18%) | 83/17,260 (0.48%) |
| Hostname-and-path hybrid | 77.33% | 54.73% | 58/82,357 (0.07%) | 43/17,260 (0.25%) |
| Routed URLBERT | 81.42% | 63.72% | 725/82,357 (0.88%) | 135/17,260 (0.78%) |
| Routed, stricter global threshold | 69.01% | 38.19% | 136/82,357 (0.17%) | 19/17,260 (0.11%) |
| Routed, stricter thresholds by route | 53.67% | 7.36% | 19/82,357 (0.02%) | 19/17,260 (0.11%) |

Routed URLBERT had the highest recall and met both 1% warning limits on this cohort. It previously exceeded the overall limit on Hannousse and the Awesome Selfhosted catalog. The hybrid caught 377 more phishing URLs and issued 91 fewer benign warnings than original URLBERT on URL-Phish v2. Original URLBERT and the hybrid have both stayed below the overall warning cap on every benchmark run so far, with recall leadership varying by cohort.

The dataset reports November 2024 to September 2025 for its phishing collection, and uses curated benign URLs. Domain exclusions strengthen the source-transfer test. The reported period overlaps some project inputs, and the cohort does not represent the distribution of live traffic.

## 25. Generalization comparison across six cohorts

The six cohorts total 223,308 evaluation records. Recall is averaged equally across the four mixed-label cohorts. False-warning maxima and budget passes also include the two benign-only catalogs. Each architecture uses its original validation-frozen threshold.

| Architecture | Mean phishing recall | Worst cohort recall | Maximum overall false warnings | Overall 1% cap passes | Maximum deep-link false warnings | Deep-link 1% cap passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original URLBERT | 26.09% | 0.91% | 0.88% | 6/6 | 1.10% | 5/6 |
| Hostname-and-path hybrid | 25.40% | 0.28% | 0.88% | 6/6 | 0.88% | 6/6 |
| Routed URLBERT | 35.63% | 1.75% | 2.20% | 4/6 | 2.76% | 4/6 |

Routed URLBERT led recall in all four mixed-label cohorts and exceeded the overall false-warning limit on Hannousse and Awesome Selfhosted. Original URLBERT had the highest mean and worst-cohort recall among architectures that met the overall warning cap in all six cohorts. The hybrid was the only architecture to meet the cap in all six benign deep-link slices and had the best ROC AUC in all four mixed-label cohorts, from 95.40% to 99.26%. Its recall at the frozen threshold still ranged from 0.28% to 54.73%, indicating weak operating-point transfer despite strong within-cohort ranking. All three recalled fewer than 2% of LegitPhish positives.

The comparison combines development and external cohorts, some used previously to study model choices. URL-Phish v2 excludes prior corpus domains. These results measure transfer across the tested collections. A live-traffic estimate requires a representative labeled sample.

## Source files

- [benign-deep-link-audit.json](benign-deep-link-audit.json)
- [benign-deep-link-test.json](benign-deep-link-test.json)
- [deep-link-refit-comparison.json](deep-link-refit-comparison.json)
- [external-phishdetecting.json](external-phishdetecting.json)
- [fresh-model-comparison.json](fresh-model-comparison.json)
- [metrics.json](metrics.json)
- [model-architecture-comparison.json](model-architecture-comparison.json)
- [model-manifest.json](model-manifest.json)
- [rebuild-external-check.json](rebuild-external-check.json)
- [research-data-audit.json](research-data-audit.json)
- [scratch-rebuild.json](scratch-rebuild.json)
- [training-data-validation.json](training-data-validation.json)
- [url-component-ablation.json](url-component-ablation.json)
- [urlbert-comparison.json](urlbert-comparison.json)
- [hybrid-url-model-comparison.json](hybrid-url-model-comparison.json)
- [host-path-comparison.json](host-path-comparison.json)
- [hannousse-holdout.json](hannousse-holdout.json)
- [consolidated-corpus-audit.json](consolidated-corpus-audit.json)
- [unique-corpus-patterns.json](unique-corpus-patterns.json)
- [urlbert-channel-comparison.json](urlbert-channel-comparison.json)
- [urlbert-routed-comparison.json](urlbert-routed-comparison.json)
- [urlbert-route-calibration.json](urlbert-route-calibration.json)
- [urlbert-architecture-benchmark.json](urlbert-architecture-benchmark.json)
- [urlphish-v2-benchmark.json](urlphish-v2-benchmark.json)
- [warn-only-experiment.json](warn-only-experiment.json)
