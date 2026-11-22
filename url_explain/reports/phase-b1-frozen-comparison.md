# Phase B.1 — Frozen-model comparison

The corrected LegitPhish cohort is loaded through the Phase A.3 builder and verified against its frozen fingerprint. The separate benign cohort uses URL-Phish v2 registry URLs. The URL-Phish loader excludes mixed-label equivalent keys and deduplicates scheme and root-path variants. The domain exclusion uses the prior pooled source corpus, historical development register, corrected LegitPhish cohort, and all three PhiUSIIL splits. These checks cover the known local model development data. The pretrained encoder's data exposure was not verified.

The saved GitHub TF-IDF artifact, hybrid bundle, routed bundle, and encoder are checksum-verified. Frozen decision rules use score greater than or equal to the saved cutoff. The historical Original URLBERT benchmark fits its logistic head in memory. No saved fitted Original URLBERT head was found in the workspace or nearby model artifacts, so it was excluded from scoring under the no-retraining requirement.

LegitPhish positives retain the publisher's source labels. The records lack sufficient row-level provenance to distinguish verified phishing from malware distribution. Only 62 corrected LegitPhish records carry benign source labels. The separate benign registry cohort is large enough to compare warning counts within that source, but it does not measure live false-warning rates. Because these positives and negatives come from distinct sources, the run does not use them to estimate ranking quality, live precision, or a deployment winner.

The JSON records input fingerprints, cutoffs, score quantiles, root and deep-link results, pairwise and joint decisions, and local CPU times. URLBERT runtime is measured with a shared encoder at batch size 64 and four threads, with each head timed separately. This is batch inference timing, distinct from request latency.

## Results at saved cutoffs

| Model | Corrected LegitPhish positives, 60,196 | Corrected LegitPhish benign, 62 | URL-Phish v2 benign, 82,357 |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 60,191 (99.9917%) | 53 (85.4839%) | 65,648 (79.7115%) |
| Original URLBERT | Pending saved fitted head | Pending | Pending |
| Frozen hostname + path hybrid | 154 (0.2558%) | 0 | 58 (0.0704%) |
| Routed URLBERT | 1,038 (1.7244%) | 0 | 725 (0.8803%) |

The URL-Phish benign subset spans 77,674 domain groups. The hybrid warned on 0.0230% of root URLs and 0.2491% of deep links. Routed warned on 0.9063% of root URLs and 0.7822% of deep links. Among the reported LegitPhish positives, the hybrid and Routed both warned on 104, with 50 hybrid-only and 934 Routed-only. TF-IDF warned on every reported positive caught by either transformer model and warned on 79.7115% of the separate benign proxy. The high positive catch rate is therefore paired with extensive benign warnings at this cutoff.

Median scores for reported LegitPhish positives were 0.99948 for TF-IDF, 0.77633 for the hybrid, and 0.58411 for Routed. Median scores on URL-Phish benign URLs were 0.98851, 0.06999, and 0.04857 respectively. The JSON includes additional quantiles. Score scales differ across models.

TF-IDF took 6.10 seconds for all 142,615 rows. The shared encoder took 34.44 seconds on LegitPhish and 34.76 seconds on URL-Phish. Hybrid feature extraction and scoring took another 2.81 and 3.62 seconds respectively. Routed added 0.43 and 0.60 seconds. Across 16 fixed comparison inputs, hybrid single-URL and batch scores differed by at most 0.00000136 and produced identical decisions. Joint decision and pairwise counts reconciled for every cohort and route.

The lexical artifact was saved with scikit-learn 1.6.1. This host ran 1.9.0 and reproduced the published PhiUSIIL holdout confusion matrix exactly, with 15,024 true positives, 108 false negatives, 11 false positives, and 19,291 true negatives. This checks aggregate cutoff behavior on that holdout. Exact score parity across runtimes remains unverified.

## Reproduce

Run from the repository root in the hybrid's pinned Python environment. Install the existing repository URL-normalization dependencies and PyArrow. Optionally set `THREATLENS_LEXICAL_PYTHON` to an interpreter with the lexical artifact's pinned scikit-learn version. When that version is unavailable, the research-only fallback checks the published artifact byte-for-byte and requires the full PhiUSIIL holdout confusion matrix to match before scoring.

```powershell
python -m url_explain.phase_b1_frozen_comparison | Set-Content url_explain/reports/phase-b1-frozen-comparison.json -Encoding utf8
```

No model was fitted or retuned. The historical reports and frozen hybrid cutoff were preserved. The later independently labeled evaluation remains pending.
