# Phase B.2 — Score and threshold diagnostics

The run replayed frozen inference because Phase B.1 saved score summaries and decision counts. It used the same fingerprinted cohorts and required the joint decision counts to reproduce for every class and root/deep segment before doing any analysis. The diagnostic boundary sits immediately above the first disallowed benign score. This excludes the full boundary tie and can yield fewer warnings than the budget. The positive labels are source-reported and retain the phishing-versus-malware provenance limitation.

The two warning budgets refer to the 82,357 URL-Phish v2 registry URLs. The 60,196 source-labeled positives come from corrected LegitPhish. All diagnostic thresholds are retrospective. Differences in source, URL composition, and labeling can inflate apparent separation. The report also checks root/deep and length strata, and compares results against the 62 benign-labeled URLs within corrected LegitPhish.

## Results

| Model | Saved cutoff recall | 82 proxy warnings (0.1%) | 8 proxy warnings (0.01%) | Cross-source ROC AUC |
|---|---:|---:|---:|---:|
| TF-IDF | 60,191 (99.9917%) | 2 (0.0033%) | 0 (0.0000%) | 0.8500 |
| Frozen hybrid | 154 (0.2558%) | 206 (0.3422%) | 31 (0.0515%) | 0.9291 |
| Routed URLBERT | 1,038 (1.7244%) | 49 (0.0814%) | 12 (0.0199%) | 0.8251 |

Each diagnostic used the full warning allowance. All counts refer to source-labeled positives out of 60,196. The hybrid ranks best in the low-warning region on these sources. Routed's saved-cutoff recall lead disappears when warning allowances are equal. None of the three retains substantial recall under either allowance.

**TF-IDF shows both cutoff transfer and ranking problems.** Its saved cutoff warns on 79.71% of the benign proxy. The positive median score is 0.999483 and the proxy-benign median is 0.988514. TF-IDF has some overall separation, but the proxy-benign 99.9th percentile (0.99999725) exceeds the positive 99.9th percentile (0.99996443). Raising the cutoff to stay within either warning budget leaves almost no detections. The hybrid also gains only 52 catches when its saved-cutoff warning count increases from 58 to the 82-warning diagnostic budget.

## Source checks

| Source | Root URLs | HTTPS | Mean URL length |
|---|---:|---:|---:|
| Corrected LegitPhish source-labeled positives | 0.25% | 4.29% | 37.40 |
| URL-Phish v2 benign proxy | 79.04% | 32.27% | 28.25 |

Within deep links under 40 characters (46,104 positives and 10,967 proxy negatives), ROC AUC is 0.873 hybrid, 0.858 TF-IDF, and 0.769 Routed. Route and length composition can contribute to the aggregate results, but separation persists within this coarse stratum. Distinct sources can still differ in hostname, collection, and other URL patterns within any stratum. Their influence cannot be isolated with these labels.

Using the 62 benign-labeled rows from corrected LegitPhish yields ROC AUC of 0.986 hybrid, 0.963 TF-IDF, and 0.962 Routed, compared with 0.929, 0.850, and 0.825 on the larger proxy. The change when substituting negatives shows sensitivity to benign cohort composition. The small within-cohort negative set cannot validate the low-warning tail. None of these analyses establishes performance on an independently labeled future cohort.

## Reproduction

Run in the same project Python environment as Phase B.1.

```powershell
python -m url_explain.phase_b2_score_diagnostics | Set-Content url_explain/reports/phase-b2-score-diagnostics.json -Encoding utf8
```

The study preserves the original cutoffs, including the deployed hybrid at `0.9929373059643841`. Original URLBERT remains pending a saved fitted head. The locked final evaluation remains pending.
