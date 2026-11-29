# Phase C.3 — CatBoost versus frozen hybrid

**CatBoost does not advance.** Its worst-source recall at the nominal 0.1% calibration target was 97.60% versus 88.00% for the hybrid, but it failed the observed warning constraint on both external sources. The hybrid also exceeded both warning targets after transfer. These external development cohorts remain distinct from prospective final evidence.

## Shared calibration

Both saved artifacts scored the same 18,076 PhiUSIIL negatives. Hybrid diagnostic cutoffs were frozen before selection scoring. CatBoost used its unchanged Phase C.2 cutoffs.

| Target | Allowed and realized warnings per model | CatBoost cutoff | Hybrid diagnostic cutoff |
|---|---:|---:|---:|
| 0.1% | 18 | 0.3423874616 | 0.7601070833 |
| 0.01% | 1 | 0.8617456424 | 0.9113698492 |

## External selection results

Each cell gives the positive catch count, benign warning count, and corresponding rates. ROC AUC is independent of the diagnostic cutoff.

| Cohort / route | Positive / benign rows | CatBoost AUC | Hybrid AUC | Budget | CatBoost recall / warnings | Hybrid recall / warnings |
|---|---:|---:|---:|---|---|---|
| hannousse_v3, all | 4,118 / 1,954 | 0.433 | 0.953 | 0.1% | 4,087 (99.25%) / 1,925 (98.52%) | 3,624 (88.00%) / 171 (8.75%) |
| hannousse_v3, all | 4,118 / 1,954 | 0.433 | 0.953 | 0.01% | 4,085 (99.20%) / 1,925 (98.52%) | 3,106 (75.42%) / 78 (3.99%) |
| hannousse_v3, root | 856 / 1,777 | 0.396 | 0.951 | 0.1% | 825 (96.38%) / 1,748 (98.37%) | 724 (84.58%) / 142 (7.99%) |
| hannousse_v3, root | 856 / 1,777 | 0.396 | 0.951 | 0.01% | 823 (96.14%) / 1,748 (98.37%) | 610 (71.26%) / 62 (3.49%) |
| hannousse_v3, deep | 3,262 / 177 | 0.305 | 0.932 | 0.1% | 3,262 (100.00%) / 177 (100.00%) | 2,900 (88.90%) / 29 (16.38%) |
| hannousse_v3, deep | 3,262 / 177 | 0.305 | 0.932 | 0.01% | 3,262 (100.00%) / 177 (100.00%) | 2,496 (76.52%) / 16 (9.04%) |
| urlphish_v2, all | 6,049 / 89,275 | 0.668 | 0.985 | 0.1% | 5,904 (97.60%) / 83,769 (93.83%) | 5,709 (94.38%) / 4,564 (5.11%) |
| urlphish_v2, all | 6,049 / 89,275 | 0.668 | 0.985 | 0.01% | 5,828 (96.35%) / 83,753 (93.81%) | 5,338 (88.25%) / 1,558 (1.75%) |
| urlphish_v2, root | 3,194 / 69,814 | 0.564 | 0.992 | 0.1% | 3,049 (95.46%) / 64,308 (92.11%) | 3,051 (95.52%) / 2,743 (3.93%) |
| urlphish_v2, root | 3,194 / 69,814 | 0.564 | 0.992 | 0.01% | 2,973 (93.08%) / 64,292 (92.09%) | 2,871 (89.89%) / 738 (1.06%) |
| urlphish_v2, deep | 2,855 / 19,461 | 0.731 | 0.973 | 0.1% | 2,855 (100.00%) / 19,461 (100.00%) | 2,658 (93.10%) / 1,821 (9.36%) |
| urlphish_v2, deep | 2,855 / 19,461 | 0.731 | 0.973 | 0.01% | 2,855 (100.00%) / 19,461 (100.00%) | 2,467 (86.41%) / 820 (4.21%) |

## Paired uncertainty

Percentile 95% intervals for CatBoost minus hybrid use 1,000 paired domain-cluster bootstrap draws, seed 42, with both cutoffs fixed. The JSON includes per-model intervals and root/deep uncertainty. These intervals describe sampling variability within the selected cohorts. They do not account for calibration fitting or source shift.

| Cohort | Budget | Recall difference interval (percentage points) | Warning-rate difference interval (percentage points) |
|---|---|---:|---:|
| hannousse_v3 | 0.1% | [9.10, 13.44] | [88.34, 91.13] |
| hannousse_v3 | 0.01% | [19.31, 28.32] | [93.41, 95.55] |
| urlphish_v2 | 0.1% | [2.51, 3.94] | [88.43, 89.01] |
| urlphish_v2 | 0.01% | [7.10, 9.11] | [91.82, 92.29] |

Hannousse's strict 0.01% feasibility remains inconclusive by the prespecified sample-size rule. CatBoost warned on all benign deep links in both cohorts at both cutoffs. Its lower AUC shows external ranking weakness on these cohorts alongside poor cutoff transfer. The experiment cannot establish the cause of the shift or deployment performance.

## Reproduction

Run `python -m url_explain.phase_c3_comparison` in the Phase C.2 CatBoost and pinned hybrid environment. The runner verifies the model, source, and manifest hashes. It refuses to overwrite the first result. The first result is in `phase-c3-comparison-v1.json`.

No model fitting or candidate retuning occurred. The deployed hybrid cutoff remains `0.9929373059643841`.
