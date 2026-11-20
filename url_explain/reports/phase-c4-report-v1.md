# Phase C.4 — Fine-tuned URLBERT

**Decision: URLBERT does not advance.** The candidate's worst-source recall at the nominal 0.1% target was 99.88% versus 88.00% for the hybrid. It exceeded the allowed observed warning rate on both sources. The hybrid also exceeded the warning target after calibration transfer.

## Preflight and training

All four local checkpoint and tokenizer hashes matched the serving manifest. Fit and development rows were verified against Phase C.1 with the same normalization, labels and domain grouping. Seed 42, 512-token cap, full encoder fine-tuning with AdamW at 2e-5, batch size 64, and three epochs were fixed before training. The classifier pools CLS and masked mean representations. The first preflight attempt encountered an unsupported tokenizer method. It was corrected to use the tokenizer's native truncation before fitting. The tokenizer model-load configuration emitted BOS/EOS vocabulary warnings. Training and inference used the actual tokenizer outputs.

| Epoch | Fit log loss | Grouped development log loss | Seconds |
|---|---:|---:|---:|
| 1 | 0.034182 | 0.005072 | 430.5 |
| 2 | 0.001978 | 0.004381 | 428.6 |
| 3 | 0.001444 | 0.004017 | 408.1 |

Epoch 3 was selected by grouped development log loss only. The saved checkpoint reproduced that loss on reload. Preflight and fit took 1289.7 seconds on CPU. Calibration and external comparison took 131.2 seconds. The training record lists dependencies and hashes.

| Cohort | Rows | Truncated at 512 tokens | Maximum original tokens |
|---|---:|---:|---:|
| development | 15,464 | 2 | 571 |
| fit | 145,991 | 11 | 1,063 |
| calibration | 18,076 | 0 | 23 |
| hannousse_v3 | 6,072 | 5 | 1,047 |
| urlphish_v2 | 95,324 | 35 | 743 |

## Common calibration

Both thresholds for the candidate were derived from the same 18,076 benign calibration rows used in Phase C.3. The comparison reused the hybrid's Phase C.3 diagnostic cutoffs and reproduced all hybrid catch and warning counts.

| Nominal target | Calibration warnings per model | URLBERT cutoff | Hybrid diagnostic cutoff |
|---|---:|---:|---:|
| 0.1% | 18 | 0.0117073068 | 0.7601070833 |
| 0.01% | 1 | 0.4326001406 | 0.9113698492 |

## External selection

| Cohort and route | Positives / benign | URLBERT / hybrid AUC | Target | URLBERT caught / warned | Hybrid caught / warned |
|---|---:|---:|---:|---:|---:|
| hannousse_v3, all | 4,118 / 1,954 | 0.908 / 0.953 | 0.1% | 4,113 (99.88%) / 1,928 (98.67%) | 3,624 (88.00%) / 171 (8.75%) |
| hannousse_v3, all | 4,118 / 1,954 | 0.908 / 0.953 | 0.01% | 4,112 (99.85%) / 1,926 (98.57%) | 3,106 (75.42%) / 78 (3.99%) |
| hannousse_v3, root | 856 / 1,777 | 0.880 / 0.951 | 0.1% | 851 (99.42%) / 1,751 (98.54%) | 724 (84.58%) / 142 (7.99%) |
| hannousse_v3, root | 856 / 1,777 | 0.880 / 0.951 | 0.01% | 851 (99.42%) / 1,750 (98.48%) | 610 (71.26%) / 62 (3.49%) |
| hannousse_v3, deep | 3,262 / 177 | 0.934 / 0.932 | 0.1% | 3,262 (100.00%) / 177 (100.00%) | 2,900 (88.90%) / 29 (16.38%) |
| hannousse_v3, deep | 3,262 / 177 | 0.934 / 0.932 | 0.01% | 3,261 (99.97%) / 176 (99.44%) | 2,496 (76.52%) / 16 (9.04%) |
| urlphish_v2, all | 6,049 / 89,275 | 0.851 / 0.985 | 0.1% | 6,043 (99.90%) / 85,147 (95.38%) | 5,709 (94.38%) / 4,564 (5.11%) |
| urlphish_v2, all | 6,049 / 89,275 | 0.851 / 0.985 | 0.01% | 6,036 (99.79%) / 84,571 (94.73%) | 5,338 (88.25%) / 1,558 (1.75%) |
| urlphish_v2, root | 3,194 / 69,814 | 0.829 / 0.992 | 0.1% | 3,188 (99.81%) / 65,744 (94.17%) | 3,051 (95.52%) / 2,743 (3.93%) |
| urlphish_v2, root | 3,194 / 69,814 | 0.829 / 0.992 | 0.01% | 3,181 (99.59%) / 65,676 (94.07%) | 2,871 (89.89%) / 738 (1.06%) |
| urlphish_v2, deep | 2,855 / 19,461 | 0.887 / 0.973 | 0.1% | 2,855 (100.00%) / 19,403 (99.70%) | 2,658 (93.10%) / 1,821 (9.36%) |
| urlphish_v2, deep | 2,855 / 19,461 | 0.887 / 0.973 | 0.01% | 2,855 (100.00%) / 18,895 (97.09%) | 2,467 (86.41%) / 820 (4.21%) |

## Paired differences

The intervals are fixed-cutoff percentile 95% intervals from 1,000 paired domain-cluster bootstrap draws. They do not account for uncertainty from calibration or source shift. The full report JSON includes the root and deep-link intervals.

| Cohort | Target | Recall difference, percentage points | Warning-rate difference, percentage points |
|---|---:|---:|---:|
| hannousse_v3 | 0.1% | [9.66, 14.06] | [88.52, 91.31] |
| hannousse_v3 | 0.01% | [19.88, 28.99] | [93.47, 95.61] |
| urlphish_v2 | 0.1% | [4.95, 6.17] | [90.03, 90.50] |
| urlphish_v2 | 0.01% | [10.66, 12.51] | [92.76, 93.19] |

Hannousse remains inconclusive for 0.01% feasibility under the locked sample-size rule. Both cohorts are development benchmarks. The prospective evaluation was not used and the deployed hybrid cutoff remains `0.9929373059643841`.

Run `python -m url_explain.phase_c4_urlbert` in the Phase C runtime with new output paths or a clean copy. The runner refuses to overwrite the first-run records.
