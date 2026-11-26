# Phase C.9 results

**The hybrid mixture does not advance.** Source diversity raised hybrid worst-source recall from 3.59% to 55.12%, but its realized false-warning rates were 12.83% and 17.40%, above the 0.1% cap. It also fell short of the URLBERT mixture's 71.10% worst-source recall. None of the four candidates met the primary warning cap on both cohorts. The frozen hybrid met the cap on both at its diagnostic calibration cutoff and had the strongest overall ROC AUC.

## Historical development cohorts

Normalized partial AUC is raw partial ROC area divided by the FPR range. Each threshold was set on the shared 36,152 benign calibration rows. The URLBERT thresholds reproduced the C.8 values exactly.

| Cohort | Model | Budget | Recall | False warnings | ROC AUC | Normalized partial AUC |
|---|---|---:|---:|---:|---:|---:|
| hannousse_v3 | Hybrid control | 0.1% | 22.32% | 20/1,954 (1.024%) | 0.8212 | 0.01471 |
| hannousse_v3 | Hybrid control | 0.01% | 0.00% | 0/1,954 (0.000%) | 0.8212 | 0.00147 |
| hannousse_v3 | Hybrid mixture | 0.1% | 66.83% | 340/1,954 (17.400%) | 0.8421 | 0.02706 |
| hannousse_v3 | Hybrid mixture | 0.01% | 23.99% | 34/1,954 (1.740%) | 0.8421 | 0.00121 |
| hannousse_v3 | URLBERT control | 0.1% | 9.66% | 1/1,954 (0.051%) | 0.8754 | 0.10092 |
| hannousse_v3 | URLBERT control | 0.01% | 2.28% | 0/1,954 (0.000%) | 0.8754 | 0.09400 |
| hannousse_v3 | URLBERT mixture | 0.1% | 71.10% | 238/1,954 (12.180%) | 0.8871 | 0.03705 |
| hannousse_v3 | URLBERT mixture | 0.01% | 24.87% | 31/1,954 (1.586%) | 0.8871 | 0.02283 |
| hannousse_v3 | Frozen hybrid reference | 0.1% | 5.90% | 1/1,954 (0.051%) | 0.9532 | 0.08520 |
| hannousse_v3 | Frozen hybrid reference | 0.01% | 1.60% | 0/1,954 (0.000%) | 0.9532 | 0.04347 |
| urlphish_v2 | Hybrid control | 0.1% | 3.59% | 6,884/89,275 (7.711%) | 0.4775 | 0.00019 |
| urlphish_v2 | Hybrid control | 0.01% | 0.00% | 0/89,275 (0.000%) | 0.4775 | 0.00002 |
| urlphish_v2 | Hybrid mixture | 0.1% | 55.12% | 11,450/89,275 (12.826%) | 0.7966 | 0.11203 |
| urlphish_v2 | Hybrid mixture | 0.01% | 20.73% | 1,001/89,275 (1.121%) | 0.7966 | 0.05265 |
| urlphish_v2 | URLBERT control | 0.1% | 9.03% | 209/89,275 (0.234%) | 0.8399 | 0.03869 |
| urlphish_v2 | URLBERT control | 0.01% | 1.59% | 6/89,275 (0.007%) | 0.8399 | 0.01333 |
| urlphish_v2 | URLBERT mixture | 0.1% | 72.03% | 6,538/89,275 (7.323%) | 0.9057 | 0.08746 |
| urlphish_v2 | URLBERT mixture | 0.01% | 44.16% | 1,159/89,275 (1.298%) | 0.9057 | 0.03098 |
| urlphish_v2 | Frozen hybrid reference | 0.1% | 33.13% | 11/89,275 (0.012%) | 0.9854 | 0.47957 |
| urlphish_v2 | Frozen hybrid reference | 0.01% | 18.68% | 2/89,275 (0.002%) | 0.9854 | 0.25454 |

At the 0.1% calibration operating point, the hybrid diversity recall gains had paired 95% domain-bootstrap intervals of **50.01 to 53.05 percentage points** on URL-Phish and **38.82 to 52.29 points** on Hannousse. The hybrid mixture's normalized partial AUC at 0.1% FPR exceeded the URLBERT mixture on URL-Phish (0.1120 vs. 0.0875) but was lower on Hannousse (0.0271 vs. 0.0370). These ranking metrics are independent of the calibrated thresholds. All 1,000 paired draws were valid for each cohort and route stratum. The JSON includes raw areas, all paired intervals, root/deep diagnostics, and the frozen saved-cutoff metrics.

Hannousse's 0.01% feasibility assessment is inconclusive under the preregistered benign sample minimum. A zero-warning bootstrap interval can be degenerate because observed domains contain no warning events. Intervals hold the fitted models and calibration fixed.

Both 100,000-row hybrid arms used uniform weights, frozen encoder features with the 512-token limit, and hostname/path lexical features from the complete normalized URLs. C.8 checkpoints and first-run results were preserved. The checkpoint loader repeated the existing BOS/EOS configuration warnings and completed normally. URL-Phish v2 and Hannousse remain previously inspected development cohorts. The untouched final evaluation was not accessed. The deployed hybrid cutoff is 0.9929373059643841.
