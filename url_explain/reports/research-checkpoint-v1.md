# URL-phishing research checkpoint

**Decision recorded November 20, 2026.** The C.10 HTTP-calibration experiment is suspended, the C.11 feasibility gate is closed as BLOCKED, and the C.12 pilot is closed as NO-GO for full intake. The C.12 pilot verified four archived records and one redirect destination. It covered three of eight structural cells, and the sole sampled registrable domain overlapped the historical manifest. No qualifying pair of independent evaluation cohorts or two committed independent reviewers was established. Existing reports and artifacts are preserved. [C.10 preregistration](phase-c10-preregistration-v1.md) · [C.11 gate](phase-c11-feasibility-v1.md) · [C.12 report](phase-c12-pilot-report-v1.md)

## Detection and false warnings

Each C.9 diagnostic cutoff was derived from the same 36,152 benign calibration URLs at a nominal 0.1% warning budget. The two cohorts below were previously inspected development data. [C.9 results](phase-c9-report-v1.md)

| Model | URL-Phish v2 recall | URL-Phish v2 false warnings | Hannousse v3 recall | Hannousse v3 false warnings |
|---|---:|---:|---:|---:|
| Frozen hostname + path hybrid | 33.13% | 11/89,275 (0.012%) | 5.90% | 1/1,954 (0.051%) |
| Source-diverse URLBERT | 72.03% | 6,538/89,275 (7.323%) | 71.10% | 238/1,954 (12.180%) |
| Source-diverse hybrid | 55.12% | 11,450/89,275 (12.826%) | 66.83% | 340/1,954 (17.400%) |

The frozen hybrid had the fewest false warnings and the strongest overall ROC AUC of the three on both cohorts, 0.9854 and 0.9532 respectively. Its Hannousse recall at the diagnostic cutoff was 5.90%. Source-diverse URLBERT caught the most phishing URLs on both cohorts. Both source-diverse models exceeded the 0.1% warning cap on both cohorts.

At the saved deployment cutoff of 0.9929373059643841, the frozen hybrid recorded 54.57% recall and a 0.066% false-warning rate on URL-Phish v2, and 21.88% recall and a 0.256% false-warning rate on Hannousse v3. The diagnostic operating point therefore supplies no evidence that the deployed cutoff meets the cap on both cohorts. [C.9 machine-readable results](phase-c9-comparison-v1.json)

## Generalization and next decision

The frozen hybrid remains the **provisional architecture leader for low-warning operation**. Source-label confounding, cohort-specific operating-point shifts, and limited benign tail counts on Hannousse constrain the historical comparison. These results leave final generalization unresolved. No eligible partner cohort is currently established, and independent final validation remains unavailable.

The next gate is a metadata-only partner assessment. An eligible response can advance to data-access review under the specification. [Partner eligibility specification](partner-data-eligibility-v1.md)
