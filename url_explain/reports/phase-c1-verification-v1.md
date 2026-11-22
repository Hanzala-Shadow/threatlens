# Phase C.1 manifest verification, v1

**PASS for CatBoost training and the primary 0.1% comparison.** The 0.01% feasibility result is **INCONCLUSIVE** for Hannousse.

The audited input hashes verified, including the frozen protocol, PhiUSIIL splits, URL-Phish archive, Hannousse CSV, corrected LegitPhish archive, and hybrid development and LUDA exclusion files. Known published label mappings were applied and additional cross-input conflicts were removed. Exact file hashes, builder hash, base Git revision, and all pairwise checks are in the verification JSON.

| Role | Retained source | Benign | Positive | Domains |
|---|---|---:|---:|---:|
| calibration | phiusiil_validation | 18,076 | 11,422 | 26,980 |
| development | phiusiil_train | 9,133 | 6,331 | 13,484 |
| fit | phiusiil_train | 82,392 | 63,599 | 123,328 |
| hannousse_v3 | hannousse_v3 | 1,954 | 4,118 | 4,533 |
| internal_test | phiusiil_test | 18,101 | 11,517 | 26,990 |
| urlphish_v2 | urlphish_v2 | 89,275 | 6,049 | 87,562 |

All 15 pairwise intersections among the six manifest roles are zero for domain groups, normalized URLs, and scheme/root-equivalent URL keys. All calibration and selection checks against the known historical hybrid domain register, including LUDA, are zero after exclusions. The hybrid register contains 66,952 reserved domains. The 60,258 corrected LegitPhish URLs remain a separate sensitivity cohort reserved from the experiment.

| Calibration budget | Benign calibration rows | Allowed warnings | URL-Phish v2 | Hannousse |
|---|---:|---:|---|---|
| 0.1% | 18,076 | 18 | evaluable | evaluable |
| 0.01% | 18,076 | 1 | evaluable | unresolved |

The strict calibration point uses an allowance of one warning and is sparse. Hannousse retains 1,954 benign rows, which cannot resolve feasibility at 0.01%. Both external selection cohorts are previously inspected development benchmarks. Prospective independently labeled final evaluation remains pending.

## Provenance and exclusions

PhiUSIIL, URL-Phish v2, and Hannousse v3 have publisher-documented CC BY 4.0 terms. The exact archived ebbu2017, PhishStorm, and PhishTank/Common Crawl derivatives were excluded because their research-use terms were not verified. Their hashes and archived label summaries verified. Excluding these auxiliaries leaves a PhiUSIIL-only fit and calibration pool. URL-Phish v2 and Hannousse remain source-labeled proxies. [PhiUSIIL](https://archive-beta.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bdataset) · [URL-Phish v2](https://data.mendeley.com/datasets/65z9twcx3r/2) · [Hannousse v3](https://data.mendeley.com/datasets/c2gw7fy2j4/3)

| First exclusion reason | Benign rows | Positive rows |
|---|---:|---:|
| equivalent_duplicate | 1,443 | 2,334 |
| higher_priority_role_overlap | 4,811 | 365 |
| historical_hybrid_domain | 12,745 | 16,719 |
| invalid | 5 | 31 |
| label_conflict | 54 | 53 |
| legitphish_reservation | 9 | 2 |
| official_phiusiil_reservation | 2,567 | 61 |
| provenance | 135,862 | 127,412 |

Exclusions are counted once per row under the first applicable reason. Exact source-by-label exclusion counts are in the JSON. The row manifest uses 1-based data row pointers and URL/domain hashes, with no raw URLs.

Run from the repository root in the Phase B.1 Python environment.

```powershell
python -m url_explain.phase_c1_manifest | Set-Content url_explain/reports/phase-c1-verification-v1.json -Encoding utf8
```

The deployed hybrid remains the reference at `0.9929373059643841`.
