# Phase C.10 cross-dataset false-warning diagnostic

The frozen C.9 cutoffs were derived only from the 36,152 shared benign calibration rows. URL-Phish v2 and Hannousse v3 are previously inspected development cohorts. No model was fitted and no cutoff was selected using those cohorts.

## Warning transfer at the nominal 0.1% calibration budget

| Frozen score function | URL-Phish v2 | Hannousse v3 |
|---|---:|---:|
| Hybrid control | 6,884/89,275 (7.711%) | 20/1,954 (1.024%) |
| Hybrid mixture | 11,450/89,275 (12.826%) | 340/1,954 (17.400%) |
| URLBERT control | 209/89,275 (0.234%) | 1/1,954 (0.051%) |
| URLBERT mixture | 6,538/89,275 (7.323%) | 238/1,954 (12.180%) |
| Frozen hybrid reference | 11/89,275 (0.012%) | 1/1,954 (0.051%) |

The reference row uses its C.9 diagnostic cutoff. The deployment cutoff is 0.9929373059643841.

## Reproduction

Run `url_explain.phase_c10_diagnose` from the repository root in the pinned Phase C.9 Python environment. The replay regenerates the frozen split in temporary storage, verifies integrity receipts and model hashes, then checks positive catches and benign warnings against the first C.9 report at both budgets. Structural bins use the normalized inputs seen by the models. Query-field counts use ampersand-delimited components. The aggregate evidence includes no raw URLs or query values.

## Where benign warnings concentrate

| Benign cohort | Deep links | HTTP URLs | URLs with query strings | Hybrid mixture HTTP warnings | Hybrid mixture HTTPS warnings |
|---|---:|---:|---:|---:|---:|
| PhiUSIIL calibration | 0 | 0 | 0 | 0/0 | 0/18,076 |
| PhreshPhish calibration | 15,804 | 155 | 1 | 26/155 | 10/17,921 |
| URL-Phish v2 | 19,461 | 59,630 | 1,680 | 11,435/59,630 (19.18%) | 15/29,645 (0.051%) |
| Hannousse v3 | 177 | 887 | 32 | 332/887 (37.43%) | 8/1,067 (0.750%) |

All five score functions used their entire 36-warning allowance on PhreshPhish at the nominal 0.1% point. Benign HTTP was only 155/36,152 in pooled calibration. It accounted for 11,767/11,790 external mixture warnings (99.80%) and all 6,904 external control warnings. Within short, query-free HTTPS roots, the mixture warned on 0/17,827 PhiUSIIL rows, 3/2,130 PhreshPhish rows, 5/23,774 URL-Phish rows, and 1/937 Hannousse rows. Scheme coverage and the change in rates among HTTP rows both matter. These observational results cannot establish whether scheme tokens, correlated hostname/path patterns, or collection and labeling differences caused the shift.

Warnings also occur on deep links and query URLs. On URL-Phish the mixture warned on 1,860/19,461 deep links and 9,590/69,814 roots. It warned on 778/1,680 query URLs and 10,672/87,595 query-free URLs. Query underrepresentation is real, but the observed warning volume is dominated by query-free URLs. The full aggregate JSON contains domain counts and breakdowns by scheme, route, query count, total URL length, hostname length, path length, publisher, and joint structure for all five models at both budgets.

## Saturation

The hybrid control's 0.1% cutoff was 0.9999999999999992. At the 0.01% budget, the inclusive C.9 tie rule yielded 1.0000000000000002. Scores in [0, 1] cannot meet that cutoff, so both external cohorts had zero warnings and zero catches. Zero warnings here provides no evidence of useful low-FPR detection. Exactly 1.0 occurred for 24 PhreshPhish calibration negatives, no PhiUSIIL calibration negatives, 5,126 URL-Phish negatives, and 10 Hannousse negatives. Within one millionth of 1.0 were 5,690, 0, 61,959, and 981 respectively. The hybrid mixture's benign median rose from about 0.003–0.005 across the calibration publishers to 0.900 on URL-Phish and 0.429 on Hannousse, though its scores rarely reached that saturation band. The hybrid mixture still warned on 1,001 URL-Phish v2 and 34 Hannousse v3 benign rows at its own 0.01% cutoff.

## Provenance and next experiment

The calibration split has 18,076 negatives per publisher. PhiUSIIL supplies a published legitimate/phishing label. PhreshPhish also provides collection dates, but its released row schema carries no upstream acquisition-channel field. Treat the two publisher labels as the finest verified calibration provenance and avoid claiming independent upstream channels. [PhiUSIIL card](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) · [PhreshPhish card](https://huggingface.co/datasets/phreshphish/phreshphish)

URL-Phish v2's publisher documents different acquisition channels by class, with Research Organization Registry provenance for benign URLs and PhishTank for phishing. Source effects therefore remain plausible even after stratifying on URL shape. [Publisher dataset card](https://data.mendeley.com/datasets/65z9twcx3r/2)

Hannousse v3 documents a May 2020 acquisition period. The C.8 evaluation manifest carries the cohort identifier for its retained rows. Within-cohort collection-channel effects cannot be estimated from that identifier. [Hannousse publisher card](https://data.mendeley.com/datasets/c2gw7fy2j4/3)

Use the Common Crawl URL Index to build an independently reviewed benign pool with real deep paths and query strings. The index provides archived URL and capture provenance. Eligibility requires publisher verification and independent review of page purpose and redirects at capture time. Coverage, labeling effort, and overlap are intake checks. [Common Crawl URL Index](https://commoncrawl.org/url-index)

The single preregistered follow-up tests how increasing benign HTTP coverage affects calibration for the saved C.9 hybrid mixture. It holds sample size and structural totals, including query-bearing deep-link coverage, fixed across arms. [Follow-up preregistration](phase-c10-preregistration-v1.md)
