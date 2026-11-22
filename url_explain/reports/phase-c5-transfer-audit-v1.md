# Phase C.5 — Read-only transfer-failure audit

**Conclusion.** The audit found no label inversion, preprocessing mismatch, or positive-score extraction error along the verified paths. The benign score distribution shifts sharply across cohorts, even within short root URLs. The data support a transfer failure on these benchmarks. They do not identify which collection or structural differences caused the shift.

## Pipeline checks

- Verified the Phase C.1 manifest identity across the CatBoost, hybrid comparison, and fine-tuned URLBERT records. Rebuilt the evaluation rows from checksum-verified source files and checked normalized URL, domain-group, and label pointers.
- Traced PhiUSIIL through the archived reverse native mapping to the standardized split labels. URL-Phish maps 0 to benign and 1 to phishing. Hannousse maps legitimate to 0 and phishing to 1. The scorer uses class 1 from both probability heads and sigmoid of the class-1 training logit for fine-tuned URLBERT.
- Verified saved candidate artifact hashes and all four pretrained weights, model configuration, and tokenizer hashes against the checkpoint records. The audit reused the same URL normalizer and the same 512-token classifier inference path.
- Reproduced both stored calibration warning counts and every external aggregate catch and warning count for all three models at both diagnostic cutoffs. These checks cover the verified benchmark path and do not certify each dataset's ground truth.

## Score distributions

Median benign score with the same saved model in each column:

| Model | PhiUSIIL calibration | URL-Phish v2 | Hannousse v3 |
|---|---:|---:|---:|
| CatBoost | 0.001370 | 0.999968 | 0.999981 |
| Fine-tuned URLBERT | 0.000289 | 0.999770 | 0.999595 |
| Frozen hybrid | 0.023633 | 0.064982 | 0.116291 |

Fine-tuned URLBERT's positive medians stayed between 0.999818 and 0.999824. The benign scores moved sharply toward that range externally. It still ranked some positives above negatives, with external AUC 0.851 and 0.908. CatBoost's external AUC fell to 0.668 and 0.433. The hybrid ranked better (0.985 and 0.953), yet its warning cutoff also missed the external constraint.

## Structure and source

- 17,827 of 18,076 PhiUSIIL calibration negatives were root URLs under 40 characters. All 18,076 used HTTPS and had no query. There were no calibration negatives in the short deep-link cell, versus 12,106 in URL-Phish and 108 in Hannousse.
- Within the short-root benign cell, fine-tuned URLBERT warned on 13/17,827 in PhiUSIIL, 64,745/68,758 in URL-Phish, and 1,699/1,724 in Hannousse at the nominal 0.1% calibration point. CatBoost warned on 5/17,827, 63,317/68,758, and 1,696/1,724. Broad root/deep and length composition alone cannot explain the transfer failure. Scheme, host, path content, collection channel, or annotation differences may still contribute within those cells.
- The JSON includes counts and positive and benign p10, p50, p90 and p99, plus AUC where both classes are present. It covers root/deep, length within route, query presence, and scheme. These are descriptive strata. Source identity and several structural properties remain confounded.

## Data required for a preregistered follow-up

Collect independently labeled examples from multiple collection channels and time windows, with both positive and benign examples per source wherever possible. Include contemporary, verified benign deep links and benign root URLs, HTTP and HTTPS, and query-bearing and query-free URLs. Sample benign links that resemble phishing in observable structure. Verify positives with time-stamped phishing evidence and retain malware-only and uncertain labels separately. Capture observation date, collection channel, domain, and review evidence for deduplication and audit.

Use a grouped, source-separated design to compare the same architecture trained with and without source diversity at comparable training volume. Reserve independent calibration data spanning the intended mix of benign sources. Power rare-warning estimates by benign domain counts and tail events, with source-specific reporting. Keep previously inspected URL-Phish v2 and Hannousse in development diagnostics and reserve later independently labeled, domain-disjoint data for final evaluation.

Reproduce with python -m url_explain.phase_c5_audit in the Phase C runtime. The runner refuses to overwrite the first result. No fitted artifacts or cutoffs were modified. The deployed hybrid cutoff is 0.9929373059643841.
