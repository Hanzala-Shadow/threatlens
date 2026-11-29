# Phase C.11 feasibility gate

**BLOCKED.** The frozen comparison has no verified calibration supply at the required matched-cell quotas, no two eligible later cohorts, and no confirmed independent review capacity. Intake is conditional on passing those checks.

## Proposed, pinned metadata design

Use CC-MAIN-2026-39, September 4–17, 2026 UTC, as the calibration window. Reserve October 5–18, 2026 UTC, the CC-MAIN-2026-43 observation window, for candidate later development data collected separately from Common Crawl. The later window is a proposed acquisition target. [Common Crawl index registry](https://index.commoncrawl.org/collinfo.json)

The initial publisher roster is NASA and GOV.UK (public institutions), IANA and MDN (documentation), IKEA and Decathlon (retail), and Reuters and BBC (news). These are roster seeds for an archive feasibility sample. The full ownership-verified roster and its quotas require independent review and approval before intake. Treat the roster as a publisher-domain sampling frame, with captures restricted to publisher-owned sites.

Query the pinned index for original URLs, capture time, redirect/status metadata and WARC pointers. Use bounded domain queries for pilot work and estimate Parquet scan separately before considering a bulk metadata query. Retain HTTP observations under their original scheme. Require evidence at capture time, including any redirect chain, and send incomplete cases for exclusion. Never contact live candidate URLs. [Index schema and query documentation](https://commoncrawl.org/url-index)

Reuse the versioned C.8 normalizer and registrable-domain grouping. Deduplicate capture records by normalized URL, retain scheme for arm assignment, and reject intersections with historical inputs by normalized URL, scheme/root-equivalent URL, and domain. Check cross-role intersections before allocating domain groups. Sort by capture-window, sector, route, query-presence and C.10 length bin. Within each eligible bin use deterministic SHA-256 ranking of seed 42 and canonical URL, preferring same-domain pairs. Record stable roster, count and assignment manifests before scores are read. Reject cells that cannot meet the frozen largest-remainder quota.

## Supply and review

One exact-domain index request for IANA returned HTTP 200 and 1,842 metadata bytes. Four filtered exact-domain probes returned two HTTP 503s, one 404, and one timeout. A retry of the IANA query timed out before a WARC byte-range request could be made. The index documents archive byte offsets and record lengths. This run established limited index access and did not verify archive retrieval or any candidate label. A 404 or timeout on a bounded exact lookup says little about sector-wide URL supply.

The overlap-adjusted eligible count is therefore unknown. Feasibility requires at least 10,846 HTTP and 35,997 HTTPS after review, with enough replacements in each joint bin. For planning, a 50–80% overall survival rate would require roughly 13,600–21,700 candidate HTTP URLs alone. Cell-specific yields may be substantially lower. The historical calibration pool contained 155 HTTP URLs and one query-bearing URL in 36,152 rows, which demonstrates the size of the gap in existing data and does not estimate Common Crawl yield.

| Requirement | Frozen minimum or current evidence |
|---|---|
| Calibration rows | 36,152 per arm |
| Distinct calibration URLs | At least 46,843, including 10,846 HTTP and 35,997 HTTPS before exclusions and review losses |
| Required exchanges | 10,691 HTTP-for-HTTPS swaps in matched cells, with 3,615 query-bearing deep links in each arm |
| Later development cohorts | At least 20,000 benign URLs total from benign domain minima alone, plus positive rows |
| Confirmed reviewers | Zero documented commitments. The protocol requires two independent score-blind reviewers for calibration. |

Even at 100% eligibility, at least 46,843 calibration URLs need two reviews. At 3–5 minutes per reviewer per candidate, that is 4,684–7,807 reviewer-hours before adjudication and later evaluation. Applying the same planning allowance to the lower bound of 66,843 calibration and evaluation negatives gives 6,684–11,141 hours. Positive labels, archive lookup failures, disagreements, and management are additional. At an assumed 50–80% yield, the negative intake alone would need about 84,000–134,000 candidates. At an illustrative 30–150 KiB of compressed records per candidate that is about 2.4–19.2 GiB of archive transfer before index scans and redirect follow-ups. Budget about 5–40 GiB of working storage if keeping compressed archives and a comparable workspace allowance. These are planning scenarios. Redirects, domain overlap, or sparse HTTP cells may dominate both costs.

## Later cohort gate

| Candidate acquisition channel | Required evidence and current gap |
|---|---|
| Consented browser navigation events | Obtain independently adjudicated phishing and benign labels from the same event population, then verify 10,000 benign domains after exclusions. The prior local pilot does not supply those counts or an authorized feed at this scale. |
| Separately operated institutional URL submissions and abuse-triage queue | Obtain independently adjudicated benign and phishing submissions from the pinned October window, explicit data access, and 10,000 benign domains after exclusions. No operator agreement, export, or qualifying counts have been established. |

These are distinct candidate channels. Neither is an established cohort. Require documented upstream collection and check cross-cohort URL, domain and feed overlap. Published URL-Phish v2 and Hannousse v3 were inspected previously. The official PhreshPhish test partition remains sealed. Verified-positive feeds supply no independently adjudicated benign cohort by themselves.

## Decision

Stop before intake. Unblock with a bounded metadata histogram and overlap estimate for every frozen cell, two documented later mixed-label cohorts with qualifying domain counts and label provenance, and written commitments from two independent reviewers with an approved time and storage budget. If these cannot be secured, preregister a separate staged study with a small archive-review yield audit and explicit feasibility endpoints before designing any calibration comparison. The frozen C.10 preregistration remains the governing record.

C.10 SHA-256 before and after the gate was `3913102bcf0e331a0219ac517677eccdc08c4bd24beab9a55822146538eac233`. No bulk collection, scoring, threshold selection, or model changes were performed.
