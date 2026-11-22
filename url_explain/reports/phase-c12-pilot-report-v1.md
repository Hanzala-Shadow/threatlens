# Phase C.12 Common Crawl pilot

**Recommendation: NO-GO for full-scale C.10 intake. Suspend the experiment.** No qualifying pair of later, independently labeled evaluation cohorts and no two committed independent reviewers were established. Archive retrieval and review yield are reported separately below.

## Archive and overlap evidence

The pilot used the September 2026 CC-MAIN-2026-39 crawl and eight fixed publisher probes. One publisher returned usable metadata. Its 64 KiB response contained 136 complete index records. The other requests returned one 404, two 502s, three 503s, and one 504. [Common Crawl URL Index](https://commoncrawl.org/url-index)

| Selected cell | Result |
|---|---|
| HTTPS deep, no query | 2 archived bodies |
| HTTPS root, no query | 1 archived body |
| HTTP root, no query | 1 archived redirect with Location |

All four selected records passed the byte-range, gzip, WARC and archived HTTP checks. An exact-key lookup for the redirect destination returned a retrievable archived body in the same crawl. This verifies one redirect hop and destination evidence. The primary sample covered **3/8 cells**, with no query-bearing records or HTTP deep links. It fell short of the preregistered eight-record and eight-cell requirements despite 4/4 retrieval success conditional on selection. No captures were adjudicated as benign.

Against the 315,012-row C.8 manifest, the sample had **0/4 exact normalized URL overlaps and 1/1 registrable-domain overlaps**. Domain exclusion would remove all four primary records. The small, single-publisher sample gives no population overlap estimate. Scheme/root-equivalent overlap and historical sources outside this manifest were not tested.

Total response-body transfer was **242,171 bytes** over **71.36 seconds**, including 69,632 index bytes and 172,539 archive bytes across five records. No capture bodies were retained. The 250 MB cap was respected. The [aggregate evidence](phase-c12-pilot-evidence-v1.json) records each publisher response and structural cell. C.10 and C.11 protocol hashes matched pre-run values. The sealed final evaluation was not accessed, and no scoring, fitting or threshold changes were performed.

## Review and sampling budget

Observed post-domain-exclusion yield was 0/4, so there is no defensible pilot-based acquisition forecast. A conditional planning range of 50–80% usable yield would require approximately 58,600–93,700 calibration candidates for 46,843 accepted URLs. At the observed mean of approximately 34.5 kB per archive record, one fetch per candidate would imply 2.0–3.2 GB of archive payload, excluding index scans, retries and redirects. Neither that small-sample mean nor the assumed yield is validated across sectors or cells.

With two independent reviewers at an assumed 3–5 minutes each, reviewing every candidate in that scenario would take about **5,900–15,600 reviewer-hours** for calibration alone. Perfect yield still requires about 4,684–7,807 hours. Evaluation labeling, disagreements and administration add to this total. No reviewer committed time and no review durations were measured in this technical pilot.

## Existing evaluation data

| Candidate | Verified acquisition evidence and domain-count implication |
|---|---|
| PhishBD_2026 v2 | CC BY 4.0. The publisher reports 39,350 legitimate URLs, including Tranco, ISCX and Majestic Million inputs, and a hand-compiled regional list of 260 websites. The positive class mixes four unnamed feeds and financial-institution incidents. The manual regional list supports at most 260 independently sourced domain groups, before exclusions, on the disclosed evidence. The publisher gives no verified post-exclusion benign domain count or per-row acquisition window. |
| PhiLegit-100K | The 50,000 legitimate rows are a remix of PhiUSIIL and LegitPhish. Those inputs have already been examined in this project. A new release date does not establish a new acquisition window. |
| PhishStorm | The publisher reports 48,009 legitimate URLs and says the field called domain contains a URL. A benign registrable-domain total is unavailable from these metadata, and the dataset predates the frozen calibration window. |
| URL-Phish v2 and Hannousse v3 | Previously inspected development cohorts. URL-Phish v2 uses ROR-sourced negatives and PhishTank positives. Hannousse v3 has 5,715 legitimate rows before exclusions, which caps its possible benign domain groups below 10,000. |

No row or domain count was inferred from a file name or from a ranking-list entry. The rights statement on PhishBD covers its published release. It does not resolve the lineage or independent adjudication of every input. [PhishBD v2](https://data.mendeley.com/datasets/8d6zsfwc7z/2) · [PhiLegit-100K](https://data.mendeley.com/datasets/726pyz4j53/1) · [PhishStorm](https://research.aalto.fi/en/datasets/phishstorm-phishing-legitimate-url-dataset/) · [URL-Phish v2](https://data.mendeley.com/datasets/65z9twcx3r/2) · [Hannousse v3](https://data.mendeley.com/datasets/c2gw7fy2j4/3)

## Practical next research action

Close C.10 as suspended. If an independent evaluation partner becomes available, ask for a provenance and aggregate domain-count manifest before requesting any URLs. In the meantime, document the HTTP-associated warning concentration as a retrospective finding and keep the next research question focused on whether it replicates in a genuinely independent, rights-cleared cohort.
