# Phase C.7 — PhreshPhish intake verification

**Decision: INCONCLUSIVE for source-diverse training readiness.** The audit identifies an eligible historical supplement under the publisher's anti-phishing research terms. It represents one published cohort. Upstream channel attribution, a separate contemporary calibration population, and independently labeled final evaluation remain unresolved.

## Identity and integrity

The official PhreshPhish train split is pinned to Hugging Face revision `eca603e0ecd4f698f8d4d226c088659e72681239`, documented as v1.0.1. All 56 train shards were read. The pinned inventory records the publisher's LFS SHA-256 for each shard. The full first shard was independently verified against its publisher hash `9a9c693a95daeddb127c4446df4c5673b3f1a39e457ffe964b9849069bd739fe`. For the remaining 55 shards only selected byte ranges were fetched, so their full-file hashes were recorded from the publisher. Each local URL-only projection was independently hashed. The inventory SHA-256 is `24878701da0c38f1d928171323607aa8b3474c933d9dc43e9afb4ca7fcbb2c0a`.

The published schema and source shard identify the explicit binary labels `benign` and `phish`, mapped to 0 and 1. These are publisher annotations. The paper documents multiple upstream collection channels but the released fields do not identify those channels per row. Collection dates are available at calendar-day resolution. Retained benign dates span 2024-07-31 through 2025-09-08. Retained phishing dates span 2024-07-02 through 2025-09-08. The official card documents CC BY 4.0 and anti-phishing research use. [Dataset card and license](https://huggingface.co/datasets/phreshphish/phreshphish/blob/eca603e0ecd4f698f8d4d226c088659e72681239/README.md) · [Collection methods](https://arxiv.org/html/2507.10854v1)

## Counts and independence

| Disposition | Benign | Phishing |
|---|---:|---:|
| Audited input | 276,729 | 221,526 |
| Invalid or unsupported URL | 4,203 | 453 |
| Exact historical URL | 240 | 13,806 |
| Historical scheme/root-equivalent URL | 1,185 | 270 |
| Additional historical domain overlap | 141,569 | 63,707 |
| Within-train duplicate | 6 | 8,421 |
| **Retained** | **129,526** | **134,869** |
| Retained domain groups per class | 78,129 | 90,260 |

There were no missing sample IDs or collection dates among validly normalized records and no conflicting labels under the tested sample-ID and equivalence keys. The retained set has zero exact URL, equivalent URL, or domain overlap with the checked historical corpus, whole historical URL-Phish archive, and known hybrid domain register. Before filtering, there were 350 exact normalized URLs shared with the dated PhishTank source, 12,334 with the PhishTank/Common Crawl derivative, and 4,180 with URL-Phish v2. These counts are per source and can overlap. The absence of upstream row IDs makes independent channel attribution and complete upstream deduplication unverified. There are 91 shared domain groups between the two retained classes, so future role assignment must group across labels.

| Retained structure | Benign | Phishing |
|---|---:|---:|
| Root | 15,609 | 75,604 |
| Deep | 113,917 | 59,265 |
| HTTP | 1,251 | 22,000 |
| HTTPS | 128,275 | 112,869 |
| Nonempty query | 9 | 8,697 |
| No nonempty query | 129,517 | 126,172 |

PhreshPhish substantially broadens historical benign deep-link coverage. Its nine usable benign URLs with nonempty queries are too few for that stratum. The retained mix supports historical development intake subject to the next split audit. It cannot by itself certify cross-channel diversity, sufficient calibration coverage, or prospective independence.

## Reproduction

Retrieve the official pinned training tree from the Hugging Face dataset API at `/api/datasets/phreshphish/phreshphish/tree/eca603e0ecd4f698f8d4d226c088659e72681239/data` and persist the 56 `data/train-*.parquet` entries in `artifacts/phase-c7/release-train-inventory.json`. This audit used the saved API order. Run `python -m url_explain.phase_c7_project` followed by `python -m url_explain.phase_c7_intake` in the project environment with Requests and PyArrow. The retained manifest uses one-based data row pointers within each shard and contains sample IDs, labels, and dates. Its SHA-256 is `17b0ed7f880bd121a1a0bd3698294d3e349b9cc70a8459490692e6367850496c`.

The publisher test split and prospective evaluation were untouched. No model training or cutoff selection ran. The deployed hybrid remains at 0.9929373059643841.
