# Phase C.8 — Readiness decision

**Split verification passed. Fitting is blocked by the preregistered original-shard integrity gate.**

| Assignment | Benign | Phishing | Total |
|---|---:|---:|---:|
| PhiUSIIL-only control | 50,000 | 50,000 | 100,000 |
| PhiUSIIL + PhreshPhish mixture | 50,000 | 50,000 | 100,000 |
| Shared development | 15,133 | 12,331 | 27,464 |
| Shared calibration | 36,152 | 0 | 36,152 |
| Historical URL-Phish v2 selection | 89,275 | 6,049 | 95,324 |
| Historical Hannousse v3 selection | 1,954 | 4,118 | 6,072 |

The training arms intentionally share 25,000 PhiUSIIL rows per class. The mixture replaces the other 25,000 per class with PhreshPhish. All ten role-pair intersections among the fit union, development, calibration and two external cohorts are zero by domain, normalized URL and scheme/root-equivalent URL. Domain-level allocation was performed across labels before sampling.

The shared calibration set contains 18,076 negatives from each publisher across 30,331 domain groups. It includes 15,804 benign deep links, 155 HTTP URLs, and one benign URL with a nonempty query. The sample supports the preregistered pooled 0.1% allowance of 36 warnings. The secondary 0.01% target allows three warnings and remains sparse. Hannousse remains inconclusive at 0.01%. This calibration set provides very limited evidence for query-bearing benign URLs.

The split CSV SHA-256 is `9d4429e4ac4e3d550c2ae699bcab0aa98f3c79a99adff75d5d066349521eef8a`. The preregistration SHA-256 is `bc81c0a3ef4df0132d199f4d954457fc62e5131dc786b1c10a3fc3f34059491d`.

## Original shard integrity

All 56 local URL-only projections matched the Phase C.7 hashes. Full original SHA-256 was independently confirmed for train-000 and train-001. Row-for-row parity against the authenticated original was verified for train-000. The train-001 full-file check streamed bytes without retaining the original, so its projection parity remains pending. The per-shard record documents all 56 states.

Automatic approval review rejected bulk download and hashing of the remaining original training shards because of the approximately 27 GB transfer and temporary staging cost. Completing original-to-projection parity requires authorized local copies or an approved verification environment. The offline verifier accepts originals in `artifacts/phase-c7` and checks SHA-256, byte length, and projected-column equality.

## Reproduction

In the Phase C runtime, run `python -m url_explain.phase_c8_splits` against the pinned Phase C.1 and Phase C.7 inputs. Run `python -m url_explain.phase_c8_verify_shards` for read-only verification of available local original shards. The official PhreshPhish test partition and prospective final evaluation were untouched. No models were fitted. The deployed hybrid cutoff remains 0.9929373059643841.
