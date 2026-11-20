# Phase A.3 — PhiUSIIL split integrity and corrected LegitPhish development cohort

## Correction to Phase A.2

The reported 34,507 groups are the sum of three **LegitPhish-to-PhiUSIIL** intersections. They are not overlaps among the PhiUSIIL splits themselves.

| PhiUSIIL pair | Shared domain groups | Shared normalized URLs | Shared scheme/root-equivalent URL keys |
|---|---:|---:|---:|
| Train and validation | 0 | 0 | 0 |
| Train and test | 0 | 0 | 0 |
| Validation and test | 0 | 0 | 0 |

The rerun recomputed URL normalization and domain groups from the split files using the repository's pinned grouping rules. It also checked each file's hash, class counts, and domain counts against the manifest. The published 99.61% F1 remains an internal PhiUSIIL result on held-out domain groups under those rules. External performance still requires independent data.

## Corrected development cohort

`legitphish-domain-excluded-dev-v1.json` records a reproducible cohort derived from the 95,013 historical LegitPhish rows. It preserves the historical benchmark's original exclusions and additionally removes overlap with **all three** PhiUSIIL splits by domain, exact normalized URL, or scheme/root-equivalent key. It applies the Phase A.2 conflict exclusions to remaining rows and verifies disjointness afterward. The companion Python module returns the rows in memory for later scoring. The manifest fingerprints those rows and records exclusions by reported class. The overlap filter removed 34,755 rows (34,651 reported benign and 104 reported phishing). The conflict fingerprints removed zero additional rows. The remaining 60,258 URLs span 25,716 domain groups, with 60,196 reported phishing and only 62 reported benign. One additional false warning moves the URL-level false-warning rate by about 1.61 percentage points, so this cohort cannot resolve a 1% warning budget with useful precision. Use it for source-labeled recall diagnostics pending stronger labels and an adequate benign sample. No architecture was scored.

## Threat labels

| Category | Treatment |
|---|---|
| Phishing | Require evidence of phishing, such as documented impersonation or deceptive collection of credentials. |
| Malware distribution | Use a separate category where upstream evidence identifies malware delivery. Leave it out of primary phishing-versus-benign metrics. |
| Benign | Preserve source labels for development. Require independent verification for locked evaluation. |
| Unresolved | Treat retained LegitPhish positives as source-reported phishing with unresolved row-level provenance. Keep ambiguous and conflicting cases out of verified phishing metrics. |

The available LegitPhish archive does not establish which rows came from URLhaus or supply enough evidence to assign malware-only labels safely.

## Locked evaluation

Start a new observation window after development choices freeze. Use independently reviewed phishing and benign URLs from the same period, ideally sampled from the same authorized observation stream. If a verified phishing feed supplements positives, record its origin and report source-specific results separately. Preserve root/deep composition and observation channel for both classes. Reviewers should label without model scores and record evidence and time of observation. Exclude prior development domains and duplicates before locking the data, then freeze hashes, sampling probabilities, label rules, and cutoffs. Access to representative first-party data and a later independently labeled batch remain pending.

## Reproduce

Run from the repository root in the project Python environment.

```powershell
python -m url_explain.phase_a3_split_integrity | Set-Content url_explain/reports/legitphish-domain-excluded-dev-v1.json -Encoding utf8
```
