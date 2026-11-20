# ThreatLens Phase A.2 dataset integrity

## Retained LegitPhish overlap

Reconstructed 95,013 URLs across 60,223 domain groups using the pinned archive, validated historical development-domain register, and validated Akamai LUDA augmentation. Both population counts match the saved benchmark.

| Separate PhiUSIIL split | Shared exact URLs | Exact label disagreements | Shared equivalent keys | Shared domain groups |
|---|---:|---:|---:|---:|
| Train | 24,646 | 0 | 24,648 | 24,564 |
| Validation | 5,025 | 0 | 5,025 | 4,999 |
| Test | 4,961 | 0 | 4,962 | 4,944 |
| Total | 34,632 | 0 | 34,635 | 34,507 |

Across the shared keys there are 11 disagreeing scheme/root-equivalent PhiUSIIL key-label pairs. The existing exclusion applies to the benchmark's own development register and LUDA augmentation. The separate PhiUSIIL partitions were outside that reservation. Any model or head fitted on the PhiUSIIL training split needs a stricter development comparison that excludes those domains. These counts alone do not establish leakage for models fitted on the benchmark's own train split or exposure during encoder pretraining.

## Label conflicts and disposition

The 43 PhiUSIIL conflicts occur after HTTP/HTTPS and empty/slash equivalence. There are 24 train, 10 validation, and 9 test conflict keys. Exact identity and label ground truth must be considered separately because variants can serve different content.

Of 55 exact conflicting keys in the pooled corpus, 54 pair Akamai LUDA benign labels with phishing labels from ebbu2017, Hannousse, or both. The final key pairs a Public APIs benign label with dated PhishTank and PhishTank/Common Crawl phishing labels. This establishes disagreement among sources. Whether individual labels were wrong, stale, or collected in a different context remains unresolved.

The JSON includes exclusion fingerprints for both key spaces. Treat all unresolved keys as ineligible for future training and evaluation until adjudicated. Apply the fingerprints at Phase B candidate construction and log removal counts. Historical files and scores were retained.

## Provenance and final evaluation

| Source | Publisher evidence | Open question |
|---|---|---|
| LegitPhish v2 | Published 22 May 2025 under CC BY 4.0. The authors describe manual review and list URLhaus among the sources. [Publisher](https://data.mendeley.com/datasets/hx4m73v2sf/2) | Collection windows and row-level upstream attribution. |
| URL-Phish v2 | Published 9 March 2026 under CC BY 4.0. Reported PhishTank positive window is November 2024 through September 2025. Benign labels use registry sources. [Publisher](https://data.mendeley.com/datasets/65z9twcx3r/2) | Exact benign observation dates and independently verified benign labels. |
| Hannousse v3 | Published 25 June 2021 under CC BY 4.0. Dataset constructed in May 2020. [Publisher](https://data.mendeley.com/datasets/c2gw7fy2j4/3) | Row-level observation dates. |

URLhaus documents a malware-distribution scope. A URLhaus origin alone cannot establish phishing. Existing LegitPhish row-level labels could not be adjudicated against upstream evidence. Other Phase A provenance gaps remain open. [URLhaus](https://urlhaus.abuse.ch/about/)

The strongest candidate for a future positive batch is a prospective OpenPhish academic feed, pending access, terms verification, and inspection of the available timestamp and evidence fields. Define the collection window to begin after development freezes. Pair the positives with contemporaneous independently labeled benign events from an authorized stream. Freeze sources, hashes, exact/equivalent deduplication, model training domain exclusions, and label criteria before scoring. Keep that batch inaccessible during model or cutoff selection. A feed-enriched result can assess generalization under its sampling design. The locked live deployment decision still requires the agreed later first-party evaluation. [OpenPhish Academic Use Program](https://www.openphish.com/academic_use.html)

## Reproduction

In the project Python environment run from the ThreatLens root:

```powershell
python -m url_explain.phase_a2_dataset_integrity | Set-Content url_explain/reports/dataset-integrity-a2.json -Encoding utf8
```

The script reads the pinned local archives, split CSVs, benchmark evidence, and corpus. No model fitting or cutoff retuning ran. The frozen hybrid remains at `0.9929373059643841`.
