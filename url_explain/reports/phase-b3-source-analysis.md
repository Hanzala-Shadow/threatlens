# Phase B.3 — Source-aware error analysis

Frozen inference was replayed because prior reports contain aggregates. Both URL-Phish v2 classes went through the same benchmark normalization, deduplication, conflict filtering, and known-domain exclusions. Corrected LegitPhish was included as a sensitivity comparison. The runner checks prior saved-cutoff warning counts on the previously scored groups before producing diagnostics.

URL-Phish v2 places both labels in one release, but their collection channels differ. The publisher describes PhishTank positives from November 2024 through September 2025 and registry-derived benign samples. Corrected LegitPhish also combines sources, with the publisher listing URLhaus among its positive inputs and sources such as Wikipedia and Stack Overflow for negatives. Row-level threat provenance is unresolved there. [URL-Phish v2 publisher record](https://data.mendeley.com/datasets/65z9twcx3r/2) · [LegitPhish v2 publisher record](https://data.mendeley.com/datasets/hx4m73v2sf/2)

The JSON includes saved-cutoff recall, false-warning rates and ROC AUC by root/deep route, normalized URL length, nonempty query, hostname type, scheme, path depth, and hostname digit presence. It also includes structural profiles of the highest-scoring benign records and the lowest-scoring missed positives, with no URLs, domains, or path text. Diagnostic warning budgets are retrospective and applied across each cohort. Small or empty strata limit inference.

## Within URL-Phish v2

| Model | ROC AUC | Saved recall | Saved benign warning rate | Caught with 82 benign warnings | Caught with 8 benign warnings |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.479 | 98.77% | 79.71% | 0 | 0 |
| Frozen hybrid | 0.985 | 54.73% | 0.0704% | 3,545 (58.89%) | 1,882 (31.26%) |
| Routed URLBERT | 0.973 | 63.72% | 0.8803% | 1,932 (32.09%) | 1,118 (18.57%) |

The denominator is 6,020 positives and 82,357 negatives after filtering. The negative cohort is identical to Phase B.2. Substituting URL-Phish positives for LegitPhish positives changed hybrid catches at the 82-warning budget from 206 of 60,196 to 3,545 of 6,020. This establishes strong positive-cohort dependence, with possible contributions from positive composition, labeling, or detection difficulty. The experiment does not isolate those contributions.

On corrected LegitPhish, within-cohort ROC AUC values were 0.963 TF-IDF, 0.986 hybrid, and 0.962 Routed with only 62 benign labels. Both diagnostic budgets there allow zero benign warnings and produce the same operating point. That small negative sample is insufficient to assess the extreme tail.

## Structural findings

- **Ranking persists within broad strata.** Hybrid ROC AUC was 0.992 on root URLs and 0.972 on deep links. Across all three length bands it ranged from 0.983 to 0.988. TF-IDF fell to 0.365 AUC on deep links and 0.280 on www hosts. These comparisons leave collection-channel differences unresolved.
- **The benign tails differ by model.** Of the top 82 benign scores, TF-IDF had 82 short URLs on registrable hosts, Routed had 73 root URLs, and the hybrid had 60 deep links. Deep links account for 21% of benign records overall.
- **Hybrid misses concentrate in some observable groups.** At its saved cutoff it caught 7 of 137 www-host positives and 88 of 354 positives with a query. These groups may overlap. It caught 42.6% of deep-link positives and 65.5% of root positives. Literal-IP counts are too small to interpret.

The hybrid and Routed can rank well on this filtered release, while their low-warning results vary sharply by positive cohort. TF-IDF shows measurable ranking weakness on URL-Phish v2, including within deep links. Coarse structural stratification cannot establish real-world ranking quality because the underlying collection channel remains tied to the label.

## Reproduce

Run from the repository root in the Phase B.1 Python environment.

```powershell
python -m url_explain.phase_b3_source_analysis | Set-Content url_explain/reports/phase-b3-source-analysis.json -Encoding utf8
```

No model was fitted and the deployed hybrid threshold is `0.9929373059643841`. The later independently labeled evaluation remains pending.
