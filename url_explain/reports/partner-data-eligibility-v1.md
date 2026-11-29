# Independent evaluation data eligibility

Use the [one-page partner request](partner-metadata-request-v1.md) for initial contact. Record each answer with a dataset version, contact role, and evidence reference. Mark missing information explicitly.

| Check | Evidence required to pass |
|---|---|
| Timing and acquisition | Both classes have documented observation dates and acquisition channels. The proposed cohort postdates development and calibration inputs under the evaluation protocol. A later release date alone is insufficient. |
| Labels | Both benign and phishing are present. Independent label adjudication is documented for each class, including evidence sources, ambiguity handling and quality checks. List membership or an unverified feed indicator alone is insufficient. |
| Domain and class support | Require at least 10,000 distinct eligible benign registrable-domain groups per cohort under the current study design. Verify the grouping method and obtain positive row and domain counts. Lock a recall precision requirement before approving transfer and check whether positive support can meet it. |
| Structural coverage | Report HTTP/HTTPS, root/deep, and query/no-query by class. Request joint counts where available and flag cells where limited support prevents a planned comparison. |
| Independence and leakage | Document parent datasets, feeds, crawl sources and reuse. For two cohorts, verify distinct acquisition channels and check cross-cohort dependence. Establish an authorized way to check normalized URL, equivalent URL and registrable-domain overlap with development/calibration data before any scoring. Aggregate counts are preliminary until exclusions are verified. |
| Rights and handling | Obtain written authorization for the intended evaluation, allowed access and processing location, retention and deletion terms, and permission to publish aggregate results. Prefer partner-side overlap checks or evaluation where practical. |

## Decision gate before requesting records

- **GO to access review** only when timing, provenance, labels, legal access and projected post-exclusion support are documented, and a concrete overlap-verification plan is agreed. Freeze the evaluation design and model operating points before access. Request the minimum data covered by written authorization, or use the agreed partner-side evaluation.
- **HOLD** when eligibility is plausible and evidence is missing. Ask for aggregate clarifications or documentation. A single qualifying cohort cannot satisfy a two-cohort design.
- **NO-GO** when rights are denied, provenance invalidates independence, or the cohort cannot meet minimum support after exclusions. If no eligible partner data are available, record independent final validation as unavailable and retain the provisional architecture conclusion.

Once access is granted, confirm the prespecified overlap exclusions and post-filter counts before evaluation. An intake decision alone establishes no model performance.
