# Phase C.6 — Source availability and eligibility plan

Status on 19 November 2026: source screening complete at the documentation level. Training readiness is pending row-level provenance, permitted-use checks, and post-filter counts.

## Source inventory

| Candidate | Documented availability | Proposed use and eligibility gate |
|---|---|---|
| PhiUSIIL official training partition | Existing audited local files, licensed CC BY 4.0 by UCI | Source-limited control and common anchor. Rebuild overlap exclusions against the new reserved domains and time windows. Use only in historical development if observation dates cannot be verified. |
| PhreshPhish official train split | Public CC BY 4.0 release with anti-phishing research terms. Paper reports collection July 2024 to March 2025 from PhishTank, APWG and Netcraft for positives, and Webroot telemetry and brand-search results for benign. | Highest-priority retrospective supplement. Verify release revision, access, label evidence, row-level date and upstream channel availability, and overlap. Count as one published cohort until upstream channels can be distinguished per row. Preserve the publisher split. Ingest only necessary URL and provenance fields. |
| PhishTank verified submissions | Public community verification documentation and published terms | Positive-only candidate. Check terms for planned use, retain submission and verification dates, and remove overlap with PhreshPhish and other PhishTank-derived files. A feed timestamp is not necessarily first appearance. |
| OpenPhish academic access | Published academic program | Positive-only candidate conditional on access approval, timestamp and evidence fields, and permitted use. Check upstream and domain overlap before counting it as an independent source. |
| Authorized first-party logs or partner observations with independent review | No eligible source confirmed | Priority for contemporary benign roots and deep links, query URLs and HTTP. Use a comparable observation window and collect both classes where feasible. The existing small pilot demonstrates collection only. |
| URL-Phish v2, Hannousse v3, corrected LegitPhish | Already inspected | Reserve the first two for development diagnostics. Keep LegitPhish separate because positive phishing-versus-malware provenance remains unresolved. None supplies untouched final evidence. |
| Previously excluded archived derivatives and unlabeled crawl or ranking URLs | Historical hashes or candidate URL lists only | Archived ebbu2017, PhishStorm, and PhishTank/Common Crawl require rights and provenance for the exact copies. Crawl or ranking membership alone is insufficient benign evidence. |

The release-level dates and labels from PhreshPhish establish a practical intake candidate. The number of eligible rows and the ability to separate its upstream channels remain unverified.

References

- [PhiUSIIL publisher record](https://archive-beta.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bdataset)
- [PhreshPhish official dataset card](https://huggingface.co/datasets/phreshphish/phreshphish/blob/main/README.md)
- [PhreshPhish methods](https://arxiv.org/html/2507.10854v1)
- [PhishTank terms](https://phishtank.org/terms.php)
- [PhishTank verification FAQ](https://phishtank.net/faq.php)
- [OpenPhish Academic Use Program](https://www.openphish.com/academic_use.html)

## Intake and readiness

1. Register an immutable source revision and input SHA-256. Record access and use terms, upstream channel, observation and label dates, label definitions, reviewer or verification evidence, and sampling provenance. Mark missing fields explicitly. Where only the release window is known, use the cohort in historical development only and make no row-level temporal claim. Keep uncertain and malware-only rows out of the binary experiment.
2. Normalize once using the project rules. Freeze domain grouping and reserve later holdout domains first. Check normalized and scheme/root-equivalent keys, namespaced upstream record IDs where available, and domain intersections across all folds and sources. Quarantine unresolved label conflicts and record pre/post-filter counts. Report repeated upstream channels explicitly.
3. Count positive and benign rows and domain groups by channel, date window, and URL coverage. Tabulate root/deep, HTTP/HTTPS, and query presence by class. A feed used only for positives must be paired with independently reviewed negatives from comparable periods. Require more than one usable collection channel and evaluate whether both classes appear in multiple channels before calling the resulting mixture source-diverse.
4. Freeze an earlier fit window, a disjoint development and calibration window, and a later source-held-out evaluation window for the temporal experiment. Dates must be verified and domains disjoint. Undated rows may support a separately marked historical diagnostic only. Hold the prospective final set sealed until selection is complete.
5. Produce a signed-off source and split manifest with origin, restrictions, available dates, class and domain counts, exclusions, hashes, and split overlap results. Issue **PASS** only when there are enough rows in both matched-volume training arms, sufficient cross-channel label coverage, and usable calibration and evaluation support. Issue **BLOCKED** if access, provenance, independent labels, or separation prevents construction. Mark an individual operating point **INCONCLUSIVE** where rare-event support is inadequate.

## Comparison to preregister once intake passes

Use the same URL-only architecture, initialization, optimizer, sampling volume per class, and checkpoint selection in both arms. Sample the source-limited arm from eligible PhiUSIIL training rows and the source-diverse arm from the audited mixture, with fixed seeds and the same positive and benign counts after exclusions. Report whether structural coverage changes with the mixture. A secondary structure-matched comparison can assess how much of the change persists after balancing observable strata.

Use one shared, source-diverse calibration cohort for both arms. Fit only each model's score cutoffs there so calibration composition cannot explain differences attributed to training diversity. Freeze cutoffs before scoring held-out sources. Report per-source and worst-source recall, ROC AUC, actual warning counts and rates, and paired domain-level uncertainty, including relevant structural strata. Keep the 0.1% and 0.01% nominal operating points. For planning, 10,000 and 100,000 benign rows respectively yield ten expected warnings at the nominal rates before clustering. Base adequacy on the independent domain count, clustering, and the desired interval width. Prespecify the primary endpoint and advancement rule before fitting.

No rows have been certified for the new source-diverse pool. Data acquisition and verification are the next gate. The deployment reference remains the frozen hybrid at 0.9929373059643841.
