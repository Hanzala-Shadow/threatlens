# Phase C.9 — Hybrid reproducibility assessment and frozen comparison, v1

Status: Preregistered before fitting or scoring any C.9 candidate.

## Reproducibility assessment

**The hybrid architecture is reproducible on the verified Phase C.8 rows. Reproducing the deployed model's fitted coefficients would require its original training population and weighting.** The new fits test transfer on a different, controlled population.

The production manifest identifies the non-routed bundle as `host-path-comparison/urlbert_channels.joblib`. Its SHA-256 matches `4f0d2cdae946572009540e126de129659ac4897f21152a5ce9fb96b560cc03d7`. Its training implementation is `compare_urlbert_channels.py`, supported by `compare_urlbert.py`, `compare_host_path.py`, and `compare_url_components.py`:

- The local URLBERT tiny-v6 checkpoint runs in evaluation mode without gradient updates. Concatenate CLS and attention-mask-weighted mean representations. Fit a StandardScaler to the fit embeddings.
- Extract hostname and path separately. The hostname excludes scheme and port; an empty path becomes slash. Each channel fits a case-sensitive character 3–5-gram TF-IDF with min_df=2. Concatenate scaled embeddings and both sparse channels in that order.
- Fit a binary L2 logistic head with liblinear, C=1, intercept, maximum 1,000 iterations, and seed 42. Score class 1. Treat convergence warnings as failures.
- The original runner recreates historical fit and validation populations and checks historical manifests. Its sample-weight function requires exact historical source/label strata. Its warning threshold was derived under the historical 1% policy. Reuse the feature and fit logic with a dedicated C.9 runner, uniform row weights, and the C.8 splits and calibration rules below. Do not run the original end-to-end command on C.8 rows.
- Historical encoder inference was untruncated. For C.9 use the identical Phase C.4/C.8 512-token normalization and truncation contract for both model families' semantic inputs. Extract lexical channels from the complete normalized URL. Record truncation counts. This is a controlled adaptation of the hybrid recipe. The two model families also differ in encoder adaptation and head fitting, so between-family differences cannot isolate the causal effect of the lexical channels.

The Phase C.8 shard audit records 56/56 full-file and 56/56 projection-parity passes. Its split CSV matched the frozen SHA-256 `9d4429e4ac4e3d550c2ae699bcab0aa98f3c79a99adff75d5d066349521eef8a` during this assessment. Earlier reproduction found zero domain, exact-URL, or scheme/root-equivalent overlap across the ten role pairs.

## Fixed design

| Model family | Control fit | Mixture fit |
|---|---|---|
| Fine-tuned URLBERT | 50,000 benign + 50,000 phishing, all PhiUSIIL | 25,000 per class from each of PhiUSIIL and PhreshPhish |
| Refit hostname + path hybrid | Identical control rows | Identical mixture rows |

Use Phase C.8 exact ordered row assignments with their shared PhiUSIIL anchor. Keep the 27,464 shared development rows, 36,152 benign calibration rows, and two historical selection cohorts fixed. Verify input and artifact digests, all 56 receipts, and reproduce the manifest and role separations before scoring. Do not fetch the official PhreshPhish test split or touch prospective final evaluation. URL-Phish v2 and Hannousse v3 are previously inspected development cohorts.

Use the Phase C.8 URLBERT checkpoints after confirming hashes against the frozen first-run report and verifying their fit settings and rows. This avoids training a second realization of the same baseline once the protocol is frozen. If provenance verification fails, stop and record the discrepancy. Refit only the two hybrid heads and transformers for feature scaling and TF-IDF using their assigned fit rows. Keep the pretrained encoder frozen. The URLBERT arms used seed 42, batch size 64, AdamW at 2e-5 with weight decay 0.01, and three epochs. The earliest epoch with minimum pooled development log loss is selected. The hybrid has one prespecified fit per arm, with development scoring for diagnostics. Use CPU and the pinned runtime from the Phase C and hybrid artifact records. Record unweighted row counts, versions, manifest and checkpoint hashes, and fit diagnostics before selection scoring.

The deployment model is a read-only reference. Report its saved cutoff and the two diagnostic cutoffs under common calibration. Save C.9 fit artifacts and first-run output under new C.9 paths. Never write into C.8 or serving paths.

## Calibration, metrics and uncertainty

Set each diagnostic threshold using the same 36,152 benign calibration rows only. At nominal 0.1% and 0.01%, allow up to 36 and 3 warnings respectively. Freeze each threshold immediately above the first disallowed benign score and exclude the full boundary tie. Apply the resulting thresholds unchanged to each selection cohort. Report actual calibration warnings and realized external false-warning counts and rates. No threshold is estimated from either external cohort for the advancement decision.

Report per cohort and arm:

- Recall, false-warning rate and their denominators and counts at both thresholds. Report the same metrics for root and deep URLs with counts, as descriptive strata.
- Raw partial ROC AUC over FPR from zero through each budget, using trapezoidal integration with interpolation at the upper boundary. Also report raw area divided by that FPR width, labeled normalized partial AUC. ROC partial areas use the full score ranking and are descriptive, independent of threshold calibration.
- Paired 95% percentile intervals using 1,000 domain-cluster bootstrap draws per cohort, seed 42. Resample registrable domains with replacement, retain all their URLs, reuse the draws across models, hold calibrated cutoffs fixed, and recompute metrics including partial AUC. Report differences for hybrid mixture minus hybrid control and hybrid mixture minus URLBERT mixture, and within-family diversity effects for both architectures. Report valid replicate counts and flag draws missing a class. Intervals do not include training or calibration uncertainty. Report zero-warning bounds with the observed count and note that empirical bootstrapping cannot invent unseen false warnings.

The stricter Hannousse 0.01% feasibility point remains **inconclusive** under the existing minimum support of 10,000 benign rows. Its counts and partial area may be reported descriptively with that limitation. The 0.01% calibration tail uses only three allowed warnings. Report the strong discreteness at rare operating points.

## Preregistered advancement rule

Primary diversity endpoint: hybrid mixture minus hybrid control in worst-source recall at the nominal 0.1% calibration budget. Also compare hybrid versus URLBERT on each matched fit population. The hybrid mixture can advance to consideration for prospective testing only if its realized false-warning rate is at most 0.1% in **each** historical selection cohort and its worst-source recall is strictly higher than both hybrid control and URLBERT mixture. Report paired uncertainty regardless of the decision. A positive diversity contrast with a breached warning cap is a development finding and fails advancement. Treat partial areas, the 0.01% budget and root/deep results as secondary. None changes this rule after scoring.

The preregistered comparison tests publisher diversity within each model family and end-to-end differences across families. Independent channel diversity, prospective generalization and deployment superiority require separate evidence. The deployed cutoff is 0.9929373059643841.
