# ThreatLens — URL-Only Phishing Detection: Complete ML Research, Architecture Comparison, and High-Recall Selection

**Research checkpoint:** 20 November 2026  
**Document status:** Repository evidence verified for publication, with metric and artifact inventories linked below.
**Scope:** URL-only phishing ML research, reproducible experiment scripts, aggregate evidence, and DagsHub model-artifact publication. Chrome-extension work, application engineering, serving adapters, browser pilots, and deployment are intentionally excluded. This document does **not** authorize retraining, threshold changes, model switching, or deployment.

## Executive summary

We studied multiple URL-only phishing-detection architectures to identify which model can recognize phishing on domains and URLs outside its training population. Our research evolved from choosing the model with the fewest false warnings toward a **warning-only use case that places greater importance on phishing recall** (catching dangerous URLs). False alarms still matter: frequent false phishing warnings can undermine trust and cause alert fatigue.

**Current research position:**

- **Priority for further high-recall research: source-diverse, fine-tuned URLBERT** (the PhiUSIIL + PhreshPhish mixture trained in Phase C.8). It detected **4,357 / 6,049 phishing URLs (72.03%)** on URL-Phish v2 and **2,928 / 4,118 (71.10%)** on Hannousse v3, both on domains excluded from training.
- **Strongest existing low-false-warning reference: frozen hostname + path hybrid.** Under the common C.9 diagnostic calibration, it flagged **11 / 89,275 legitimate URL-Phish URLs (0.012%)** and **1 / 1,954 legitimate Hannousse URLs (0.051%)**, but detected only **33.13%** and **5.90%** of phishing URLs, respectively.
- **Neither model is a demonstrated final winner for real-world warning quality.** The high-recall URLBERT mixture warned incorrectly on **6,538 / 89,275 legitimate URL-Phish URLs (7.32%)** and **238 / 1,954 legitimate Hannousse URLs (12.18%)**. These are *frequent*, not rare, false warnings. The frozen hybrid also performed differently at its separate, saved threshold.
- **No untouched prospective final test has been completed.** Historical evaluation cohorts were domain-disjoint from training but had already been repeatedly inspected during development. They are not a substitute for later, independently labeled, representative data.
- **No deployment switch was made.** The existing frozen hybrid reference/default and cutoff **`0.9929373059643841`** were kept unchanged throughout the later experiments.

**Plain-language conclusion:** The mixed-source URLBERT guard catches roughly seven of ten known phishing URLs in two historical tests, but accuses far too many safe links. The existing hybrid guard is much less likely to accuse a safe link, but lets many phishing links pass. Our revised **research preference** is to investigate the better-catching URLBERT, **not** to claim its false-warning problem is solved or to silently replace the existing model.

## 1. Research objective, security trade-off, and terminology

The research asks: *Which URL-only architecture is best supported for warning users about phishing on URLs and domains not seen during training?* The intent is a **warning**, not an automatic denial of access. A missed phishing URL can expose a user to account compromise or fraud; a false warning can inconvenience users or, when common, train them to ignore legitimate alerts.

Our historical preregistered research advancement rule required **false-warning rate (FPR) ≤ 0.1% on each historical evaluation cohort** together with a recall improvement. None of the newly trained C.8/C.9 contenders passed this rule. The later decision to **prioritize high recall** is an explicit change in *research emphasis*, not evidence that the old advancement rule was satisfied. Do not retroactively reinterpret failed preregistered experiments as passes.

Terminology:

| Measure | Definition | Why it matters |
|---|---|---|
| Recall / true-positive rate | `TP / (TP + FN)` | Fraction of actual phishing URLs caught; our current primary research priority. |
| Precision | `TP / (TP + FP)` | Fraction of phishing warnings that are truly phishing. Depends heavily on how often phishing occurs in the tested population. |
| False-warning rate / FPR | `FP / (FP + TN)` | Fraction of legitimate URLs wrongly warned about. A 7% FPR means about 7 in 100 legitimate URLs cause warnings. |
| Accuracy | `(TP + TN) / (TP + FP + TN + FN)` | All correct classifications divided by all URLs; can mislead when phishing prevalence differs across datasets. |
| ROC AUC | Overall ranking discrimination across possible thresholds | Not equivalent to precision or recall at a chosen operating cutoff. |
| Partial ROC AUC at low FPR | Ranking performance limited to a specified small FPR range | More relevant to detecting threats while keeping warnings rare; not the same as achieved FPR under a calibration-derived threshold. |

**Important:** A warning-free URL is **not guaranteed safe**. Similarly, a high measured precision on a phishing-heavy benchmark does not imply equally precise warnings during ordinary browsing.

## 2. Data provenance, leakage prevention, and evaluation scope

### 2.1 Dataset audit and roles

The earlier audit assessed **688,101 observations across 13 sources** for provenance, duplicates, conflicting labels, URL equivalence, and registrable-domain leakage. A confusing apparent PhiUSIIL split overlap was resolved: the shared-domain issue related to **PhiUSIIL versus LegitPhish**, not leakage across PhiUSIIL's own frozen train/validation/test partitions. Historical audit evidence recorded **zero** within-PhiUSIIL split intersections on normalized URLs and registrable domains. Across the PhiUSIIL and LegitPhish source pools, approximately **34,507** registrable domains overlapped; **34,755** overlap records were excluded during correction. The corrected LegitPhish cohort retained **60,258 URLs**, of which **60,196** were labeled positive and only **62** benign. Some positives may reflect malware rather than narrowly defined phishing, so this cohort supports **sensitivity diagnostics only**, not trustworthy low-FPR testing.

- **PhiUSIIL:** original fit/development/calibration material; its benign calibration subset was highly homogeneous, predominantly HTTPS short roots without query parameters.
- **URL-Phish v2:** historical development/selection cohort, including published source-specific collection differences between benign and phishing classes.
- **Hannousse v3:** another historical development/selection cohort, with a different population and a sparse benign tail relative to strict 0.01% FPR measurement.
- **PhreshPhish:** second published training-source cohort, used only after rights and integrity review. Its original publisher **test split remained untouched**. Its release does not establish independent upstream acquisition-channel diversity merely because it is a separate publisher.
- **Prospective final evaluation:** unavailable/unopened. Do not imply it was completed or that the historical cohorts were kept pristine throughout research.

The frozen research roles were checked for overlap by **registrable domain**, **exact normalized URL**, and **scheme/root-equivalent URL**. The C.8 role-pair audit reported zero intersections across all ten pairwise comparisons. These are historical **domain-disjoint** evaluations, **not** strict time-disjoint validation: PhiUSIIL lacks reliable per-sample observation timestamps.

### 2.2 PhreshPhish integrity and sample composition

The PhreshPhish publisher train release comprised **56 pinned original Parquet shards**. The intake audited approximately **498,255** publisher observations and retained **264,395 eligible URLs** after normalizer, historical-exclusion, deduplication, and domain filters: **129,526 benign** and **134,869 positive**. It included **113,917 retained benign deep links**, but only **nine retained benign query-bearing URLs**. The release exposed publisher/date information but did not supply reliable per-row upstream acquisition-channel identifiers; some dates were day-resolution. There were 91 cross-label shared registrable-domain groups which required group-aware allocation.

The experiment was held behind a strict source-integrity gate. **All 56 original files passed publisher SHA-256 plus byte-length checks, and all 56 URL-only projections passed row-for-row parity against authenticated originals**, before any C.8 model fitting. The train-only release revision was frozen as `eca603e0ecd4f698f8d4d226c088659e72681239`. Confirm release rights/attribution and any anti-phishing research conditions from the actual pinned dataset record when publishing or distributing derivative data.

### 2.3 Fixed experiment design

C.8 held both fine-tuned URLBERT arms at **100,000 fit rows**:

| Arm | Benign fit examples | Positive fit examples | Source assignment |
|---|---:|---:|---|
| PhiUSIIL-only URLBERT control | 50,000 | 50,000 | PhiUSIIL only |
| Source-diverse URLBERT mixture | 50,000 | 50,000 | 25,000 of each label from PhiUSIIL and 25,000 of each label from PhreshPhish |

Both used common initialization/model family, **seed 42**, **512-token semantic input limit**, **three epochs**, **AdamW 2e-5** (with the protocol's pinned weight decay/batch configuration), the **27,464-row shared development set**, and shared benign calibration. Best checkpoints were selected on the frozen development log loss, not on URL-Phish or Hannousse scores. The shared calibration contained **36,152 benign URLs** (18,076 per publisher), allowing **36 warnings** at nominal 0.1% FPR and **three warnings** at nominal 0.01%. It included **15,804 benign deep links**, **155 HTTP URLs**, and only **one query-bearing benign URL**.

C.9 reused those **verified C.8 URLBERT checkpoints without refitting** and trained two **new hostname + path hybrid arms** on the *identical* 100,000-row control and mixture assignments. The hybrids used a frozen pretrained encoder, **uniform sample weights**, common 512-token semantic input truncation, and **full normalized URLs for the lexical channels**. They reproduce the hybrid *architecture* under controlled inputs, **not the exact coefficients or historical training mix of the existing deployed-reference hybrid**. Cross-family differences also include frozen vs fine-tuned encoder and logistic-vs-neural head; therefore the comparison cannot attribute every between-family difference solely to the hostname/path lexical channels.

Thresholds were derived from calibration negatives **only**, with the conservative inclusive-score/tie policy, then applied unchanged to each historical development cohort. Reports include 0.1%/0.01% budgets, counts and denominators, route-level diagnostics, low-FPR partial AUC, and **1,000 paired registrable-domain bootstrap draws** per C.9 cohort. Hannousse v3 at 0.01% was explicitly **INCONCLUSIVE** under the preregistered 10,000-benign minimum; zero observed warnings should not be overstated.

## 3. Complete architecture inventory

| Architecture / approach | Core design | Observed research outcome |
|---|---|---|
| **Character 3–5-gram TF-IDF + Logistic Regression** | Lexical baseline on URL characters | Approximately **99.61%** internal domain-disjoint F1, but severe external transfer problems; at its original saved threshold warned on **79.71%** of one external benign proxy. Internal excellence was misleading. |
| **Original URLBERT** | Frozen pretrained encoder plus fitted logistic classifier | Historical architecture benchmarked, but the original saved fitted head was missing for some later comparisons. Do **not** fabricate a complete C.9-equivalent result. |
| **Routed URLBERT** | Separate root/deep URL classification heads and routing | Raised recall at some historical operating points alongside more benign warnings; did not convincingly supersede the frozen hybrid under the relevant warning budgets. |
| **Frozen hostname + path hybrid** | Frozen URLBERT representation (CLS + attention-masked mean), separate hostname/path character TF-IDF, scaled semantic features, L2 logistic classification | Strongest recorded overall ROC AUC and low-warning reference across the two historical C.9 cohorts; sensitivity weak at the common conservative diagnostic cutoff. Existing cutoff unchanged. |
| **CatBoost structural model** | Engineered structural URL features and gradient-boosted trees | High apparent phishing recall under severe cross-source score shift; extremely high false-warning rates in external cohorts. Failed C.3 advancement. |
| **Earlier full fine-tuned URLBERT** | End-to-end URLBERT adaptation on initial PhiUSIIL population | Very high recall at its calibration-derived cutoff, but similarly extreme external benign false-warning rates; failed C.4 advancement. |
| **C.8 URLBERT control** | PhiUSIIL-only, 100,000 matched rows | Poor worst-source recall (9.03%) at shared calibration; insufficient cross-source generalization. |
| **C.8 URLBERT mixture** | PhiUSIIL + PhreshPhish, 100,000 matched rows | Highest C.9 historical phishing recall (71–72%), but too many legitimate URLs warned. **Current high-recall research priority**, not cleared for reliable real-world warnings. |
| **C.9 refit hybrid control** | Host/path hybrid re-estimated from PhiUSIIL-only rows | Poor cross-source performance, including near-one/one-score saturation. |
| **C.9 refit hybrid mixture** | Same hybrid recipe trained on mixed publisher rows | Much better recall than hybrid control but worse worst-source recall than URLBERT mixture and FPR above requirement. Did not advance. |

Do not conflate baseline evaluations conducted in phases B/C.3/C.4 with the directly controlled C.9 five-model results. Training populations and calibration procedures differed.

## 4. Research timeline and key decisions

### Original architecture work and Phase A

- Implemented and assessed Original URLBERT, hostname/path hybrid and Routed URLBERT with normalization, duplicate and seen-domain exclusions, route-specific diagnostics, and threshold comparisons. Historical architecture validation spanned **six cohorts and 223,308 URL records**. These were historical benchmark checks, not a prospective live trial.
- Audited data from 13 sources and resolved dataset overlap. Corrected the LegitPhish sensitivity cohort, identified label-scope uncertainty and the extremely small benign portion.

### Phase B — Comparisons exposed source sensitivity

- Compared TF-IDF, frozen hybrid and Routed models at saved cutoffs and diagnostic matched benign-warning allowances.
- At a proxy allowance equivalent to **82 warnings among 82,357 benign URL-Phish examples**, the frozen hybrid caught **58.89%** of URL-Phish positives but only about **0.34%** of corrected LegitPhish positives. This large discrepancy suggested that the identity and acquisition process of positive examples mattered greatly.
- The original TF-IDF classifier's internal performance did not transfer; benign-warning behavior could become unacceptable on external data.

### Phases C.0–C.1 — Frozen experiment protocol and leakage gates

- Preregistered source roles, overlap exclusions, frozen development/calibration rules, domain-aware comparisons, primary ≤0.1% realized benign-warning constraint, stricter 0.01% secondary diagnostics, and confidence intervals.
- Revalidated role separation across normalized URLs, equivalent URL keys and registrable domains. The existing hybrid's saved cutoff was explicitly not to be altered.

### Phases C.2–C.3 — CatBoost trial

- CatBoost fit on approximately **145,991** rows with frozen development selection. At shared historical evaluation, it recalled about **97.60%** of URL-Phish and **99.25%** of Hannousse phishing URLs, but falsely warned on roughly **93.83%** and **98.52%** of benign URLs. Its overall ROC AUC was about **0.668** and **0.433**, compared with the frozen hybrid's roughly **0.985** and **0.953** on those earlier scored cohorts.
- **Decision: did not advance.** The high recall was not usable because almost all benign URLs were warned about.

### Phases C.4–C.5 — Fine-tuned URLBERT and transfer audit

- Initial fine-tuned URLBERT detected about **99.90% / 99.88%** of phishing in the two historical cohorts at its calibration-derived diagnostic threshold, but warned on about **95.38% / 98.67%** of benign URLs. ROC AUC was about **0.851 / 0.908**. **Decision: did not advance.**
- A read-only audit rechecked preprocessing, class orientation, and frozen artifacts. The original PhiUSIIL benign calibration negatives were **all HTTPS**, lacked query URLs, and were overwhelmingly short root URLs. This exposed a major mismatch between calibration and external benign populations, without uniquely establishing causation.

### Phases C.6–C.7 — Source-diversity eligibility and integrity

- Reviewed rights, label provenance, date granularity and source diversity for additional training data. Audited PhreshPhish, retained **264,395** eligible rows, and blocked training until all 56 originals and their local projections could be authenticated.
- Important limitation: this is **publisher-level diversity**, not proof of independent upstream phishing/benign collection channels or representative browsing traffic.

### Phase C.8 — Controlled source-diverse URLBERT experiment

- After verifying all **56/56 full original shards and 56/56 projections**, trained the two matched 100,000-row URLBERT arms for three epochs; shared development/calibration rules remained fixed.
- Worst-source recall increased from **9.03%** in the PhiUSIIL-only control to **71.10%** in the mixed-source model. The paired domain-bootstrap recall improvements were positive on both historical cohorts.
- The mixed URLBERT still warned on **7.32%** of URL-Phish v2 benign URLs and **12.18%** of Hannousse benign URLs. Both were far above **0.1%**. **Decision: source-diversity benefit demonstrated, formal advancement rejected.**

### Phase C.9 — Matched hybrid versus URLBERT

- Reused C.8 checkpoints and refit hybrid control and mixture under frozen common data/weights/feature contracts. Scored **five models** (four controlled candidates plus existing frozen-hybrid reference) on previously inspected historical cohorts.
- Hybrid mixture increased worst-source recall from **3.59%** to **55.12%**, but failed the 0.1% FPR cap on both cohorts and did not exceed the URLBERT mixture's **71.10%** worst-source recall.
- Only the existing frozen hybrid reference met the **0.1% observed FPR cap on both historical cohorts at its new common diagnostic cutoff**. **No newly fitted C.9 candidate advanced**. See detailed table below.

### Phase C.10 — Read-only false-warning diagnosis

- Reproduced C.9 warning and positive-catch counts at both diagnostic budgets for all five models. Found **11,767 / 11,790 (99.80%)** combined false warnings by the hybrid mixture were on benign HTTP URLs. Pooled benign calibration had **155 HTTP URLs out of 36,152**.
- Hybrid-mixture benign HTTP false-warning rates: **11,435 / 59,630 (19.18%)** on URL-Phish and **332 / 887 (37.43%)** on Hannousse. Benign HTTPS rates were **15 / 29,645 (0.051%)** and **8 / 1,067 (0.750%)**. HTTP was the strongest observed coverage gap, **not a proven causal mechanism**. Collection channel, label quality, hostname/path features and correlated structure remain alternative explanations.
- Hybrid-control scores saturated near or exactly **1.0**: 24 calibration negatives were exactly 1.0. The conservative 0.01% tie cutoff moved above 1.0, yielding **zero catches and zero warnings**. This is not a useful demonstration of low-FPR detection.
- Preregistered one **calibration-only** stress test that would raise the proportion of independently reviewed benign HTTP URLs while preserving sample size and other structural totals. No fitting or score-based cohort selection occurred.

### Phase C.11 — Data and review feasibility gate

- Full matched calibration required at least **46,843 distinct independently eligible benign URLs**, including **10,846 HTTP URLs** and **35,997 HTTPS URLs**, plus sufficiently matched structural cells.
- The intended comparison also required **two later independently adjudicated mixed-label cohorts**, each with **≥10,000 benign registrable-domain groups**, and two independent blinded reviewers.
- No qualifying later cohorts and **zero committed reviewers** were established. Even ideal full-yield calibration review was estimated at **4,684–7,807 reviewer-hours**. **Decision: BLOCKED before intake.**

### Phase C.12 — Bounded Common Crawl technical pilot

- Using the pinned **September 2026 CC-MAIN-2026-39** archive, only **one of eight** publisher probes returned usable metadata. The pilot retrieved **four of four selected archive records** and one destination body for a redirect, totaling **242,171 transferred bytes**.
- The primary records covered only **three of eight** planned scheme/route/query cells. All came from one publisher domain already in historical data: **0/4 exact URL overlap, 1/1 domain overlap**, hence **zero eligible calibration records**. This small technical sample provides no defensible general-population yield estimate.
- No qualifying independent evaluation cohorts or reviewer commitments emerged. **Decision: C.10 suspended; C.11 closed BLOCKED; C.12 NO-GO.** Common Crawl archive access was shown possible for the small sample; the calibration study was **not** executed.

## 5. Phase C.9 — directly comparable historical results

**Important interpretation:** All five rows below use the common **nominal 0.1% calibration-warning budget**, with a separate cutoff fitted from the *same benign calibration population* for each model. The figures reflect realized external warning rates, which can far exceed 0.1%. **Different models did not necessarily use the same numeric cutoff.** The frozen hybrid's *saved deployment reference cutoff* is reported separately afterward.

### 5.1 URL-Phish v2 — 6,049 phishing + 89,275 legitimate = 95,324 URLs

| Model | Correct phishing catches (TP) | Wrong phishing warnings (FP) | Recall | FPR | Precision | Accuracy | Overall ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frozen hybrid (diagnostic)** | 2,004 | **11** | 33.13% | **0.012%** | **99.45%** | 95.75% | **0.9854** |
| Hybrid control | 217 | 6,884 | 3.59% | 7.711% | 3.06% | 86.66% | 0.4775 |
| Hybrid mixture | 3,334 | 11,450 | 55.12% | 12.826% | 22.55% | 85.14% | 0.7966 |
| URLBERT control | 546 | 209 | 9.03% | 0.234% | 72.32% | 94.01% | 0.8399 |
| **URLBERT mixture** | **4,357** | 6,538 | **72.03%** | 7.323% | 39.99% | 91.37% | 0.9057 |

**Nontechnical reading:** Among 100 known phishing URLs, mixed URLBERT catches about **72**; frozen hybrid at its diagnostic cutoff catches about **33**. Among 10,000 legitimate URLs, mixed URLBERT wrongly warns about **732**, while frozen hybrid wrongly warns about **one**. Mixed URLBERT's **~40% precision** means about 40 in 100 of its warnings were real phishing **in this particular test population**.

### 5.2 Hannousse v3 — 4,118 phishing + 1,954 legitimate = 6,072 URLs

| Model | Correct phishing catches (TP) | Wrong phishing warnings (FP) | Recall | FPR | Precision | Accuracy | Overall ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frozen hybrid (diagnostic)** | 243 | **1** | 5.90% | **0.051%** | 99.59% | 36.17% | **0.9532** |
| Hybrid control | 919 | 20 | 22.32% | 1.024% | 97.87% | 46.99% | 0.8212 |
| Hybrid mixture | 2,752 | 340 | 66.83% | 17.400% | 89.00% | 71.90% | 0.8421 |
| URLBERT control | 398 | 1 | 9.66% | 0.051% | **99.75%** | 38.72% | 0.8754 |
| **URLBERT mixture** | **2,928** | 238 | **71.10%** | 12.180% | 92.48% | **76.48%** | 0.8871 |

**Nontechnical reading:** Mixed URLBERT catches roughly **71 phishing URLs in 100** but falsely warns on about **12 safe URLs in 100**. Its precision on this phishing-heavy sample was **~92.5%**, but everyday browsing has a different phishing prevalence, so this figure **cannot be projected into production**.

### 5.3 Frozen hybrid at its separate saved cutoff

| Historical cohort | Saved cutoff | TP | FP | Recall | FPR | Precision | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| URL-Phish v2 | `0.9929373059643841` | 3,301 | 59 | 54.57% | 0.066% | 98.24% | 97.06% |
| Hannousse v3 | `0.9929373059643841` | 901 | 5 | 21.88% | **0.256%** | 99.45% | 46.94% |

This is the historical **deployment-reference configuration**, **not** the same cutoff or warning policy as the C.9 diagnostic rows. In particular it **exceeded 0.1% FPR on Hannousse**, while its *diagnostic* cutoff met 0.1% on both cohorts. Do not claim the saved cutoff passes the 0.1% rule everywhere or that it is validated on live traffic.

### 5.4 Low-FPR ranking and uncertainty

- The frozen hybrid achieved the **best overall ROC AUC** of the compared architectures on both cohorts (**0.9854 / 0.9532**), versus URLBERT mixture (**0.9057 / 0.8871**). AUC ranks all thresholds and does **not** contradict URLBERT mixture's higher recall at its specific calibration cutoff.
- At **0.1% FPR**, the **normalized partial AUC** for hybrid mixture versus URLBERT mixture was approximately **0.1120 vs 0.0875** on URL-Phish but **0.0271 vs 0.0371** on Hannousse. The relationship changed across datasets.
- The paired 95% domain-bootstrap interval for hybrid-mixture recall improvement over hybrid-control was approximately **+50.01 to +53.05 percentage points** on URL-Phish and **+38.82 to +52.29 points** on Hannousse at the 0.1% operating setting. These reflect fixed learned models and calibration thresholds, **not** model-fitting or future-traffic uncertainty.
- Model family, training-source mix and cutoff policy affect apparent results. Historical cohorts can encode source-label confounding (e.g., where positive and negative samples originated in different acquisition channels). Narrow threshold-tail samples should not support overconfident claims.

## 6. Why we prioritize the source-diverse URLBERT for *research*, not automatic replacement

The project's security preference is now: **maximize detection of real phishing URLs in a warning-only setting**, while treating frequent false warnings as a serious unresolved limitation. This is a *loss/trade-off preference*, not a claim that false positives are harmless.

**Evidence favoring mixed URLBERT for the high-recall question:**

1. It attained the **highest phishing recall** in the controlled C.9 comparison on both inspected, domain-disjoint historical datasets: **72.03%** and **71.10%**.
2. Compared with PhiUSIIL-only URLBERT, source-diverse URLBERT raised **worst-source recall from 9.03% to 71.10%** with matched training volume. This is strong empirical evidence that **publisher-level training-source composition** matters for this architecture.
3. The source-diverse hybrid also improved, but its worst-source recall was **55.12%**, its false warnings exceeded the original limit, and it did not outperform the mixed URLBERT on the preregistered primary recall endpoint.

**Evidence limiting the selection:**

1. Mixed URLBERT generated **6,538** wrong warnings on URL-Phish and **238** on Hannousse; corresponding **7.323% / 12.180% FPR** is too high for claims of rare false alarms.
2. At 0.1% calibration it **failed** the previously preregistered ≤0.1% realized-FPR requirement on **both** cohorts. It is not a formal advancement winner under that protocol.
3. Its **precision varied from ~40% to ~92.5%** between these highly different benchmark populations; precision on unseen general browsing cannot be estimated from those base rates.
4. All two-cohort outcomes remain **retrospective and previously inspected**. Unknown future acquisition channels, temporal shifts, labeling quality, and actual browsing prevalence may change the results sharply.
5. More warnings do not always mean better protection: excessive false warnings can lead users to dismiss all alerts.

**Research selection, stated carefully:**

> **Source-diverse URLBERT is the preferred architecture for *further high-recall phishing-detection research* in our warning-only use case.** The frozen hostname + path hybrid remains the best-supported existing *low-false-warning reference*. **Neither has demonstrated both high recall and sufficiently rare false warnings on untouched prospective traffic.** No deployment switch is justified by these historical comparisons alone.

This research-priority selection **does not override the previous frozen deployment/reference setting or the original advancement rules**. Any future change would need separately authorized evaluation and decision criteria. No such switch was made as part of this work.

## 7. Generalization limitations and unresolved scientific questions

1. **Untouched final evaluation unavailable.** Historical cohorts were disjoint from training domains but were inspected over multiple phases, so repeated analytical contact may influence model/research selection.
2. **False-warning performance is not portable.** Calibration populated with very few HTTP and query-bearing benign examples did not consistently constrain warnings on historical sources with many such examples.
3. **HTTP correlation is not proof of causation.** Correlated URL structure, label provenance, scheme transitions, archived/live behavior and upstream source selection may drive the observed concentration.
4. **Positive-label scope can vary.** Corrected LegitPhish may contain malware or other malicious URL categories in a nominal phishing-positive class.
5. **Upstream source independence unverified.** Different published datasets may remix overlapping feeds, channels or domain populations even after domain exclusions.
6. **Precision and accuracy vary with prevalence.** URL-Phish contains roughly 6.3% phishing rows, while Hannousse contains roughly 67.8%; these are not representative estimates of actual user browsing prevalence.
7. **One benign cohort is too small to validate very rare warnings.** Hannousse's 1,954 negatives cannot establish strong confidence at 0.01% FPR. Bootstrap draws with no observed warnings are not proof zero false-warning risk.
8. **Adaptation is limited to the observed sources.** A model can pass training-domain exclusion yet still learn source-specific patterns that do not transfer to truly independent, later collection channels.
9. **Calibration-only changes cannot fix ranking separation.** A threshold shift trades recall against FPR but does not change a fixed model's ROC curve. C.10's proposed HTTP calibration experiment could address *cutoff transfer*, not by itself make an intrinsically weak model separate classes better.
10. **No direct prospective harm reduction measured.** Recall and false warnings are surrogate outcomes, not observed prevention of credential theft, phishing engagement or alert fatigue.

## 8. Independent evaluation handoff and research branch status

C.10 was **suspended**, C.11 formally **BLOCKED**, and C.12 **NO-GO**. These decisions did **not** mean the archive was inaccessible altogether: C.12 successfully retrieved four selected archived records, but failed the supply, independence and review feasibility gates.

The actionable future dependency is an **eligible external evaluation partner**. Three supporting documents were prepared (not sent):

- **Research checkpoint:** research decisions, model comparison, and limits.
- **Partner-data eligibility specification:** label provenance, temporal separation, class-specific acquisition channels, rights/permissions, cross-cohort/historical overlap checks, and enough independent benign domain groups for rare-FPR estimates.
- **Partner metadata request:** **aggregate information only** first—counts of benign/phishing URLs and distinct registrable domains, observation dates, collection channels by class, HTTP/HTTPS and route/query structure, adjudication methods, licensing, and overlap sources. No records or live URL retrieval are required for the first contact.

The C.11 design proposed **two new mixed-label development cohorts** with at least **10,000 benign domain groups each** and independently adjudicated class labels. These are *research eligibility targets*, not evidence that such cohorts exist. The **official PhreshPhish test split and prospective final evaluation remain sealed**. No outreach is reported as completed, and no new experiment should be inferred from the prepared documents.


## Verified confusion matrices at the C.9 0.1% calibration budget

| Cohort | Model | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hannousse_v3 | frozen_hybrid | 243 | 1 | 3875 | 1953 | 99.590% | 5.901% | 11.142% | 36.166% | 0.051% |
| hannousse_v3 | hybrid_control | 919 | 20 | 3199 | 1934 | 97.870% | 22.317% | 36.346% | 46.986% | 1.024% |
| hannousse_v3 | hybrid_mixture | 2752 | 340 | 1366 | 1614 | 89.004% | 66.829% | 76.338% | 71.904% | 17.400% |
| hannousse_v3 | urlbert_control | 398 | 1 | 3720 | 1953 | 99.749% | 9.665% | 17.622% | 38.719% | 0.051% |
| hannousse_v3 | urlbert_mixture | 2928 | 238 | 1190 | 1716 | 92.483% | 71.102% | 80.395% | 76.482% | 12.180% |
| urlphish_v2 | frozen_hybrid | 2004 | 11 | 4045 | 89264 | 99.454% | 33.129% | 49.702% | 95.745% | 0.012% |
| urlphish_v2 | hybrid_control | 217 | 6884 | 5832 | 82391 | 3.056% | 3.587% | 3.300% | 86.660% | 7.711% |
| urlphish_v2 | hybrid_mixture | 3334 | 11450 | 2715 | 77825 | 22.551% | 55.117% | 32.007% | 85.140% | 12.826% |
| urlphish_v2 | urlbert_control | 546 | 209 | 5503 | 89066 | 72.318% | 9.026% | 16.049% | 94.008% | 0.234% |
| urlphish_v2 | urlbert_mixture | 4357 | 6538 | 1692 | 82737 | 39.991% | 72.028% | 51.428% | 91.366% | 7.323% |

Precision is conditional on each benchmark's class mixture. Recall, FPR, accuracy and F1 above were recomputed from saved counts. ROC AUC measures ranking across thresholds.

## Source code and reproduction

The [source index](../RESEARCH.md) lists available scripts and their purposes. [C.9 evidence](phase-c9-comparison-v1.json) records dependencies, hashes and uncertainty. The [artifact inventory](research-artifact-inventory-v1.json) records every located fitted artifact and required files. [DagsHub read-back evidence](dagshub-publication-v1.json) records completed SHA-256 verification.

Use the original dependency versions recorded per experiment. The old TF-IDF baseline uses scikit-learn 1.6.1. The later C.9 runtime uses scikit-learn 1.9.0. A single environment is not interchangeable across all historical artifacts. No retraining was done for publication. See the execution order and original commands in the source index.

## DagsHub inventory

Publication completed to the verified private repository l232509/threatlens-url-artifacts. All 39 objects were downloaded and SHA-256 matched. The catalog contains 18 located fitted model variants and one explicit missing-head record for Original URLBERT. Each remote model manifest was read back and matched byte-for-byte.

| Model version | Local fitted artifact | Remote model manifest |
|---|---|---|
| artifacts-model | url_explain/artifacts/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/artifacts-model/manifest.json) |
| host-path-comparison-hostname_and_path | artifacts/host-path-comparison/hostname_and_path.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/host-path-comparison-hostname_and_path/manifest.json) |
| host-path-comparison-hostname_only | artifacts/host-path-comparison/hostname_only.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/host-path-comparison-hostname_only/manifest.json) |
| host-path-comparison-urlbert_channels | artifacts/host-path-comparison/urlbert_channels.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/host-path-comparison-urlbert_channels/manifest.json) |
| host-path-comparison-urlbert_routed | artifacts/host-path-comparison/urlbert_routed.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/host-path-comparison-urlbert_routed/manifest.json) |
| phase-c9-hybrid-control-v1 | artifacts/phase-c9/hybrid-control-v1.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c9-hybrid-control-v1/manifest.json) |
| phase-c9-hybrid-mixture-v1 | artifacts/phase-c9/hybrid-mixture-v1.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c9-hybrid-mixture-v1/manifest.json) |
| url-boosted-deep-link-refit-1-model | artifacts/url-boosted-deep-link-refit-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-boosted-deep-link-refit-1-model/manifest.json) |
| url-boosted-dev-1-model | artifacts/url-boosted-dev-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-boosted-dev-1-model/manifest.json) |
| url-boosted-fresh-1-model | artifacts/url-boosted-fresh-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-boosted-fresh-1-model/manifest.json) |
| url-logistic-deep-link-refit-1-model | artifacts/url-logistic-deep-link-refit-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-logistic-deep-link-refit-1-model/manifest.json) |
| url-logistic-fresh-1-model | artifacts/url-logistic-fresh-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-logistic-fresh-1-model/manifest.json) |
| url-rebuild-dev-1-model | artifacts/url-rebuild-dev-1/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-rebuild-dev-1-model/manifest.json) |
| url-rebuild-dev-2-model | artifacts/url-rebuild-dev-2/model.joblib | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/url-rebuild-dev-2-model/manifest.json) |
| phase-c2-catboost-structural-v1 | artifacts/phase-c2/catboost-structural-v1.cbm | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c2-catboost-structural-v1/manifest.json) |
| phase-c4-urlbert-finetuned-v1 | artifacts/phase-c4/urlbert-finetuned-v1.safetensors | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c4-urlbert-finetuned-v1/manifest.json) |
| phase-c8-urlbert-control-v1 | artifacts/phase-c8/urlbert-control-v1.safetensors | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c8-urlbert-control-v1/manifest.json) |
| phase-c8-urlbert-mixture-v1 | artifacts/phase-c8/urlbert-mixture-v1.safetensors | [Manifest](https://dagshub.com/l232509/threatlens-url-artifacts/src/main/s3/threatlens-url-artifacts/research-v1/models/phase-c8-urlbert-mixture-v1/manifest.json) |
| original-urlbert | Missing original fitted logistic head | INCOMPLETE |

## Final interpretation

Source-diverse URLBERT is the high-recall research priority. The original frozen hostname + path hybrid remains the low-warning reference. Neither source-diverse candidate passed the historical 0.1% false-warning advancement rule. Independent prospective validation remains unavailable, and the saved deployment cutoff remains 0.9929373059643841.

## Verification corrections and limitations

The high-recall research preference is a change in research emphasis. It does not retroactively pass the frozen advancement rule. The missing Original URLBERT head remains incomplete. Artifact inspection found additional structural baselines and lexical variants beyond the ten principal architectures. These are preserved as historical candidates with adjacent manifests where available. The summary does not claim that every historical model has the same training population, calibration procedure, or measured uncertainty. Local serialization inspection succeeded, but the earlier TF-IDF bundle emitted a scikit-learn version warning in the later runtime. Use its original pinned environment.

Model-only checkpoints need the published Python architecture, normalization, tokenizer and config. The private DagsHub catalog stores content-addressed objects once and model manifests reference them. The URLBERT publisher declares Apache-2.0 at revision 020744435b3be870dabb2bba0b41237bea69b84b. Local historical bytes are identified separately by hashes. [Publisher model](https://huggingface.co/CrabInHoney/urlbert-tiny-v6) · [Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0)

The C.12 follow-up used a capped exact index lookup for redirect evidence. That technical evidence does not establish same-capture timing, independent benign labels, or a population supply estimate. It remains a NO-GO for full calibration intake.
