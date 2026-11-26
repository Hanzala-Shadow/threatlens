# Phase C.8 — Preregistered historical two-publisher experiment

## Question and fixed arms

Test whether replacing part of a PhiUSIIL training sample with PhreshPhish improves transfer for the same URL-only model. This compares publisher mixtures. The PhreshPhish release does not identify its collection channel per row.

| Arm | PhiUSIIL benign / phishing | PhreshPhish benign / phishing | Total |
|---|---:|---:|---:|
| Control | 50,000 / 50,000 | 0 / 0 | 100,000 |
| Mixture | 25,000 / 25,000 | 25,000 / 25,000 | 100,000 |

Use the Phase C.4 URLBERT checkpoint and tokenizer, CLS plus masked mean pooling, a linear head, seed 42, AdamW at 2e-5 with weight decay 0.01, maximum 512 tokens, batch 64 and three epochs. Select the minimum pooled binary log loss on the same development rows, resolving ties by the earliest epoch. Hold initialization, update count, preprocessing and checkpoint selection fixed. The mixture's PhiUSIIL rows are a subset of the control.

## Frozen row assignment

- Reuse only the Phase C.1 fit, development, calibration and external selection assignments from PhiUSIIL or the named external datasets. Preserve the official publisher test partition and the prospective final evaluation.
- Use only the Phase C.7 retained official PhreshPhish train rows. Split by a domain hash salted with `phase-c8:42:domain:`, using the first eight hex digits modulo 100. Assign buckets 0–24 to the calibration pool, 25–34 to development, and 35–99 to fit. This applies across classes. This is a historical domain-disjoint design. PhiUSIIL lacks verified row-level dates, so it cannot support a temporal holdout claim.
- Rank eligible rows by SHA-256 of `phase-c8:42:row:` plus normalized URL. Break a hash tie by source file then row pointer. Draw the arm counts above within each source and label, and use the first 25,000 control rows per class as the shared anchor. The shared development set uses all Phase C.1 development rows plus 6,000 PhreshPhish rows per class. The shared calibration set uses all 18,076 Phase C.1 calibration negatives plus 18,076 eligible PhreshPhish negatives. Report counts before and after selection. A shortfall blocks fitting under this version.
- Evaluate only on the fixed Phase C.1 URL-Phish v2 and Hannousse historical selection rows. Recheck domain, exact normalized URL, and scheme/root-equivalent URL intersections across experiment roles, using the canonical normalizer and pinned domain grouper. Record structure and date coverage by arm and source.

## Evaluation and advancement

On the same shared calibration negatives, derive each arm's cutoffs at nominal 0.1% and 0.01% benign warning budgets. As in Phase C, exclude the full boundary tie. Use the lower recall across URL-Phish v2 and Hannousse at the nominal 0.1% calibration operating point as the primary endpoint. The mixture advances within development only if it exceeds control worst-source recall and each source's realized warning rate is at most 0.1%. Report the paired domain bootstrap intervals, AUC, warning and catch counts, and root/deep breakdowns. Report 0.01% secondarily and retain the existing INCONCLUSIVE feasibility designation where fewer than 10,000 benign rows are available. Report the frozen hybrid separately as a reference using the same calibration population and also report its deployed cutoff as a fixed reference.

## Integrity gate

Verify full original publisher SHA-256 and byte length for all 56 train shards. Verify every projected row against the columns read from those authenticated bytes, excluding HTML from local retained data. Independent projection hashes alone certify local reproducibility. Until the original-file verification and projection parity checks pass, the split manifest is frozen for planning and fitting is blocked. Record any failure as a reproducible audit finding with shard name and reason. The release's official test partition and the prospective final evaluation stay sealed. Deployed hybrid cutoff is 0.9929373059643841.
