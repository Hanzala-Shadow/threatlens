# Message and image service

Owner: Hanzala Ahsan. Contract: 1.0. Python: 3.11. Port: 8011.

The standalone service scores text and email, extracts HTTP(S) destinations, reads PNG/JPEG images with PaddleOCR, and decodes QR codes with OpenCV. It never follows extracted links. URL scoring belongs to the URL service. Current model results and release status are in [repair validation](reports/repair-validation.md).

## Development

Run from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r message/requirements-dev.lock
python -m pytest
python -m ruff check .
```

`requirements-dev.lock` covers service development, grouping tests, fixtures, and linting. It does not download model weights. The dependency environments are:

| Lock | Purpose |
| --- | --- |
| `requirements.lock` | Sparse-model service dependencies |
| `requirements-training.lock` | Sparse training, DVC, and MLflow |
| `requirements-ocr.lock` | PaddleOCR and CPU PaddlePaddle |
| `requirements-colab.lock` | Sparse training, OCR, and verification together |
| `requirements-semantic.lock` | Colab environment including the frozen multilingual encoder |

Each `.in` declares direct versions and each `.lock` pins the resolved environment. Regenerate with `uv pip compile --python-version 3.11 <input> -o <lock>` and verify compatibility. Keep `pathspec==0.12.1` for DVC 3.64.0. OpenCV uses the contrib distribution required by PaddleOCR's pinned PaddleX dependency; do not install another OpenCV wheel alongside it. Linux may need `libgl1` and `libglib2.0-0`.

## Training in Colab

Keep the output-free [training notebook](train_colab.ipynb) in the primary Google account. The approved FAST student account can run a private working copy for the T4 fit stage; CPU verification can run in the primary account. Create a source-only bundle from the committed feature branch:

```bash
git bundle create /tmp/threatlens-source.bundle feature/message-image
```

Upload that bundle to Colab as instructed by the notebook. The notebook clones a clean checkout, creates an isolated Python 3.11 environment, restores explicit private DVC snapshots, and runs long jobs in active cells. It limits installation concurrency to reduce temporary disk usage. Keep raw data, captures, predictions, caches, and weights in Colab/private DagsHub. Export only the notebook's small aggregate-metadata archive to this checkout.

GPU use covers supervised encoder adaptation and subsequent feature extraction. Logistic Regression fitting and verified service inference use CPU. The adapted encoder is frozen during the downstream candidate comparison. Its pinned revision, licence, file checksums, preprocessing checksums, and dependency versions are recorded in the model manifest. Inference loads verified local files only.

The notebook runs three explicit stages. Use CPU for `prepare`, a T4 for `fit`, and CPU for `verify`. Commit each printed checkpoint receipt and DVC pointer before switching runtimes, then upload a new source bundle and restart the notebook from its first cell. This avoids holding GPU allocation during long CPU verification and preserves fitted weights if a runtime disconnects.

- `prepare` restores all earlier protected snapshots, reserves the then-unscored financial source, regroups the prior fitting pool, and backs up input data and the reserved cohort.
- `fit` restores those inputs, adapts the pinned encoder, verifies GPU/CPU parity, and backs up the encoder. It then fits the declared classifier grid, saves the selected pipeline before test scoring, and backs up that fitted checkpoint. A stored encoder can be reused without repeating its GPU adaptation.
- `verify` restores the fitted checkpoint and exact inputs, finishes internal evaluation without refitting, backs up the internal result, and runs every unchanged regression, the newly reserved source, OCR, and service proof. Full publication follows completed verification.

The principal stage commands are:

```bash
python -m message.bangladesh_validation prepare --root data/bangladesh-external-0.14.0 --base data/contact-0.13.0
python -m message.intent_data --root data/intent-0.14.0 --base data/contact-0.13.0 --malawi data/malawi-external-0.13.0 --reserved-reference data/bangladesh-external-0.14.0/messages.csv
python -m message.finetune --data data/intent-0.14.0 --base artifacts/multilingual-encoder --output artifacts/adapted-encoder-0.14.0 --epochs 2 --batch-size 32 --contact-independent
python -m message.train --broader --contact-independent --defer-evaluation --data data/intent-0.14.0 --encoder artifacts/adapted-encoder-0.14.0 --output artifacts/message-0.14.0 --version message-0.14.0
python -m message.train --complete-evaluation --data data/intent-0.14.0 --output artifacts/message-0.14.0
python -m message.verify_repair --model artifacts/message-0.14.0 --data data/verification-0.14.0 --output artifacts/verification-message-0.14.0
```

Use the notebook for the intervening checksum/parity checks, hidden credential prompts, `message.checkpoint` backups, separate verification copy, Indian/English/Malawian regression copies, fresh-source gate, actual OCR/service proof, and final publication. Pending internal checkpoints cannot be used for normal inference or published as completed model runs. Resuming internal evaluation verifies the original snapshot and preserves the selected pipeline and threshold; it refuses to replace the first metrics.

Use a fresh directory and version for each experiment. Preparation and evaluation refuse to overwrite previous cohorts or predictions. Training requires a committed working tree and records its exact commit. The original input snapshot remains unchanged; verification writes into a separate copy. The notebook also checks GPU/CPU encoder agreement, retention of long-message tail requests, and CPU batch-order equivalence.

### Selection and leakage controls

Version 0.11.0 replaces the earlier flawed authored controls with 44 complete notification families. Each ordinary receipt and its fraudulent-request variant forms a matched pair, including identical neutral URLs/help numbers. Retain at most ten pairs per family. Link whole families to one partition while preserving existing template links transitively. If any family member overlaps a protected reference, quarantine the entire family. These authored controls are training diagnostics.

The declared grid compares four sparse word/character configurations (C=1 or 4, unweighted/balanced classes) and six frozen-encoder configurations (C=0.1, 1 or 4, unweighted/balanced classes), with the declared weak conversation negatives. Features, coefficients, candidate selection, and thresholds use training/development groups only. Selection first requires every declared development population to pass its targets, then ranks by weakest-population F1, aggregate F1, precision, and threshold. A failed development gate saves selection evidence without scoring test or external sets or creating a model artifact.

NUS conversations and FinEE transaction notifications use assumed-benign training labels with weight 0.5. Each source has a separate development false-positive gate; neither enters gold validation/test. Version 0.12.0 preserves the paired-family gold splits and adds only unoverlapped weak training/development groups. Source labels and weighting are documented in [data provenance](../data/README.md). The previously observed Roman Urdu benchmark was explicitly retired into training/development in 0.8.0. Its full-corpus fitting score is not acceptance evidence. All other reserved external cohorts and the entire 0.9.0 test remain excluded from fitting and threshold selection.

The selected model combines full-message word/character features with frozen multilingual head/tail embeddings when that candidate wins. Semantic windows cover the first and last 126 wordpieces; lexical features retain the full message. Semantic coverage of long-message middles is limited. Sparse winners carry no encoder assets.

### Encoder adaptation and contact formats

The 0.12.0 diagnosis exposed URL/contact shortcuts and errors on generic receipt wording. Version 0.13.0 keeps the gold splits unchanged and applies one deterministic format variation to each weak FinEE parent. The original body stays intact: 20% retain their plain format, 40% receive an inert URL, 20% an information-desk number, 10% an email, and 10% a long reference ID. Parent links survive regrouping and quarantine. Whole weak groups are split again; their earlier development role was never independent acceptance. Each resulting weak source has a separate false-positive gate.

Encoder adaptation uses only the checksum-verified training split, source confidence weights, and weighted class balancing. Settings are fixed before scoring: two epochs, batch size 32, AdamW, encoder learning rate 2e-5, head rate 5e-3, weight decay 0.01, 10% linear warmup then linear decay, seed 43, and CUDA float16 autocast with gradient scaling. Saved parameters are float32. The lowest gold-development head cross-entropy chooses between the two checkpoints. No test or external predictions enter adaptation or checkpoint selection. Downstream Logistic Regression still uses the declared ten-candidate development grid.

The training-only label head and its history stay in the separately tracked encoder-provider directory. The inference bundle contains the required encoder files and manifest. Adapted weights must prove the same processed, split-manifest, and training-file hashes as downstream fitting. Differentiable pooling is checked against the unchanged inference implementation, followed by GPU/CPU parity on the saved assets.

The frozen 0.12.0 contact diagnosis can be reproduced without changing its predictions:

```bash
python -m message.contact_diagnostics --model artifacts/message-0.12.0 --verification artifacts/verification-message-0.12.0 --data data/verification-0.12.0 --indian data/indian-external-0.12.0 --output artifacts/contact-diagnosis-reproduction.json
```

### Verification and acceptance

The approved provisional targets in [acceptance.json](acceptance.json) are precision at least 90%, recall at least 85%, and legitimate-message false positives at most 5%. Report denominators and confusion matrices for each cohort. Undefined ratios remain null. ExAIS is negative-only, so its applicable gate is false-positive rate.

Verification reloads the saved artifact and reproduces its recorded internal test and email/SMS channel metrics. It separately checks current financial, notification, and Roman internal subsets; financial text and actual PaddleOCR output; historical email/SMS and regional regressions; previous internal test; ExAIS negatives; and the unchanged Indian cohort. Indian regression copies must prove that the current training manifest explicitly protects that frozen cohort. Original source labels and cohort membership stay unchanged.

The original English cohort is also preserved as an observed regression. A fresh post-fit check freezes human-translated English SMS from the separate Malawian source against the selected model and threshold. Group overlap quarantine precedes all predictions. The combined cohort, balanced-source population, and negative-only telecom population have separate gates. Its broader fraud labels and translation limitations are documented in the data provenance.

The 0.13.0 Malawian check failed and is now observed regression evidence. The 0.14.0 experiment uses separately checksummed contact-independent features and new complete-group partitions of the prior fitting pool. Old gold validation/test and every external cohort remain protected; the 0.13.0 internal test also has a separate regression gate. Use the three-stage notebook and commands above so the additional Bangladesh source is reserved before fitting and every fitting stage is backed up.

Regrouping addresses new feature collisions before fitting. It does not remove failing evaluation messages or establish successful generalization. The encoder starts again from the immutable pretrained base; previous fitted weights are not reused for the newly partitioned corpus. Source-weight policies, development gates, and the ten-candidate comparison stay fixed.

Model artifacts record the pipeline checksum, threshold, positive class, data/split/lock hashes, fitted source commit, environment, signature, selection evidence, test metrics, and latency. Encoder models additionally check every encoder file and exact inference dependency version before deserialization. Optional length-sorted batch scoring restores original output order; the notebook verifies agreement against ordinary CPU scoring before using it for bulk external text.

Observed external sets are regression evidence for later development. A passing regression does not establish absence of overfitting. Source rights, independent human label review, and genuine-device captures remain requirements before team handoff and deployment. Earlier failures and affected internal control results are preserved in [repair validation](reports/repair-validation.md), [additional-source validation](reports/external-validation.md), and the versioned JSON reports.

### Conservative threshold study

The 0.15.0 study reuses the frozen 0.14.0 pipeline and encoder bytes. It changes only the alert threshold, using gold development and the existing weak diagnostic; no test or external predictions enter selection. The fixed policy is [calibration-0.15.0.json](calibration-0.15.0.json). It retains the agreed precision/recall gates and uses a stricter 0.5% development false-positive budget for every explicit population. Weak-source gates remain separate. Rank feasible thresholds by weakest-population recall, overall recall, precision and threshold. If none passes, save the failed selection without a model or held-out evaluation.

Precision at 1%, 5% and 10% phishing frequency is a sensitivity diagnostic only. These are not estimated deployment rates, selection objectives, or replacements for observed acceptance metrics. Near-boundary GPU development scores are checked on CPU before freezing the threshold. The parent model remains unchanged, and the new artifact records parent checksums, code/policy hashes, development hashes and freeze time. This study failed development selection: zero feasible thresholds, no model created, and no test or external scoring. Its report and private archival receipt are preserved in `message/reports/`.

```bash
python -m message.calibration --base artifacts/message-0.14.0 --data data/intent-0.14.0 --output artifacts/message-0.15.0 --policy message/calibration-0.15.0.json --device cuda
```

## Frozen inference-feature trial

The 0.16.0 experiment keeps the complete 0.14.0 training, development, test, weak-diagnostic and protected external snapshots unchanged. It replaces the adapted sentence embedding with a pinned multilingual MNLI/XNLI classifier. Six fixed hypotheses describe sensitive-code requests, conditional payments, account threats, completed transactions, security warnings and ordinary communication. Head/tail inference features retain three-class probabilities and tail evidence. They are features for the fitted classifier, not phishing verdicts.

Compare twelve declared downstream candidates: inference features alone or with the unchanged contact-independent word/character features, C in 0.1/1/4, and unweighted/balanced classes. Both families share the same cached GPU features. Only training labels fit the classifier; only the existing gold and weak development gates choose the candidate and threshold. The agreed acceptance targets and selection ranking remain unchanged. If no candidate passes, preserve the failed selection without a model or test/external scoring. Freeze the selected pipeline and privately back it up before internal evaluation.

Threshold candidates lie between distinct development scores. Before freezing each candidate, rescore development/diagnostic cases within 0.0002 of its threshold on the deployment CPU and repeat selection until all boundary cases are checked. Refuse excessive boundary sets or GPU/CPU score differences above 0.0002. This numerical check uses no test or external labels and cannot change the acceptance targets.

The provider is [MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli), revision `0a71e92a985b6e1ad1828cf67ce9c459639c1dca`, publisher MIT licence. Download only the declared Safetensors/tokenizer/configuration/card files in Colab. Runtime inference uses checksum-verified local files and disables remote code. Provider pretraining, multilingual performance and label reliability remain limitations to verify. All earlier independent sources, including Bangladesh, remain observed regression evidence; a later independent check must use an additional frozen source.

```bash
python -m message.nli_features --output artifacts/nli-encoder-0.16.0
python -m message.train --broader --contact-independent --defer-evaluation --data data/intent-0.14.0 --nli-encoder artifacts/nli-encoder-0.16.0 --output artifacts/message-0.16.0 --version message-0.16.0
```

The first frozen 0.16.0 fit selected the combined inference/lexical features with C=4 and balanced classes. Its development precision is 99.63%, recall 98.52% and legitimate false-positive rate 0.98% on 4,909 rows. The selected threshold is `0.5470898012926098`, and pipeline SHA-256 is `949a0382ef6d63f29559032fdd5c8dca0c9c522316a2d942fc1ab20450ded932`. Its completed internal and financial/OCR checks passed, as did the actual CPU service proof. Multiple external regressions and the separate NEST email/OCR check failed. The model remains rejected. The fit manifest, twelve candidate results, environment, signature and receipt were preserved before held-out scoring; completed evidence and private publication receipts are in `message/reports/repair-0.16.0-*`.

Offline verification can explicitly use `--evaluation-device cuda` for `message.train --complete-evaluation`, and `--device cuda` for the cohort validators. Service inference defaults to CPU. GPU evaluation retains the frozen threshold, rescores near-boundary cases on CPU, bounds fallback work, and refuses disagreement above 0.0002. Reports record the backend and fallback counts. Internal latency is measured on CPU even when bulk test scoring uses the GPU. Run the actual CPU service proof separately; accelerated validation does not substitute for it.

The next provider comparison, 0.17.0, uses [multilingual mDeBERTa-v3-base MNLI/XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) at revision `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` (publisher MIT licence). It keeps the six hypotheses, feature aggregation, 256-token head/tail protocol, twelve classifier candidates, original 0.14.0 input bytes and all acceptance gates. The only provider changes are the larger pretrained model/tokenizer and a fixed pair batch size of 16. Inference explicitly uses float32; the publisher warns against FP16 for this model. Repeated normalized inputs are evaluated once in token-length order, then every original row is restored with its unchanged training weight. This reduces duplicate computation and padding; verify cached/uncached feature parity before fitting. Both the unchanged feature module and the new provider module are checksum-bound before model deserialization. Check actual CPU latency and GPU/CPU parity. A larger model is an experiment, not an accuracy claim.

NEST was first scored with 0.16.0 and failed. It is observed regression evidence for later trials. Its original 145 bodies, 80 renderings, labels and first predictions must remain preserved. No NEST examples enter the unchanged fitting snapshot. New independent acceptance requires a further reserved source. Provision the larger provider with `python -m message.nli_deberta --output artifacts/nli-encoder-0.17.0`, then use the existing deferred-fit command with that provider and version. Preserve a failed development selection without test/external scoring.

The separately reserved PhishFuzzer check selects only publisher-marked manual, human-created English seeds. Its exact label and provenance policy is in [data provenance](../data/README.md). Preparation requires a frozen pipeline and the unchanged protected fitting/reference snapshots, including NEST. It rejects changed inputs and refuses to replace the first cohort or predictions. Keep its source JSON in Colab/private storage. Its results cannot select the classifier or threshold.

```bash
python -m message.phishfuzzer_validation prepare --root data/phishfuzzer-external-0.17.0 --model artifacts/message-0.17.0 --training-data data/intent-0.14.0 --source-file data/reserved-phishfuzzer-0.17.0/source.json
python -m message.phishfuzzer_validation evaluate --root data/phishfuzzer-external-0.17.0 --model artifacts/message-0.17.0 --training-data data/intent-0.14.0 --output artifacts/verification-message-0.17.0/phishfuzzer.json --suite artifacts/verification-message-0.17.0/summary.json --device cuda
```

The 0.17.0 SMS regression failed recall at 75.73%; the separate negative-only corpus produced 20.87% false positives. This model is rejected regardless of later checks. Preserve its remaining first results and leave the manual-email source unscored.

The 0.18.0 repair returns to the original pinned MiniLM NLI weights and replaces the six compound hypotheses with eight short statements in `nli_statements.py`. Their wording was studied on authored diagnostics before the 0.17.0 external results. It retains contact-independent preprocessing, 256-token head/tail inference, float32, a fixed pair batch of 32, relation aggregation, training weights, the twelve development candidates and all numerical gates. The fitting snapshot stays byte-identical to 0.14.0. Shorter statements are a feature experiment; they do not establish accuracy.

The provider and base feature code are bound to the model before deserialization. Provision from the verified 0.16.0 provider, verify cache/order parity and back up its pointer before fitting. CUDA fitting requires actual CPU/GPU parity; the explicitly selected CPU path uses CPU features and development scores throughout. The reserved-cohort argument verifies the unchanged fitting and reference hashes and rejects a cohort with existing predictions. Its evidence is stored in the fit manifest. Never add reserved messages to fitting or threshold selection.

```sh
python -m message.nli_statements --base artifacts/nli-encoder-0.16.0 --output artifacts/nli-encoder-0.18.0
python -m message.train --broader --contact-independent --defer-evaluation --fitting-device cpu --data data/intent-0.14.0 --nli-encoder artifacts/nli-encoder-0.18.0 --reserved-cohort data/phishfuzzer-external-0.17.0 --output artifacts/message-0.18.0 --version message-0.18.0
```

Save the first selection before internal scoring. Complete the existing regression suite before binding and scoring the reserved manual-email cohort for a candidate that passes those checks. Independent human review and genuine device screenshots remain outstanding.

The [first 0.18.0 CPU selection](reports/repair-0.18.0-fitting.json) completed with the original fitting source `06c620e712310ee5d001443af088cca64574afc8`. It selected NLI plus lexical features, C=4 and unweighted classes at threshold `0.7956291762774095`. The [pre-test checkpoint](reports/repair-0.18.0-checkpoint-fit.json) stores the exact model and original input pointers privately. Development precision, recall and false-positive rate are 99.91%, 95.53% and 0.23%; these are selection results, not independent acceptance.

The [first internal result](reports/repair-0.18.0-metrics.json) is 99.49% precision, 89.31% recall and 0.49% false positives across 2,943 messages. Both email and SMS channels pass the provisional internal targets. Actual Colab CPU latency across 500 single-message calls was median 204.33 ms and p95 2,433.88 ms. The [internal checkpoint](reports/repair-0.18.0-checkpoint-internal.json) preserves the unchanged model and first metrics before external scoring. External regression, independent acceptance and service verification remain pending.

The [0.18.0 model run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/2/runs/40325eb23b40489ab2f98308335f4495) records these internal metrics with acceptance explicitly pending external verification. The [tracked-model checkpoint](reports/repair-0.18.0-checkpoint-tracked.json) preserves its private DVC pointer and logs a recoverable receipt in that same run. Tracking did not change the classifier, threshold or first internal evidence.

The ongoing regression suite reproduced the saved internal result exactly. The [first financial check](reports/repair-0.18.0-financial.json) passed on 431 text messages and 120 controlled screenshots, with 100% precision and recall and no false positives. Its [private stage receipt](reports/repair-0.18.0-checkpoint-base-financial.json) preserves the original report and predictions; the current verification pointers also include three completed internal subsets. All five original aggregate files were retrieved through their committed private DVC pointers and checked against their file hashes. These controlled/observed checks do not replace independent acceptance. Remaining cross-source results are pending.

The resumed [legacy email regression](reports/repair-0.18.0-email.json) passes with 97.75% precision, 91.58% recall and 0.22% false positives. The [legacy SMS regression](reports/repair-0.18.0-sms.json) fails recall: 97.12% precision, 72.04% recall and 0.23% false positives across 5,349 messages. Version 0.18.0 therefore fails the agreed cohort requirements. Remaining diagnostics continue with its frozen pipeline; the separate 175-message manual-email set stays unscored. Original reports and private prediction checkpoints are preserved before any further repair.

The [ExAIS negative-only check](reports/repair-0.18.0-exais.json) also fails: 437 of 2,391 legitimate messages were flagged, a false-positive rate of 18.28% against the 5% ceiling. The preserved [previous internal group test](reports/repair-0.18.0-previous_internal.json) passes at 99.64% precision, 88.18% recall and 0.48% false positives. Internal performance does not override either external failure.

The completed [base summary](reports/repair-0.18.0-base-summary.json) preserves those failures and the passing contact-internal check. The subsequent [Indian regression](reports/repair-0.18.0-indian.json) fails at 79.51% precision, 77.81% recall and 26.20% false positives; [English recall](reports/repair-0.18.0-english.json) also fails at 76.11%. Original reports, cohort membership and private prediction checkpoints remain unchanged.

The completed [first regression suite](reports/repair-0.18.0-summary.json) rejects 0.18.0. Malawian, Bangladeshi and NEST text/OCR checks also fail, with all subgroup results retained in [repair validation](reports/repair-validation.md). The final private checkpoint preserves all original reports and predictions. Verification did not change the model or threshold, and the 175 reserved manual-email bodies remain unscored. Further fitting uses training/development data; integration and deployment remain pending.

### Nonlinear classifier trial

The [0.19.0 protocol](nli_histogram_policy.json) compares twelve shallow histogram classifiers on the unchanged forty cached NLI features. It retains the original fitting/development snapshots, source weights, development gates and unscored-source exclusions. Fixed tree depth, regularization and class-weight choices replace the previous linear classifier. Random-row early stopping is disabled. All twelve candidates subsequently failed development gates; the [original selection](reports/repair-0.19.0-selection.json) and [private checkpoint](reports/repair-0.19.0-checkpoint-development.json) preserve that result. No 0.19.0 model was created and no held-out data were scored.

After restoring the verified private cache and unchanged provider in Colab CPU, run from its clean committed checkout:

```bash
python -m message.train --broader --contact-independent --defer-evaluation --fitting-device cpu --nli-histogram --data data/intent-0.14.0 --nli-encoder artifacts/nli-encoder-0.18.0 --nli-cache artifacts/nli-cache-0.18.0 --reserved-cohort data/phishfuzzer-external-0.17.0 --output artifacts/message-0.19.0 --version message-0.19.0
```

This mode requires the verified cache, reserved-source evidence and deferred evaluation. A failed development grid writes selection evidence without creating a model or scoring held-out data. Commit and privately back up any selected pipeline before internal evaluation. Its manifest binds the classifier implementation, fixed parameters and protocol. Earlier artifacts and their first evaluation files remain unchanged.

### Lexical and NLI blend trial

The [0.20.0 protocol](nli_blend_policy.json) retains lexical features alongside the same forty NLI columns. It compares twelve fixed convex blends: histogram weights 0.1, 0.25 or 0.5, linear C of 1 or 4, and unweighted or balanced classes. The histogram component has depth 3 and L2 regularization 10; both components receive unchanged source-confidence weights. There is no fitted meta-classifier. Only training/development data choose the candidate and threshold; observed regressions and the reserved source remain excluded.

```bash
python -m message.train --broader --contact-independent --defer-evaluation --fitting-device cpu --nli-blend --data data/intent-0.14.0 --nli-encoder artifacts/nli-encoder-0.18.0 --nli-cache artifacts/nli-cache-0.18.0 --reserved-cohort data/phishfuzzer-external-0.17.0 --output artifacts/message-0.20.0 --version message-0.20.0
```

The completed [0.20.0 fitting report](reports/repair-0.20.0-fit-fitting.json) selects a 0.1 histogram contribution with C 4 and unweighted classes. Its [frozen private checkpoint](reports/repair-0.20.0-checkpoint-fit.json) precedes all held-out inference; development gates alone do not establish acceptance. The [internal checkpoint](reports/repair-0.20.0-checkpoint-internal.json) passes aggregate and channel gates at 99.56% precision, 88.52% recall and 0.42% false positives; independent verification remains pending.

The [fresh recovery proof](reports/repair-0.20.0-recovery.json) verifies the frozen model, OCR assets, protected references and unchanged unscored reservation before regression verification.

Fit only from a clean committed checkout in Colab CPU. Preserve and back up the selection before internal evaluation. A failed development grid creates no model. Cloud implementation checks also require the official Ubuntu `fonts-dejavu-core` package for the controlled image fixtures; install it before running those checks when the DejaVu font is absent.

Both Google accounts exhausted GPU quota after 0.17.0. CPU fitting is authorized in Colab. `--fitting-device cpu` is supported for the short-statement NLI provider; its reports explicitly record CPU feature extraction, classifiers and development scoring. It retains the same midpoint threshold search and acceptance gates. Other historical provider workflows keep their existing CUDA behavior. The first 0.17.0 summary and fourteen original report files were recovered with matching hashes after runtime termination; the publication notice records missing evidence without rerunning evaluations.

For later CPU trials, `message.nli_cache` can persist the same frozen features in private storage. It validates the original data and provider, scores only training, gold development and weak development messages, and writes checksummed shards in global token-length order. Chunk boundaries preserve the fixed 32-pair batching. Resume requires identical inputs, code, device and chunk size; completed matrices restore duplicates and original row order. No test or external messages are embedded. The cache stores neither labels nor fitted classifiers, and does not establish model accuracy.

```sh
python -m message.nli_cache --data data/intent-0.14.0 --encoder artifacts/nli-encoder-0.18.0 --output artifacts/nli-cache-0.18.0 --device cpu
```

Pass `--nli-cache artifacts/nli-cache-0.18.0` to a later CPU statement-provider fit with a fresh model output directory. Loading verifies every matrix and binds the cache manifest in the fitting report; the twelve candidates, training weights, development thresholds and acceptance gates stay unchanged. Cache preparation runs separately from active fitting. Keep matrices and partial shards in Colab/private DVC, with checkpoint receipts in a separate MLflow preparation run. Never log them as validation results or alter the source of an active fit.

The [real CPU parity check](reports/repair-0.18.0-cache-parity.json) compared three training shards containing 66 distinct inputs, two gold development inputs and four weak development inputs with ordinary embeddings. Every feature agreed exactly. Fixture tests also verify identical candidate scores and threshold selection, resume after interruption, changed-input rejection and corrupted-array rejection. These checks validate cache mechanics, not model accuracy.

The [initial preparation checkpoint](reports/repair-0.18.0-cache-checkpoint-initial.json) preserves the first 8,192 training inputs. The current pointer now selects the [complete checkpoint](reports/repair-0.18.0-cache-checkpoint.json): 57,356 training rows, 4,909 gold development rows and 10,930 weak development rows, each with 40 features. The [manifest](reports/repair-0.18.0-cache-manifest.json) binds all inputs, dependencies and shard checksums. [Fresh recovery](reports/repair-0.18.0-cache-recovery.json) downloaded all 74 files into a separate empty Colab DVC cache and verified every shard and completed matrix. Only 11,647 bytes of receipts and manifests were transferred to the laptop.

The separate [MLflow preparation run](https://dagshub.com/Hanzala-Shadow/threatlens.mlflow/#/experiments/3/runs/a010d0cd247a4402b31937f3272c7534) is finished and contains no accuracy metrics. Each stage receipt follows successful DVC synchronization and temporary storage-credential removal. No test or external inputs were embedded. The original 0.18.0 fit ran separately without this persistent cache; the recovered cache is available for later CPU trials with the unchanged fingerprint.

After internal evaluation, track the frozen model once. Back up each completed verification stage before continuing to another source. `--additional-data` includes the stage's private inputs, predictions and aggregate reports; `--log-receipt` saves its DVC pointers in the existing model run after storage synchronization and credential cleanup. It checks the model version, fitted source, dataset and threshold against that run. New runs also record the pipeline hash. A tracking outage leaves the uploaded stage and local receipt available, and the receipt is printed before the tracking call.

```sh
python -m message.checkpoint --data data/intent-0.14.0 --model artifacts/message-0.18.0 --additional-data data/verification-0.18.0 artifacts/verification-message-0.18.0 --output artifacts/checkpoint-regression-base-message-0.18.0.json --log-receipt
```

Use a new receipt name for every completed stage and keep credentials in temporary hidden runtime prompts. Checkpointing preserves evidence; it does not approve numerical accuracy or release.

For the base regression suite, `--checkpoint-stages` snapshots each completed cohort and its private predictions before continuing. Use a fresh verification copy of the fitting data and a model already recorded in MLflow. A failed checkpoint stops the run, preserving the first reports; do not overwrite them on retry.

```sh
python -m message.verify_repair --model artifacts/message-0.18.0 --data data/verification-0.18.0 --output artifacts/verification-message-0.18.0 --device cpu --checkpoint-stages
```

For the interrupted 0.18.0 run, restore its committed verification pointers and use `--resume-evidence message/reports/repair-0.18.0-pause.json` with that command. The [fresh CPU recovery proof](reports/repair-0.18.0-resume-recovery.json) confirms the original five report files, private predictions and 30 protected references were recovered unchanged. Continuation validates stored scores without repeating completed inference. Partial or unexpected first evidence requires checkpoint reconciliation before any further scoring.

The new threshold must be frozen before observing the reserved Bangladesh source. If that ordering cannot be established, treat its results as observed regression and reserve a further independent source. Reused pipeline scores may be assessed under the new threshold only with exact pipeline/encoder equality and matching cohort, label and prediction checksums. Reuse does not make an observed cohort independent again.

## Private storage and experiment tracking

MLflow: `https://dagshub.com/Hanzala-Shadow/threatlens.mlflow`. Model experiments: `message-baseline`, `message-broader-training`, and `message-validation`. The separate `message-feature-preparation` experiment stores cache preparation and recovery evidence without model accuracy metrics.

DVC remote: `dagshub`; URL: `s3://dvc`; endpoint: `https://dagshub.com/Hanzala-Shadow/threatlens.s3`. Git contains pointers and aggregate reports. DVC contains private data, predictions, captures, model and OCR assets. MLflow contains run metadata and sanitized evidence; encoder weights remain in DVC to avoid duplicate uploads.

The notebook requests the approved DagsHub token through a hidden prompt, passes it only to child-process runtime authentication, publishes the run and evidence, pushes DVC objects, and checks cloud synchronization. It then retrieves the complete model into an empty temporary cache and verifies its checksum and inference. Temporary `.dvc/config.local` credentials and child environment variables are removed afterward. No credentials belong in notebook source, outputs, Git, or MLflow. See the [DagsHub DVC documentation](https://dagshub.com/docs/integration_guide/dvc/).

## Run the experimental service

Run in the verified Colab environment after restoring a trusted model that has completed internal evaluation and the OCR assets. A semantic model needs `requirements-semantic.lock`; the smaller sparse-model lock is insufficient. These commands do not approve the artifact for integration or deployment:

```bash
export MESSAGE_MODEL_DIR="$PWD/artifacts/message-0.13.0"
export JOBS_ROOT="$PWD/jobs"
export OCR_DET_DIR="$PWD/artifacts/ocr/PP-OCRv5_mobile_det"
export OCR_REC_DIR="$PWD/artifacts/ocr/en_PP-OCRv5_mobile_rec"
python -m uvicorn message.app:app --host 127.0.0.1 --port 8011
```

There are no downloads during requests. Only load trusted configured artifacts; do not accept uploaded model files. A checksum detects corruption, not a maliciously substituted trusted manifest. Missing model/image dependencies make `/healthz` return 503. Useful text or QR extraction can still return a partial result when scoring or OCR fails. Blank images and missing files never become low-risk results.

```bash
curl -sS http://127.0.0.1:8011/healthz
curl -sS http://127.0.0.1:8011/v1/message/analyze \
  -H 'Content-Type: application/json' \
  --data-binary @contracts/examples/message-request.json
```

Responses use the exact versioned contract and finite scores. An unavailable model returns `status=partial`, `message_score=null`, retained text/links, and a warning. File fixtures belong at `JOBS_ROOT/<job_id>/<artifact_id>` using the contract example IDs. `message.proof` starts the real service and checks text, HTML email, screenshot/QR, QR-only partial results, blank images, and missing files. Stop any existing service on port 8011 first.

## Image behavior

PaddleOCR 3.3.2 uses `PP-OCRv5_mobile_det` and `en_PP-OCRv5_mobile_rec`, CPU with two threads, no automatic rotation, unwarping, or text-line orientation. Provisioning records checkpoint hashes. Pixel coordinates refer to the original decoded raster without EXIF rotation. Polygons become axis-aligned boxes ordered top-to-bottom then left-to-right. Minimum OCR confidence is 0.50; it has not been optimized on independently reviewed device captures.

OCR and QR run independently. Non-HTTP(S) QR payloads produce a warning. Links are deduplicated in first occurrence order and capped at 20. Extracted text is capped at 256 KiB with a warning. Email attachments are skipped and reported. The service never executes HTML or loads remote image content. Multi-column order, rotated captures, multilingual images, and poor image quality need further evaluation. Model scores are uncalibrated signals.

The [0.24.0 protocol](multiview_policy.json) fixes twelve CPU TRAIN/DEV configurations for a lexical-masked second training view. The linear head divides each original row's confidence weight between full and masked views; the histogram uses the original rows and weights once. Inference retains full lexical features and the fixed 0.9/0.1 blend. The unchanged provider/cache and labels remain fixed. A zero-ratio control or a failed development grid saves only selection evidence and cannot advance.

Use the dedicated `python -m message.multiview_train --data DATA --cache ORIGINAL_CACHE --encoder ORIGINAL_PROVIDER --output FRESH_OUTPUT` entry point in a fresh `/content/threatlens24-*` checkout with the pinned Python and semantic environment. This path reads only TRAIN, gold development and weak development CSVs, validates their original ordered cache alignment, and constructs no encoder. It never calls the older broad cache loader, scores held-out data or creates an MLflow run. A selected non-control checkpoint remains pending internal evaluation; its own frozen membership, recovery and full numerical and independent acceptance requirements still apply.
