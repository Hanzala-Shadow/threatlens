# Message dataset

The initial baseline uses Champa, Rabbi, and Zibran's **Phishing Email Curated Datasets**, Zenodo record 8339691, version 1, published 13 September 2023. The record declares CC BY 4.0. Attribute the authors and their 2024 ICMI paper, *Curated datasets and feature analysis for phishing email detection with machine learning*.

Source record: <https://zenodo.org/records/8339691>. License: <https://creativecommons.org/licenses/by/4.0/>. Corpus collection spans historical email, approximately 1995–2022; per-message collection dates are not consistently available. Rights metadata was checked on 8 November 2026. The declared dataset license does not remove privacy concerns in original email content.

| File | Rows retained | Label | Published MD5 |
| --- | --- | --- | --- |
| `Nazario.csv` | Explicit phishing rows with source label 1 | 1 = phishing | `4022d055bb7cf8602f30f768f652e91e` |
| `Enron.csv` | Source label 0 only | 0 = legitimate | `10489e0fdcc8af6fe62135c689367d40` |

Enron's nonzero labels and the Ling, TREC, CEAS, and SpamAssassin spam classes are excluded: advertising spam must not silently become phishing training data. No raw email data is published in Git.

`python -m message.data` downloads only the two selected files, verifies published checksums, computes SHA-256 values, rejects empty or oversized records, removes normalized exact duplicates, and discards exact duplicates with conflicting labels. Output is UTF-8 CSV: `message_id,text,label,source,group_id`.

Group IDs approximate campaigns using normalized templates and transitive near-duplicate groups. MinHash with 128 permutations proposes 5-word shingle candidates; an exact Jaccard comparison of at least 0.85 confirms candidates. URLs, email addresses, and numbers are normalized for template matching only. The model receives newline-normalized message text. Seven stratified group folds with seed 42 assign five folds to training, one to validation, and one to test, approximately 71/14/14. Group and ID overlap must be zero and both classes must be present in every split. This is an approximation of the guide's 70/15/15 target.

`data/splits/manifest.json` records actual class counts, file hashes, grouping, and limitations. DVC tracks the private raw files, processed CSV, and split directory. Runtime data belongs in Colab or private remote storage. The local checkout needs only code and a selected model artifact for inference.

## Limitations and review

This baseline has source-label confounding: positives and negatives come from different archives. Historical group-held-out results do not measure current phishing, SMS, multilingual messages, or OCR noise. Approximate grouping can miss campaigns. Before an integration release, review at least two real failures and evaluate a separately collected, explicitly labelled contemporary message and screenshot set. Freeze the threshold before that evaluation. Do not repeatedly tune on the test set to obtain a target score.

Raw email text can contain personal information and hostile links. Keep it in private storage, never render it as HTML or fetch its links, and log only sanitized aggregate metrics and identifiers. Review examples remain private unless manually sanitized for the repository.

## Independent SMS validation

The separate evaluation source is Mishra, Sandhya; Soni, Devpriya (2022), *SMS PHISHING DATASET FOR MACHINE LEARNING AND PATTERN RECOGNITION*, Mendeley Data, V1, [doi:10.17632/f45bkkt8pr.1](https://data.mendeley.com/datasets/f45bkkt8pr/1). The source record declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and 5,971 messages: 4,844 ham, 638 smishing, and 489 ordinary spam. Licence, labels, download structure, and CSV checksum were checked on 8 November 2026. The authors describe Internet collection, image-to-text conversion, and labels based on collection sources; independent human adjudication is not established.

`message.validation prepare` verifies the original CSV SHA-256, normalizes text and label case, removes exact duplicates and conflicting labels, and recomputes combined template/near-duplicate groups with the entire original corpus. External groups touching any original train, validation, or test message are removed. Contradictory external groups are quarantined. Ham maps to 0; explicit smishing maps to 1. Ordinary spam remains a separate challenge set without binary phishing ground truth. Only message content is used; source URL/email/phone feature columns are discarded. Counts and hashes are recorded before scoring.

The external set is evaluation-only. Do not train or choose thresholds on it. Screenshot sampling uses the first eligible content hashes, one message per approximate group, 30 per class, 40–500 characters, and at least 95% ASCII. Each selected message is rendered as light PNG and dark JPEG at quality 80 with DejaVu Sans 24px. These are controlled renderings of external messages, not genuine device captures. Paired renderings share a message and are not independent observations. The font, images, selection, and source text hashes are preserved in private DVC storage. Changes from the source include normalization, deduplication, overlap exclusion, and screenshot rendering; the source authors do not endorse ThreatLens.

```bash
python -m message.validation prepare
python -m message.validation evaluate --model artifacts/message-0.1.0
```

Run these commands in Colab with the combined lock, provisioned OCR models, and Ubuntu's `fonts-dejavu-core` package. The notebook installs the font; manual runs may supply a font with `--font`. The first command refuses to replace an existing manifest. Evaluation verifies all frozen input checksums and the model's overlap-reference hash, retains the frozen threshold, and writes aggregate metrics separately from private predictions. OCR character error ignores case and whitespace. Empty OCR counts as an incorrect classification and is also reported as missing coverage. This historical SMS corpus adds a different channel; it cannot establish contemporary email, multilingual, or real-device screenshot acceptance. Source-author labels still need independent review before a release.

## Broader research training

`python -m message.broader` prepares a new dataset in `data/broader/`. It combines the original training/development email groups with English messages from Agarwal, Papasavva, Suarez-Tangil, and Vasek's [IMC 2025 labelled smishing corpus](https://github.com/reportsmishing/Smishing-Dataset-IMC25), CC BY 4.0, and Shariul Islam's [SMS dataset](https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset), whose card declares MIT. IMC's explicit `spam`, `wrong number`, and unlabelled categories are excluded; its other labelled scam categories supply positives. Islam's `smish` is positive and `normal`/`promo` are negative. Only English rows are retained. The latter card does not establish collection or annotation methods, so its labels require review.

The [NUS SMS Corpus](https://github.com/kite1988/nus-sms-corpus), by Tao Chen and Min-Yen Kan (2013), supplies personal-conversation examples as weak training negatives only. Contributors consented to public research use according to the authors' linked distribution. No explicit redistribution licence or phishing annotations are provided; this source remains private research input and must not be treated as reviewed acceptance data or cleared for deployment. The sample limit is configurable: 20,000 by default and 40,000 in the conversation-diagnostic experiment. Eligible messages are sampled by content hash, with a training weight of 0.5. Their sender, recipient, and demographic metadata are discarded. With `--conversation-development`, one fifth of whole groups by deterministic hash are reserved as an assumed-benign development diagnostic. The remainder supply training negatives. This diagnostic can influence model selection; its labels are weak and it is not an acceptance set. NUS examples never enter the gold test or external evaluation.

All downloads use immutable revisions and SHA-256 checksums recorded in `message/broader.py`. Conflicting exact labels and contradictory groups are removed. Combined grouping uses canonical entities, supplied historical group IDs, template matching, and confirmed MinHash candidates. Any candidate group touching the frozen original email test or separate SMS/spam benchmark is removed from the training pool; evaluation messages are preserved. Weak examples touching an explicitly labelled group are removed. Explicitly labelled groups receive a new deterministic five/one/one fold split; weak negatives enter training, with an optional disjoint group-held-out development diagnostic. The manifest records actual counts, source policies, hashes, exclusions, and limitations. The original external SMS benchmark has already been observed and is regression evidence for subsequent models.

The conversation diagnostic was added after the explicit-only broader model passed its internal split but produced excessive false positives on the preserved SMS benchmark. That failed result remains part of the experiment history. No benchmark examples are used to fit features, coefficients, or thresholds; benchmark-driven development still makes subsequent results regression evidence rather than blind independent acceptance.

Explicit email and SMS development metrics are gated separately from the assumed-benign conversation diagnostic. Weak rows cannot dilute an explicit channel's false-positive rate. The first conversation experiment exposed that pooling problem; its results are retained. The same broader test split is observed regression evidence for subsequent development, not a new blind acceptance set.

## Additional gateway phishing coverage

The optional `--gateway` source is Nahapetyan et al., *On SMS Phishing Tactics and Infrastructure*, IEEE Symposium on Security and Privacy 2024, [author repository](https://github.com/wspr-ncsu/sms-phishing), MIT. The authors identify these gateway messages as phishing using VirusTotal or APWG. An immutable revision and SHA-256 pin the 12.8 MB CSV. Its header omits a sender column: ingestion verifies the audited seven-field records and reads only the fourth field, the message body. Sender, destination, identifiers, and timestamps are discarded.

After exact deduplication, up to 10,000 predominantly ASCII bodies of 15–1,000 characters are selected by content hash before scoring. Language is not manually verified. Combined campaign grouping and frozen-reference quarantine apply to these rows too. Author/source labels remain subject to review. This is training/development coverage, not new independent acceptance evidence.

PhishNet Dataset 2 was considered but excluded because its augmentation lineage relative to the preserved Mendeley benchmark was not established. Smishtank's public download and Sting9's advertised repository were unavailable during this research attempt. No source was substituted silently.

## Reviewed regional SMS cohort

Zaman et al. (2026), [doi:10.1155/acis/4685873](https://doi.org/10.1155/acis/4685873), link their [5,617-message dataset](https://github.com/rafiyz/Spam-SMS). It separates 2,999 Normal, 1,499 Promotional, and 1,119 Fraud messages. The paper reports two independent annotators, adjudication, contributor consent, and kappa 0.91. These are publisher claims, without a new ThreatLens annotation audit. The repository provides no explicit redistribution licence; collection dates are unestablished.

`message.pakistan` pins the source, checks schema and class counts, removes conflicts and groups touching any previous training or evaluation corpus, and reserves one of five group folds before fitting. Normal/Fraud form the frozen binary cohort; Promotional remains a separate challenge. The remaining source groups enter broader training, with Normal/Promotional mapped to non-phishing and Fraud to phishing. Training and evaluation hashes and group separation are recorded. The regional development observations must pass the targets separately. Controlled Latin-script screenshot pairs retain the original sampling rules.

This new cohort supplements the unchanged Mendeley benchmark. Questionable historical source labels are preserved for adjudication; no examples are silently relabelled or removed to improve its reported score.

## Additional frozen-model external test

Ghufran Siddiq's [Roman Urdu Phishing SMS Dataset](https://zenodo.org/records/21810885), version 1.0.0, was published on 5 August 2026. Zenodo API metadata declares CC BY 4.0. The 54,062-byte workbook contains 1,000 messages: 595 legitimate and 405 phishing. Its SHA-256 is pinned in `message/external.py`. The advertised Template_ID column is absent from the actual five-column workbook. Collection dates, authenticity, and independent annotation are unestablished. This is publisher-labelled research evidence, not a new human-reviewed acceptance corpus.

`message.external prepare` freezes this additional source after fitting `message-0.6.0`, before any scoring. Only Raw_text enters the classifier. Publisher-normalized text, ID, Labels, and Source_Type never enter its features. It checks the recorded model/training hashes and excludes groups touching the complete fitted pool, the preceding broader pool, original email corpus, historical SMS/spam benchmarks, and the earlier regional training/holdout data. Grouping combines supplied groups, shared-contact canonical templates, and confirmed MinHash candidates at five-word Jaccard >=0.85. Contradictory candidate groups are also removed. Approximate grouping can miss related campaigns.

The evaluation uses all retained rows, the existing model weights, and its unchanged threshold. A second summary uses the first content hash per group, selected before scoring, to reduce repeated-template influence. Source_Type provides diagnostic breakdowns only. Thirty eligible groups per class supply paired light/dark controlled OCR renderings under the existing sampling rules. Neither this test nor a passing result proves the absence of overfitting. Once observed, this source must be treated as regression evidence for later development.

The source workbook, retained messages, category mapping, controlled images, and predictions remain in Colab/private DVC storage. Git receives the aggregate report, manifest, publication evidence, and a single top-level DVC pointer. Source-author attribution and the changes made during preparation are retained here; no author endorsement is implied.

## Financial-message coverage repair

The initial message-0.7.0 repair retained the 1,000 Roman Urdu messages outside fitting. Its preserved regression still failed; the subsequent retirement policy is described below. `message.repair` adds the 30,000-row financial file from [Kaif Anwar's university project](https://github.com/Kaif-Anwar/Fraud-Detection-System-Roman-Urdu), pinned to an immutable revision and checksum. It maps the author's explicit safe/scam labels and uses text only. Exact duplicates and conflicts are removed, combined contact-normalized campaign groups are formed, and at most ten content hashes per added financial group are retained. Added financial examples receive training weight 5; assumed-benign NUS conversations retain weight 0.5. Financial development observations must meet all targets separately from the overall SMS, email, regional, and weak-conversation populations.

The author's separate 5,000-row file is reserved before fitting. It is deduplicated and checked for groups touching all previous corpora, then protected from both fitting and selection. It supplies a new publisher-labelled financial evaluation and 120 controlled paired OCR renderings. The two source files had no detected cross-file contact-template groups in the initial audit. Collection/generation methods, independent annotation, consent, and redistribution rights are unverified. This is a separate file of the same author, not a separately audited real-world collection. Both files remain private research inputs.

An additional legitimate-message check uses HAM bodies from the [ExAIS Nigerian SMS corpus](https://github.com/AbayomiAlli/SMS-Spam-Dataset), Onashoga et al. (2015). The authors report contributor consent and 2,890 HAM / 2,350 SPAM messages. Ingestion verifies those counts and the pinned archive hash. Files have no header; body commas can span fields. Only HAM bodies are retained, while contact, sender, recipient, timestamp and other metadata are discarded. The metadata-bearing ZIP is not archived. SPAM is never mapped to phishing. After duplicate/group-overlap removal, these bodies are evaluation-only and measure false positives, not phishing recall. Redistribution rights and the authors' label/consent claims have not received a new audit.

The original model's entire internal test, original email gold, historical SMS/spam, regional holdout, and failed Roman Urdu source remain protected. Training and development derive from the old fitting/development pool plus the added financial training file. All new and old evaluation groups are quarantined before a new grouped split is created. Reports distinguish old observed regressions from the newly frozen file and negative-only check. No passing result alone establishes generalization, source clearance, human-reviewed acceptance, or genuine-device image quality.

### Retiring the observed Roman Urdu benchmark

The source was evaluation-only for message-0.6.0 and message-0.7.0. Their manifests, untouched-model failures, and predictions remain preserved. After those failures, message-0.8.0 explicitly retires the already-observed 1,000-message corpus into training/development. This changes its role for new versions; it is no longer independent acceptance evidence. Full-corpus scores after fitting must never be presented as an independent improvement. Whole campaign groups are split, capped at ten messages per group, and given a separate development gate.

The 431-message financial holdout and 2,391-message ExAIS negative-only holdout were frozen before either repair model was fitted and remain unchanged and unscored until final verification. They were already screened against the entire retired Roman Urdu corpus. They remain excluded from fitting and threshold selection. Both previous internal tests, original email gold, historical SMS/spam and regional holdout also remain protected. The new manifest records the retired source's original hashes, the reclassification reason, new group splits, training weights, and all protected reference hashes. A Roman Urdu subset of the new internal test is reported with its internal role; it does not replace independent acceptance.

### Receipt normalization repair

Version 0.8.0 failed the full verification suite: ExAIS legitimate-message false positives were 32.29%, and historical SMS precision was 88.82%. Its financial holdout and controlled OCR captures passed, but those passes do not override the failed cohorts. Reports and models remain preserved.

The 0.9.0 trial adds a separate financial preprocessor for compact receipt fields and authored training-only receipt/confirmation examples paired with fraudulent requests. It preserves requested actions and negation; it contains no hardcoded receipt allowlist. Earlier preprocessing remains unchanged so historical models remain reproducible. The trial considers four regularization/class-weight configurations with and without weak conversation negatives, selected using development groups only. The augmentation has its own development gate.

ExAIS and the financial holdout remain excluded from fitting. Their already observed results make them external regression checks for this repair, not new blind acceptance data. No labels are changed or examples removed because of a prediction. Authored examples have declared synthetic provenance and are not acceptance evidence. Exact, contact/template and financial-field overlap quarantine, group splits, and per-template caps also apply to these examples. The prior 0.8.0 test groups are newly protected.
