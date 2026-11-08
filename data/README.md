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
