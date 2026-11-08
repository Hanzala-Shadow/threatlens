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
