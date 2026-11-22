# ThreatLens Phase A dataset audit

The dataset inventory is frozen by SHA-256 in `dataset-audit.json`. The six previously inspected cohorts remain development diagnostics. The workspace contains no independently sourced batch established as untouched final evaluation. The frozen hybrid remains the deployment reference at cutoff `0.9929373059643841`.

## Fresh file checks

| Input | Result |
|---|---|
| PhiUSIIL original ZIP | 235,795 rows. Native 0 maps to phishing and 1 to benign. Cleaning retained 235,136 after dropping 23 invalid rows and 636 exact normalized repeats. |
| PhiUSIIL split CSVs | Train 168,263, validation 32,439, test 34,434. All three hashes, class counts, and group counts match the manifest. Every pair has zero overlap by normalized URL, scheme/root-equivalent URL, and domain group. |
| Within-split equivalence | Ignoring scheme and treating empty paths and slash as equivalent identifies 2,260 repeat rows. Labels disagree on 43 distinct equivalent keys across the three splits. |
| Pooled observation corpus | 688,101 rows from 13 sources. Observed HTTP(S) rows with binary source labels contain 475,595 normalized URL keys, including 55 keys carrying both labels. |
| Largest overlaps before benchmark filtering | LegitPhish and PhiUSIIL share 36,935 normalized URLs and 36,487 domain groups. ebbu2017 and Hannousse share 4,022 normalized URLs and 2,449 domain groups. |
| Deduplicated corpus | The local Parquet hash matches the prior audit. Its 563,366 rows include 200 unspecified malicious and 594 unverified records. The prior retention audit reports dropping 6,126 unusable rows and screening 106 conflicting scheme/root-equivalent keys. |

## Provenance, labels, and coverage

The inventory records original file names, available local checksums, label mappings, and recorded observation years by source. The repository attributes PhiUSIIL to UCI record 967 (2024, CC BY 4.0). URL-Phish v2 is linked to the documented Mendeley version and its local CSV label counts were reread. Publisher dates, collection windows, license terms, and threat definitions still need source-level confirmation wherever the local records leave them unresolved. Observation timestamps can reflect submission or verification dates.

Keep ambiguous malicious and unverified labels out of primary binary evaluation, and quarantine conflicting URL keys before reuse. Benign catalogs can overrepresent root pages and particular hosts. The JSON profiles root and deep paths, query presence, URL lengths, HTTPS, literal IPs, and punycode by source and label so these differences can be checked before pooling. The files do not establish coverage of pasted, email, message, or QR URLs because they lack reliable input-channel metadata.

## Historical benchmark evidence

The earlier audit retained 223,308 records across six cohorts and reported zero training-domain overlap after filtering, 22 pairwise overlaps involving LegitPhish, and 903 scheme/root-equivalent repeat rows. Those results are carried forward as historical evidence. The fresh overlap statistics above describe the underlying source pools, before those cohort filters. URL-Phish v2 historical retention is documented separately in the JSON by label.

## Reproduce

Run from the ThreatLens repository root with Python 3.11 or later, PyArrow, and the repository URL normalization dependencies installed.

```powershell
python -m url_explain.phase_a_dataset_audit | Set-Content url_explain/reports/dataset-audit.json -Encoding utf8
```

The audit uses the local split manifest, archives, corpus files, and saved benchmark evidence. Some original archives were found in the existing local dependency cache or the parent Downloads directory. The output contains aggregate results and fingerprints. No datasets were downloaded and no models were trained or retuned.
