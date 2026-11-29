# ThreatLens

ThreatLens assesses messages, screenshots, APKs, repository snapshots, and supported files. It combines message and URL classifiers with OCR, QR extraction, static scanners, and evidence-based explanations. A low-risk score or a completed scan does not establish safety.

## Work ownership

| Directory | Owner | Branch | Standalone endpoint |
| --- | --- | --- | --- |
| `message/` | Hanzala Ahsan | `feature/message-image` | `127.0.0.1:8011` |
| `scanner/` | Abdul Moeed | `feature/security-scanner` | `127.0.0.1:8012` |
| `url_explain/` | Ali Naqvi | `feature/url-explain` | `127.0.0.1:8013` |
| `contracts/` | Shared review | Owner's feature branch | Version 1.0 schemas and examples |
| `integration/` | Team, after handoffs | Created during integration | Gateway and combined application |

Each owner develops and tests their service independently, then opens a pull request. Contract changes require team review. Collaborators are invited by the repository owner.

## Project files

- `docs/` contains the original proposal and detailed team implementation guide.
- `CONTRIBUTING.md` defines repository and review rules.
- `contracts/` defines strict message request, response, and shared evidence types.
- `data/README.md` records corpus selection, label policy, and privacy limits.
- `message/README.md`, `url_explain/README.md`, and `scanner/README.md` contain service-specific verification commands.
- `integration/README.md` describes the private model preflight needed before container work.

The detailed implementation guide controls service interfaces and task ownership. The proposal gives the broader project direction. This branch combines the three service implementations for local integration checks; container and AWS deployment require separate runtime acceptance.

## Repositories and tracking

Code: <https://github.com/Hanzala-Shadow/threatlens> (private).

Data and model storage: <https://dagshub.com/Hanzala-Shadow/threatlens> (private).

MLflow: <https://dagshub.com/Hanzala-Shadow/threatlens.mlflow>.

Git stores source, dependency locks, schemas, small examples, and sanitized evaluation reports. DVC tracks private datasets, split manifests, and approved model artifacts. MLflow records model runs and their evidence. Raw messages, scan uploads, checkpoints, credentials, caches, and training outputs do not belong in Git.

## Current stage

The selected message service artifact is the provisional, CPU-compatible `message-0.12.0` word/character TF-IDF Logistic Regression model. Its publisher-labelled 284-message English check passed the coursework thresholds, but broader historical SMS and legitimate-message cohorts failed them. The DVC model artifact is private; source-level tests do not substitute for loading it in the intended runtime. See [Deliverable 1 evidence](deliverable1/README.md) and [message validation](message/reports/repair-validation.md).

The selected URL research path is the registered C.8 source-diverse URLBERT mixture. Its historical URL-Phish v2 and Hannousse v3 recalls were 72.03% and 71.10%, with legitimate false-warning rates of 7.32% and 12.18%. It did not meet the earlier 0.1% research warning cap. The registered artifact passed a Linux CPU load and harmless-URL prediction after adding local aliases for its Windows-style paths. See the [URL research report](url_explain/reports/threatlens-ml-research-final.md) and [local preparation](integration/README.md).

The scanner source includes bounded APK, repository ZIP, and file adapters, pinned tooling, and a historical full-engine acceptance report. Local deterministic tests and a controlled repository scan with Semgrep, Gitleaks, and OSV-Scanner pass; current live coverage remains partial until ClamAV has a verified signature database and MobSF is checked. See [scanner setup](scanner/README.md) and [local verification](integration/verification-2026-11-27.md).

All three services have been assembled for source-level integration. The selected message and URL artifacts passed narrow Linux CPU preflights and serial fixture timing checks. Real OCR/QR inputs, complete scanner runtime checks, full-service performance, and containers remain to be verified. A reserved 175-message email cohort remains unscored. No production release is claimed.
