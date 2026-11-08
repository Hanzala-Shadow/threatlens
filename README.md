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
- `message/README.md` on the message branch contains installation, training, and local verification commands.

The detailed implementation guide controls service interfaces and task ownership. The proposal gives the broader project direction. Team integration and AWS deployment begin after the independent services pass their handoff checks.

## Repositories and tracking

Code: <https://github.com/Hanzala-Shadow/threatlens> (private).

Data and model storage: <https://dagshub.com/Hanzala-Shadow/threatlens> (private).

MLflow: <https://dagshub.com/Hanzala-Shadow/threatlens.mlflow>.

Git stores source, dependency locks, schemas, small examples, and sanitized evaluation reports. DVC tracks private datasets, split manifests, and approved model artifacts. MLflow records model runs and their evidence. Raw messages, scan uploads, checkpoints, credentials, caches, and training outputs do not belong in Git.

## Current stage

The message branch contains the standalone text, email, OCR, and QR service and the trained `message-0.6.0` artifact. The newly frozen source-reviewed regional text and controlled OCR cohorts pass the provisional numerical targets; historical SMS recall remains 84.66% and needs label adjudication. Private DVC/MLflow publication and fresh model retrieval are verified. See `message/reports/broader-validation.md` on `feature/message-image` for counts, provenance, and remaining handoff conditions. Team integration and deployment follow source/rights review and genuine device screenshot validation.
