![ThreatLens URL-only phishing detection research](url_explain/assets/research-cover.png)

# URL-phishing research by Syed Ali Naqvi

This branch contains my investigation of how URL-only classifiers generalize across datasets and unseen domains. It brings together dataset integrity audits, controlled source-diversity experiments, architecture comparisons, and reproducible model artifacts.

**Branch** `feature/url-explain` · **Researcher** Syed Ali Naqvi · **Project** ThreatLens

[Read the research](url_explain/reports/threatlens-ml-research-final.md) · [Explore the code](url_explain/RESEARCH.md) · [Download models](#download-a-research-model) · [Team model catalog](https://dagshub.com/Hanzala-Shadow/threatlens/src/main/s3/threatlens/research-v1)

## Interactive research showcase

[Open the interactive showcase](https://syed-ali-threatlens-research.l232509.chatgpt.site) · [Standalone HTML and local instructions](url_explain/showcase/)

[![Interactive ThreatLens research showcase](url_explain/assets/research-showcase.png)](https://syed-ali-threatlens-research.l232509.chatgpt.site)

Explore cohort comparisons, saved calibration budgets, confidence intervals, experiment history and the model catalog. The hosted preview currently has owner-only access. Authorized repository readers can download the standalone HTML and open it locally.

## What I investigated

Can a model catch phishing on new domains while keeping false warnings low? I compared lexical logistic regression, frozen and fine-tuned URLBERT, root/deep routing, hostname/path hybrids, and structural CatBoost. The controlled experiments test whether publisher diversity improves transfer when training size, development selection, and calibration data are held fixed.

## Findings

**Source-diverse URLBERT is my high-recall research priority.** It detected about 71–72% of phishing URLs in two historical cohorts, alongside substantial false-warning rates. **The frozen hostname + path hybrid is the low-warning reference.** Its conservative diagnostic cutoff caught fewer phishing URLs.

| Model | URL-Phish v2 recall | False-warning rate | Hannousse v3 recall | False-warning rate |
|---|---:|---:|---:|---:|
| Frozen hostname + path hybrid | 33.13% | 0.012% | 5.90% | 0.051% |
| Source-diverse URLBERT | **72.03%** | 7.323% | **71.10%** | 12.180% |
| Source-diverse hybrid | 55.12% | 12.826% | 66.83% | 17.400% |

Each model used its own cutoff derived from the shared benign calibration population at a nominal 0.1% warning budget. These were domain-disjoint, previously inspected development cohorts. Independent final validation is pending. [Counts, cutoffs, AUC and paired intervals](url_explain/reports/phase-c9-report-v1.md)

## Research workflow

```mermaid
flowchart TD
    A["Audited URL sources"] --> B["Domain-disjoint fit and development roles"]
    B --> C["PhiUSIIL-only control"]
    B --> D["PhiUSIIL + PhreshPhish mixture"]
    C --> E["Matched model comparisons"]
    D --> E
    E --> F["Shared benign calibration"]
    F --> G["Historical cohort evaluation"]
```

## My contribution

| Work | Evidence |
|---|---|
| Dataset provenance, label conflicts, duplicate and domain leakage audits | [Dataset audit](url_explain/reports/dataset-audit.md) |
| Cross-source ranking and error analysis | [Source-aware diagnostics](url_explain/reports/phase-b3-source-analysis.md) |
| CatBoost and fine-tuned URLBERT experiments | [CatBoost comparison](url_explain/reports/phase-c3-comparison-v1.md) · [URLBERT experiment](url_explain/reports/phase-c4-report-v1.md) |
| Integrity verification of 56 PhreshPhish shards and matched source-diversity training | [C.8 experiment](url_explain/reports/phase-c8-comparison-v1.json) |
| Controlled URLBERT versus hybrid comparison | [C.9 results](url_explain/reports/phase-c9-report-v1.md) |
| HTTP-associated warnings and score saturation diagnosis | [C.10 audit](url_explain/reports/phase-c10-report-v1.md) |
| Bounded data-feasibility pilot and independent-evaluation handoff | [Pilot](url_explain/reports/phase-c12-pilot-report-v1.md) · [Research checkpoint](url_explain/reports/research-checkpoint-v1.md) |

## Download a research model

Models and shared dependencies are available to authorized teammates in **Hanzala-Shadow/threatlens** on DagsHub. The catalog includes 18 fitted variants and an explicit incomplete entry for the missing Original URLBERT head.

Install boto3 and set your own authorized DagsHub token in `DAGSHUB_USER_TOKEN`. From the repository root, list available models and download the source-diverse URLBERT checkpoint into a chosen research workspace.

```powershell
python -m pip install boto3
python -m url_explain.download_research_model --list
python -m url_explain.download_research_model --model phase-c8-urlbert-mixture-v1 --output-root .
```

The downloader verifies SHA-256 and byte lengths. [Model inventory](url_explain/reports/research-artifact-inventory-v1.json) · [Source and runtime guide](url_explain/RESEARCH.md)

## Navigate this branch

| Start here | Contents |
|---|---|
| [Full research report](url_explain/reports/threatlens-ml-research-final.md) | Architecture history, metrics, trade-offs and limitations |
| [Research source index](url_explain/RESEARCH.md) | Python modules, environment requirements and reproduction order |
| [Experiment evidence](url_explain/reports/) | Frozen preregistrations, aggregate metrics and diagnostics |
| [Integrity metadata](url_explain/research-metadata/) | Publisher inventory and authenticated shard receipts |
| [URL module](url_explain/README.md) | Module-specific research and existing service documentation |

<details>
<summary>Editable visual sources</summary>

The repository cover was designed in [Canva](https://canva.link/bou4i825t0zbhod). An editable [Figma research workflow](https://www.figma.com/board/HXPBSfNKGWsrwZDuQSi7ks) supports the workflow overview. The checked-in cover is a static preview, so the README does not depend on an expiring image URL.

</details>

<details>
<summary>Shared ThreatLens project context</summary>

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

Independent message and image implementation. No combined application or deployment is released. Model quality must be supported by held-out evaluation and reviewed failures before integration.

</details>
