# Syed Ali Naqvi's URL research module

[![ThreatLens research](assets/research-cover.png)](../README.md)

This is my URL-only phishing research module on `feature/url-explain`.

[Branch overview](../README.md) · [Research findings](reports/threatlens-ml-research-final.md) · [Python source index](RESEARCH.md) · [Team model catalog](https://dagshub.com/Hanzala-Shadow/threatlens/src/main/s3/threatlens/research-v1)

The main comparison prioritizes source-diverse URLBERT for phishing recall while retaining the frozen hostname + path hybrid as the low-warning reference. The historical development results and their limits are documented in the research report.

## Registered C8 service integration

The URL API can load the registered C8 URLBERT mixture from a trusted local
MLflow `loadable_model` directory. In a separate Python 3.12 environment,
install `requirements-c8-service.in`, set `URL_MODEL_DIR` to that directory,
and start `uvicorn url_explain.app:app`. The loader reads the saved threshold,
checks it against the frozen C8 mixture report, probes one reserved-domain URL,
and leaves `/healthz` unavailable if loading fails. The service does not
silently substitute the lexical model when C8 was configured.

The registered model expects a `normalized_url` column and returns
`phishing_probability` and `warning`. The model contains executable Python
serialization, so obtain and mount it only from the trusted private registry.
The packaged artifact was created on Windows and needs two local relative-path
aliases on Linux; [integration preparation](../integration/README.md) documents
that step. A local Linux CPU load and harmless-URL prediction passed, while
container and deployment checks remain. The
historical C8 external warning rates remain above the research advancement
budget; this serving path does not change that result.

<details>
<summary>Existing service, baseline evaluation and local usage documentation</summary>

## How it works

### 1. Check a link without opening it

Think of the classifier as a spelling and pattern check for web addresses. It learned which short sequences of characters appeared more often in labeled phishing addresses. At runtime it reads the address as text and compares its score with a cutoff chosen during validation.

```mermaid
flowchart TD
    submitted["A link is submitted"] --> valid{"Is it a valid HTTP or HTTPS address?"}
    valid -->|No| invalid["Return an input error"]
    valid -->|Yes| score["Standardize the address and score its text locally"]
    score --> cutoff{"Does the score meet the cutoff?"}
    cutoff -->|Yes| flagged["Return suspicious and a finding for review"]
    cutoff -->|No| lowRisk["Return low risk"]
```

**Walk through a real example.** The demo submits `https://login.example.invalid/Review?reference=demo#fragment`. The model returns **0.967**, above its **0.217** cutoff, so the result is **suspicious**. The finding shows only `https://login.example.invalid/Review`. The service never visits the address. Either label is a screening signal, so verify an unexpected link through a trusted channel before acting. [Demo request](examples/url-request.json) · [Scored response](examples/url-response.json)

### 2. Turn findings into a plain-language explanation

The caller makes a separate request with findings and any limits on what was checked. A finding describes something worth reviewing, such as a URL pattern or an app permission. The explanation references those findings and suggests what a person can check next.

```mermaid
flowchart TD
    submitted["Caller submits findings and limits"] --> provider{"Is Groq enabled and are there findings?"}
    provider -->|No| template["Use built-in explanation wording"]
    provider -->|Yes| groq["Send finding IDs, categories, severity, and a count of limits"]
    groq --> checked{"Did the reply pass the checks?"}
    checked -->|Yes| result["Return an explanation with the original limits"]
    checked -->|No or unavailable| template
    template --> result
```

For the demo URL, the explanation says the classifier flagged the address pattern and suggests verifying the destination through a trusted channel. It also keeps the original limitation, **“The URL was not visited.”** The original limits and raw evidence stay local. [Explanation request](examples/explanation-request.json) · [Plain-language result](examples/explanation-response.json)

## Held-out evaluation

The published model scored **99.61% F1** on **34,434 PhiUSIIL URLs** from **28,244 domain groups**. The train, validation, and test partitions had zero domain-group overlap. [Metrics JSON](reports/metrics.json) · [Model manifest](reports/model-manifest.json) · [Shared MLflow run](https://dagshub.com/l232509/threatlens-url-artifacts.mlflow/#/experiments/0/runs/c0d22c52050c436b85e4475d47506e60)

| Measured on the held-out split | Result |
| --- | ---: |
| Phishing precision | 99.93% |
| Phishing recall | 99.29% |
| False-positive rate | 0.057% |
| Inference latency (p50 / p95) | 0.57 / 0.78 ms |

| Actual label | Scored suspicious | Scored low risk |
| --- | ---: | ---: |
| Phishing | 15,024 | 108 |
| Legitimate | 11 | 19,291 |

Latency includes URL normalization and model inference for 500 sampled test URLs on the recorded AMD host. The cutoff of 0.2168 was selected on validation data. Scores reflect lexical patterns. Generalization to newer campaigns and other data sources remains unmeasured.

One reviewed false positive was a legitimate HTTPS address with five host labels and no path or query (score 0.2414). One reviewed false negative was a phishing-labeled HTTPS address with three host labels and no path or query (score 0.1519). Both examples are described without exposing live addresses.

## Run and verify

Check out `feature/url-explain`. From the repository root, create the Python 3.11 environment and install the pinned dependencies.

```sh
uv venv --python 3.11 .venv
uv pip sync url_explain/requirements.lock
```

Activate the environment with `source .venv/bin/activate` on POSIX or `& .\.venv\Scripts\Activate.ps1` in PowerShell.

### Pull the verified model

Models are available from the [team DagsHub model catalog](https://dagshub.com/Hanzala-Shadow/threatlens/src/main/s3/threatlens/research-v1). Each teammate uses their own DagsHub token with access to that private repository. Install boto3 and set DAGSHUB_USER_TOKEN securely in the environment.

Run from the repository root to list models and restore the original lexical baseline into its recorded paths.

~~~powershell
python -m pip install boto3
python -m url_explain.download_research_model --list
python -m url_explain.download_research_model --model artifacts-model --output-root .
~~~

For the high-recall research checkpoint, select phase-c8-urlbert-mixture-v1 instead. The downloader also restores its tokenizer, config and evaluation metadata. It verifies SHA-256 and byte lengths and reuses matching existing files. Choose a separate output root if local files differ. Downloading a research checkpoint does not select it as the active classifier.

The source index documents per-model inference dependencies and the historical DVC metadata. New model downloads use the team's S3 catalog.

### Start the service and check the examples

Return to the repository root.

```sh
python -m pytest url_explain/tests -q
python -m uvicorn url_explain.app:app --host 127.0.0.1 --port 8013
```

Run these checks from a second terminal. On Windows use `curl.exe`.

```sh
curl http://127.0.0.1:8013/healthz
curl -H "Content-Type: application/json" --data-binary @url_explain/examples/url-request.json http://127.0.0.1:8013/v1/url/classify
curl -H "Content-Type: application/json" --data-binary @url_explain/examples/explanation-request.json http://127.0.0.1:8013/v1/explanations/generate
curl -H "Content-Type: application/json" --data-binary @url_explain/examples/invalid-url-request.json http://127.0.0.1:8013/v1/url/classify
```

| Check | Expected result |
| --- | --- |
| Health | HTTP 200 with `status: ok` |
| Reserved-domain URL | HTTP 200 with a suspicious lexical score and a query-free evidence value. [Example response](examples/url-response.json) |
| Mixed findings | HTTP 200 in template mode. Each finding ID appears once and the limitation is preserved. [Example response](examples/explanation-response.json) |
| Invalid URL | HTTP 422 with `INVALID_INPUT`. [Example response](examples/invalid-url-response.json) |

All 22 service tests passed from a fresh checkout after pulling the published model into an empty DVC cache. The demo uses template mode by default and requires no Groq key.

## API behavior

| Route | Purpose |
| --- | --- |
| `GET /healthz` | Returns HTTP 200 with a compatible, checksum-verified URL model, otherwise HTTP 503. |
| `POST /v1/url/classify` | Normalizes and scores one HTTP(S) URL, up to 2,048 characters. It never resolves or visits the submitted address. Displayed evidence omits the query and fragment. |
| `POST /v1/explanations/generate` | Explains up to 25 findings and preserves up to 10 supplied limitations. Templates keep this route usable when Groq is unavailable. |

When the URL model is unavailable, valid URL requests return `DEPENDENCY_UNAVAILABLE` and the explanation route can still run.

## Train and evaluate

Dataset attribution: Arvind Prasad and Shalini Chandra (2024), *PhiUSIIL Phishing URL (Website)*, UCI Machine Learning Repository, DOI [10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [UCI dataset record](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite) defines source label 0 as phishing and 1 as legitimate. Preparation maps them to ThreatLens labels 1 and 0 respectively and retains only the normalized URL, label, source and domain group. The handoff manifest records the archive SHA-256.

Download the UCI archive to `url_explain/phiusiil.zip`. Run the following from the repository root, replacing `<commit-sha>` with the full SHA of the clean checkout used for training. Use a fresh artifact directory for each run.

```sh
python -m url_explain.data url_explain/phiusiil.zip url_explain/partitions
python -m url_explain.train url_explain/partitions url_explain/artifacts --source-commit <commit-sha>
python -m url_explain.evaluate url_explain/partitions url_explain/artifacts url_explain/artifacts/recheck.json
```

Preparation uses the bundled, pinned Public Suffix List with private suffixes and a seeded 5/1/1 partition of seven stratified group folds. The split manifest records the class counts, group counts, file hashes and exclusion counts. Training fits character 3–5 gram TF-IDF and logistic regression on train, chooses the cutoff on validation F1 with a precision tie-break, then measures the frozen model on test. Set `MLFLOW_TRACKING_URI` to use an authorized tracking server. By default the run is recorded locally under `mlruns/`.

DVC pointers identify the source archive, prepared splits and versioned model files. The handoff remote hosts the model bundle. Download the source archive from UCI and regenerate the splits with the preparation command above. The shared MLflow run records the original local run ID, source commit, data and split hashes, threshold, model checksum, and metrics.

## Explanation modes

Template mode is the default. To enable Groq, set `EXPLAIN_PROVIDER=groq`, supply `GROQ_API_KEY` in the environment, and optionally set `EXPLAIN_MODEL` to a pinned model that supports strict JSON schema output. The default is `openai/gpt-oss-20b`. Prompt `explain-1.0.0` allows grouping and ordering findings with approved wording. Only finding IDs, allowlisted categories, severities and a limitation count go to the provider. Raw evidence and the original limitations stay local.

The provider has a 20-second attempt timeout, one retry for transient network errors, and a 45-second total budget. Unavailable or invalid provider output returns the template in a `partial` response with a warning. Live Groq returned `mode: llm` on the mixed-findings example. The automated tests cover provider success and failure using mocks.

## Completed ML research

[Research source index](RESEARCH.md) · [Verified architecture comparison and high-recall selection](reports/threatlens-ml-research-final.md)

</details>
