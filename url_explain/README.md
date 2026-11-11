# URL and explanation service

Syed Ali Naqvi owns this service on `feature/url-explain`. It runs independently at `127.0.0.1:8013` using the shared ThreatLens v1.0 envelope.

| Route | Purpose |
| --- | --- |
| `GET /healthz` | 200 when a compatible, checksum-verified URL model has loaded, otherwise 503 |
| `POST /v1/url/classify` | Scores one HTTP(S) URL, up to 2,048 characters, using lexical features |
| `POST /v1/explanations/generate` | Explains up to 25 findings and retains up to 10 supplied limitations |

## Run and verify

From the repository root, use Python 3.11 and install the exact resolved dependencies:

```sh
uv venv --python 3.11 .venv
uv pip sync url_explain/requirements.lock
```

Activate the environment with `source .venv/bin/activate` on POSIX or `& .\.venv\Scripts\Activate.ps1` in PowerShell. Put the trusted `model.joblib` and matching `manifest.json` in `url_explain/artifacts/` or set `URL_MODEL_DIR` to their directory. Obtain these from approved storage or reproduce them below. Use joblib artifacts only from trusted sources.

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

The reserved-domain URL is scored offline. The mixed explanation cites each supplied ID once and retains the limitation. The invalid URL returns HTTP 422 and `INVALID_INPUT`. Without the model, valid URL requests return `DEPENDENCY_UNAVAILABLE` and explanations can still run.

## Train and evaluate

Dataset attribution: Arvind Prasad and Shalini Chandra (2024), *PhiUSIIL Phishing URL (Website)*, UCI Machine Learning Repository, DOI [10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [UCI dataset record](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite) defines source label 0 as phishing and 1 as legitimate. Preparation maps them to ThreatLens labels 1 and 0 respectively and retains only the normalized URL, label, source and domain group. The handoff manifest records the archive SHA-256.

Download the UCI archive to `url_explain/phiusiil.zip`. Run the following from the repository root, replacing `<commit-sha>` with the full SHA of the clean checkout used for training. Use a fresh artifact directory for each run.

```sh
python -m url_explain.data url_explain/phiusiil.zip url_explain/partitions
python -m url_explain.train url_explain/partitions url_explain/artifacts --source-commit <commit-sha>
python -m url_explain.evaluate url_explain/partitions url_explain/artifacts url_explain/artifacts/recheck.json
```

Preparation uses the bundled, pinned Public Suffix List with private suffixes and a seeded 5/1/1 partition of seven stratified group folds. The split manifest records the class counts, group counts, file hashes and exclusion counts. Training fits character 3–5 gram TF-IDF and logistic regression on train, chooses the cutoff on validation F1 with a precision tie-break, then measures the frozen model on test. Set `MLFLOW_TRACKING_URI` to use an authorized tracking server. By default the run is recorded locally under `mlruns/`.

DVC pointers in this directory identify the source archive, prepared splits and versioned model files. Run DVC commands from `url_explain/`. DVC 3.60.1 with `pathspec==0.12.1` was used to create them. Configure an authorized private DVC remote before sharing cached objects.

The [model manifest](reports/model-manifest.json) and [held-out metrics](reports/metrics.json) record the baseline source commit, tracking run, model checksum, versions, and measured performance. The original run used local MLflow and DVC storage. The published metrics cover unseen domains in this dataset. Scores are lexical model signals and do not establish whether a URL is safe. URLs are never visited or resolved. Displayed URL evidence omits query strings and fragments.

At the validation-selected cutoff of 0.2168, the held-out split produced 11 false positives and 108 false negatives. One reviewed false positive was a legitimate HTTPS URL with five host labels and no path or query (score 0.2414). One reviewed false negative was a phishing-labeled HTTPS URL with three host labels and no path or query (score 0.1519). These examples describe model errors without exposing live addresses. Generalization to newer campaigns and other data sources remains unmeasured.

## Explanation modes

Template mode is the default. To enable Groq, set `EXPLAIN_PROVIDER=groq`, supply `GROQ_API_KEY` in the environment, and optionally set `EXPLAIN_MODEL` to a pinned model that supports strict JSON schema output. The default is `openai/gpt-oss-20b`. Prompt `explain-1.0.0` allows grouping and ordering findings with approved wording. Only finding IDs, allowlisted categories, severities and a limitation count go to the provider. Raw evidence and the original limitations stay local.

The provider has a 20-second attempt timeout, one retry for transient network errors, and a 45-second total budget. Unavailable or invalid provider output returns the template in a `partial` response with a warning. The tests exercise provider success and failures with mocks. A live Groq call requires a key.
