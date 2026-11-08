# Message and image service

Owner: Hanzala Ahsan. Contract: version 1.0. Python: 3.11. Port: 8011.

The service scores message text with word TF-IDF and Logistic Regression, reads plain-text or HTML email bodies without executing them, extracts HTTP(S) destinations, and analyzes PNG/JPEG images using PaddleOCR and OpenCV QR decoding. URL scoring belongs to the URL service.

## Installation

Run from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r message/requirements-dev.lock
python -m pytest
```

The dev lock includes service dependencies, grouping tests, pytest, fixture generation, and linting. `requirements.lock` is the smaller inference environment. `requirements-training.lock` adds DVC and MLflow. `requirements-ocr.lock` adds PaddleOCR and CPU PaddlePaddle. `requirements-colab.lock` resolves training, OCR, and verification together. Each `.in` file declares direct versions; its `.lock` pins the complete environment. Regenerate with `uv pip compile --python-version 3.11 <input> -o <lock>` and verify compatibility before committing changes.

OpenCV uses the contrib distribution required by PaddleOCR's pinned PaddleX dependency. Install the operating system's `libgl1` and `libglib2.0-0` if OpenCV reports missing shared libraries. Do not install a second OpenCV wheel alongside it.

DVC 3.64.0 requires `pathspec==0.12.1` in this environment; newer releases remove an internal symbol used by this DVC version. Keep that constraint when regenerating the training and Colab locks.

## Colab training and verification

Open `message/train_colab.ipynb` in the primary Google account. The notebook receives a clean Git bundle of the source branch, creates an isolated Python 3.11 environment, installs the Colab lock, prepares data, trains the baseline, provisions the two official mobile OCR checkpoints, and runs service proof fixtures. It uploads data and weights directly to private DagsHub storage and exports a small metadata archive. It contains no credentials and is checked in with no outputs.

The specified scikit-learn Logistic Regression estimator uses CPU. A Colab CPU runtime is sufficient for the baseline and mobile OCR proof; a GPU runtime is useful for later measured OCR experiments and optional fine-tuning. No GPU training is claimed for Logistic Regression.

Manual equivalent in a clean checkout:

```bash
python -m pip install -r message/requirements-colab.lock
python -m message.data --root data
python -m message.train --data data --output artifacts/message-0.1.0 --version message-0.1.0
python -m message.provision_ocr --output artifacts/ocr
python -m message.proof --model artifacts/message-0.1.0 --ocr artifacts/ocr --output artifacts/proof
```

Use a new version and empty artifact directory for each run. `train.py` requires a committed working tree and records the exact source commit. Model selection and threshold selection use validation groups only. F1 breaks ties by precision, then higher threshold. The held-out test is evaluated after selection. The majority baseline, class counts, precision, recall, F1, false-positive rate, confusion matrix, denominators, and inference latency appear in `metrics.json`. Undefined ratios are null.

Artifacts include the fitted pipeline, checksum, threshold, positive class, dataset and split hashes, dependency lock hash, environment versions, signature, failure IDs awaiting review, and metrics. Historical corpus scores alone do not release the model; see `data/README.md`.

The owner approved provisional independent-review targets in `acceptance.json`: precision at least 0.90, recall at least 0.85, and false-positive rate at most 0.05. Report the counts behind all three. Passing a small controlled fixture set or the historical source split does not satisfy the independent-review requirement.

The first completed baseline, exact service proof, reviewed failure summaries, and private-storage verification are documented in `reports/validation.md`.

Broader research training uses `python -m message.broader`, followed by `python -m message.train --broader --data data/broader --output artifacts/message-0.2.0 --version message-0.2.0`. It compares word features at C=1 and combined word/character features at C=1 and C=4, each with unweighted and balanced classes. It first fits only explicit labels. Weak conversation negatives are tried only if that phase fails the development gates. Canonical URL, phone, email, number, and redacted-entity tokens are applied identically during training and inference, with their source file checksum checked when loading the model. Candidate and threshold selection uses development data only. Both email and SMS must meet the three provisional targets on their development observations. No assumed deployment prevalence is substituted for those measured metrics. Among feasible thresholds, selection maximizes the weakest channel's F1, aggregate F1, precision, then threshold. If no candidate meets the development gates, only selection evidence is saved and the new test remains unscored. Source and weak-label limitations are in `data/README.md`.

For a frozen broader candidate, evaluate the preserved SMS benchmark with `python -m message.validation evaluate --training-data data/broader --model artifacts/message-0.2.0 --output artifacts/independent-validation-0.2.0.json`. It verifies the matching training/overlap manifest and keeps predictions under a model-version directory. These previously observed external messages are a regression benchmark; final independent acceptance still requires reviewed labels and genuine device screenshots. The original baseline evidence is preserved.

`python -m message.validation prepare` creates the separate, checksum-verified SMS set and controlled screenshot pairs in Colab. `python -m message.validation evaluate` measures the frozen model and threshold on message text and real PaddleOCR output. Provenance, sampling, label limitations, and overlap exclusions are documented in `data/README.md`. All source messages, screenshots, and per-message predictions stay in private DVC storage; Git receives aggregate reports only.

## Private tracking and storage

MLflow tracking URI: `https://dagshub.com/Hanzala-Shadow/threatlens.mlflow`. Experiment: `message-baseline`. Configure `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` at runtime with the owner's DagsHub username and existing access token. For a new run, add `--track` to the training command. The Colab publication cell requests the token through a hidden prompt, logs the completed run, pushes DVC data, and retrieves the model into an empty temporary cache to verify its checksum and inference. It removes temporary credential configuration afterward. No raw email bodies are logged to MLflow.

DVC remote name: `dagshub`, URL: `s3://dvc`, endpoint: `https://dagshub.com/Hanzala-Shadow/threatlens.s3`. DagsHub uses the access token as both the access key ID and secret access key, configured only in ignored `.dvc/config.local`. The publication helper creates that temporary configuration and removes it afterward. Track raw, processed, split, model, and OCR directories by DVC pointers. `dvc push` uploads their bytes to private DagsHub storage; commit only pointer files and configuration. MLflow and DVC have separate purposes: run evidence and reproducible data/artifact retrieval. Configuration follows the [DagsHub DVC documentation](https://dagshub.com/docs/integration_guide/dvc/).

## Run the service

Download the selected trusted artifact and OCR checkpoint directories from private storage. Do not accept uploaded model files. The pipeline checksum and exact scikit-learn version are checked before deserialization. A checksum detects corruption; the configured model directory itself must be trusted.

```bash
export MESSAGE_MODEL_DIR="$PWD/artifacts/message-0.1.0"
export JOBS_ROOT="$PWD/jobs"
export OCR_DET_DIR="$PWD/artifacts/ocr/PP-OCRv5_mobile_det"
export OCR_REC_DIR="$PWD/artifacts/ocr/en_PP-OCRv5_mobile_rec"
python -m uvicorn message.app:app --host 127.0.0.1 --port 8011
```

There are no downloads during requests. Missing model or image dependencies make `/healthz` return 503. Useful text or QR extraction can still return a partial result when scoring or OCR fails. Blank images and missing files never become low-risk results.

```bash
curl -sS http://127.0.0.1:8011/healthz
curl -sS http://127.0.0.1:8011/v1/message/analyze \
  -H 'Content-Type: application/json' \
  --data-binary @contracts/examples/message-request.json
```

The successful response includes the exact versioned envelope and a finite score. The actual score depends on the selected artifact; examples do not promise a numerical result. When a model is unavailable, the same text request returns `status=partial`, `message_score=null`, retained text/links, and a warning.

File fixtures belong at `JOBS_ROOT/<job_id>/<artifact_id>` using the IDs in `contracts/examples/message-request.json`. `message.proof` creates controlled text, HTML email, screenshot-plus-QR, QR-only, blank, and missing-file cases, starts the service on 127.0.0.1:8011, validates each response, and writes `service-proof.json`. Stop any existing service on that port before running proof.

## Image behavior and limitations

PaddleOCR 3.3.2 uses `PP-OCRv5_mobile_det` and `en_PP-OCRv5_mobile_rec`, CPU, two threads, no automatic rotation, unwarping, or text-line orientation. Checkpoint file hashes are recorded during provisioning. Pixel coordinates refer to the original decoded raster, without applying EXIF rotation. OCR polygons become axis-aligned boxes, sorted top-to-bottom then left-to-right. The initial minimum confidence is 0.50; this is a baseline setting to validate against reviewed screenshots, not an optimized threshold.

OCR and QR run independently. Non-HTTP(S) QR payloads produce a warning. Exact links are deduplicated in first occurrence order and capped at 20. Extracted text is capped at 256 KiB with a warning. The service never follows URLs or loads remote image content. Email attachments are skipped and reported. Multi-column reading order, rotated screenshots, multiple languages, and poor-quality images need further evaluation. Model scores are uncalibrated signals.
