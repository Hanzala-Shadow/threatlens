# Message and image service

Owner: Hanzala Ahsan. Contract: version 1.0. Python: 3.11. Port: 8011.

The service scores message text with word and character TF-IDF and Logistic Regression, reads plain-text or HTML email bodies without executing them, extracts HTTP(S) destinations, and analyzes PNG/JPEG images using PaddleOCR and OpenCV QR decoding. URL scoring belongs to the URL service.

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

Open `message/train_colab.ipynb` in the primary Google account. The notebook receives a clean Git bundle of the source branch, creates an isolated Python 3.11 environment, installs the Colab lock, prepares data, compares broader models, provisions the two official mobile OCR checkpoints, and runs service proof fixtures. It uploads data and weights directly to private DagsHub storage and exports a small metadata archive. It contains no credentials and is checked in with no outputs.

The specified scikit-learn Logistic Regression estimator uses CPU. A Colab CPU runtime is sufficient for the baseline and mobile OCR proof; a GPU runtime is useful for later measured OCR experiments and optional fine-tuning. No GPU training is claimed for Logistic Regression.

Manual equivalent in a clean checkout:

```bash
python -m pip install -r message/requirements-colab.lock
python -m message.data --root data
python -m message.validation prepare
python -m message.broader --root data/broader-0.4.0 --weak-limit 40000 --conversation-development --gateway
python -m message.pakistan --root data/pakistan --reference data/broader-0.4.0/processed/messages.csv --model-version message-0.6.0
python -m message.broader --root data/broader-0.6.0 --weak-limit 40000 --conversation-development --gateway --reviewed data/pakistan
python -m message.train --broader --data data/broader-0.6.0 --output artifacts/message-0.6.0 --version message-0.6.0
python -m message.provision_ocr --output artifacts/ocr
python -m message.proof --model artifacts/message-0.6.0 --ocr artifacts/ocr --output artifacts/proof-message-0.6.0
python -m message.validation evaluate --root data/pakistan/evaluation --training-data data/broader-0.6.0 --model artifacts/message-0.6.0 --output artifacts/independent-validation-0.6.0.json
python -m message.evaluate --model artifacts/message-0.6.0 --data data/splits/test.csv --output artifacts/email-regression-0.6.0.json
```

The intermediate `data/broader-0.4.0` preparation supplies the complete prior-observation reference. The regional cohort excludes groups touching it or earlier evaluation data, then reserves its own group holdout before new fitting. Its remaining groups join the broader training pool. Promotional messages remain a separate evaluation challenge. The regional development subset must pass the targets separately from the larger email/SMS populations.

Use a new version and empty artifact directory for each run. `train.py` requires a committed working tree and records the exact source commit. Model selection and threshold selection use validation groups only. The historical baseline maximizes aggregate F1; broader selection additionally protects each declared development population. Precision and then higher threshold break ties. The held-out test is evaluated after selection. The majority baseline, class counts, precision, recall, F1, false-positive rate, confusion matrix, denominators, and inference latency appear in `metrics.json`. Undefined ratios are null.

Artifacts include the fitted pipeline, checksum, threshold, positive class, dataset and split hashes, dependency lock hash, environment versions, signature, failure IDs awaiting review, and metrics. Historical corpus scores alone do not release the model; see `data/README.md`.

The owner approved provisional independent-review targets in `acceptance.json`: precision at least 0.90, recall at least 0.85, and false-positive rate at most 0.05. Report the counts behind all three. Passing a small controlled fixture set or the historical source split does not satisfy the independent-review requirement.

The historical baseline, service proof, technical failure observations, and private-storage verification are documented in `reports/validation.md`. Broader trials retain their own versioned reports.

Broader training compares word features at C=1, word/character features at C=1 and C=4, and a variant sharing destination tokens across web, telephone, and email contact methods. Each uses unweighted and balanced classes. Both explicit-only and weak-negative phases are compared when conversation diagnostics are enabled. Feature matrices are fitted on training rows once per configuration and reused by candidate classifiers. NUS conversations have an assumed-benign training label and weight 0.5; whole groups reserved by hash provide a separate development diagnostic. These weak labels never enter the gold test.

Canonical URL (including common bare domains), phone, email, and number features are applied identically during training and inference. Other corpus annotation tags are removed. Their source file checksum is checked when loading the model. Candidate and threshold selection use development observations only. Explicit email, SMS, and reviewed regional SMS must each meet all three targets separately. The conversation diagnostic adds its own false-positive check and combined SMS diagnostic; its size cannot dilute an explicit-source failure. Selection maximizes the weakest measured development population's F1, aggregate F1, precision, then threshold. Failed development gates save only selection evidence and leave the test unscored.

The original Mendeley benchmark retains its frozen labels and predictions as observed regression evidence. Reports identify the new regional holdout separately. Neither dataset is used to fit its evaluated model's features, coefficients, or threshold. Source policies and limitations are in `data/README.md`; final independent acceptance also requires source review and genuine device screenshots. Historical and failed-trial evidence is preserved.

`python -m message.validation prepare` creates the separate, checksum-verified SMS set and controlled screenshot pairs in Colab. `python -m message.validation evaluate` measures the frozen model and threshold on message text and real PaddleOCR output. Provenance, sampling, label limitations, and overlap exclusions are documented in `data/README.md`. All source messages, screenshots, and per-message predictions stay in private DVC storage; Git receives aggregate reports only.

To test the already fitted model on the additional Roman Urdu/English source, restore its recorded data and artifact with DVC in Colab, then run:

```bash
dvc pull artifacts/message-0.6.0.dvc artifacts/ocr.dvc data/broader-0.6.0.dvc data/broader-0.4.0.dvc data/processed.dvc data/independent.dvc data/pakistan.dvc
python -m message.external prepare
python -m message.validation evaluate --root data/roman-urdu-external --model artifacts/message-0.6.0 --training-data data/broader-0.6.0 --output artifacts/roman-urdu-validation-0.6.0.json
python -m message.external summarize
python -m message.external publish
```

Preparation and evaluation refuse to overwrite a frozen cohort or predictions. Evaluation recomputes overlap from checksum-verified sources and verifies the fitted model's training manifest. No vectorizer, classifier, or threshold fitting occurs. The summary reports all rows, fixed group representatives, and source-category diagnostics. Publication requires the same temporary runtime credentials as the existing private publication flow. It stores the new cohort and preceding overlap-reference pool, logs a separate evaluation run linked to the existing model run, and removes temporary DVC credentials. See `data/README.md` for source limitations. Reproducing this now-observed test does not make it a fresh blind test.

## Financial-message coverage repair

In Colab, restore the recorded `message-0.6.0` reference data, including `data/splits`, `data/broader-0.6.0`, `data/broader-0.4.0`, `data/processed`, `data/independent`, `data/pakistan`, `data/roman-urdu-external`, and the OCR checkpoints. Then prepare a new directory and train a new artifact:

```bash
python -m message.repair --root data/repair-0.7.0
python -m message.train --broader --data data/repair-0.7.0 --output artifacts/message-0.7.0 --version message-0.7.0
python -m message.verify_repair --model artifacts/message-0.7.0 --data data/repair-0.7.0 --output artifacts/verification-message-0.7.0
python -m message.proof --model artifacts/message-0.7.0 --ocr artifacts/ocr --output artifacts/proof-message-0.7.0
```

Development gates must pass before external verification. The financial population has its own gate and repeated added templates are capped before splitting. The old Roman Urdu messages remain excluded from fitting and their original manifest and predictions stay unchanged. Verification creates a separate regression copy with the original cohort hash and protects its messages through the new model's recorded training references. Fresh financial text/OCR, old regression populations, and the ExAIS negative-only check are reported separately. Preserve failed trials and distinguish code-test success from model acceptance. Source and label limitations are documented in `data/README.md`.

### Retired benchmark and receipt repair

The first financial repair (0.7.0) still failed the observed Roman Urdu source. Version 0.8.0 explicitly retired that benchmark into training/development. Its whole-corpus fitting score is never acceptance evidence; verification reports its internal group-held-out subset separately. Version 0.8.0 passed the financial text/OCR cohort but failed ExAIS false positives and historical SMS precision. Preserve all earlier manifests and reports.

The 0.9.0 trial adds compact financial-field normalization and declared synthetic receipt/fraud contrasts. Restore the recorded 0.7.0 and 0.8.0 datasets and protected references, then run:

```bash
python -m message.augmentation --root data/repair-0.9.0 --base data/repair-0.8.0
python -m message.train --broader --data data/repair-0.9.0 --output artifacts/message-0.9.0 --version message-0.9.0
python -m message.verify_repair --model artifacts/message-0.9.0 --data data/repair-0.9.0 --output artifacts/verification-message-0.9.0
python -m message.proof --model artifacts/message-0.9.0 --ocr artifacts/ocr --output artifacts/proof-message-0.9.0
python -m message.additional_validation prepare --root data/indian-external-0.9.0 --model artifacts/message-0.9.0 --training-data data/repair-0.9.0
python -m message.additional_validation evaluate --root data/indian-external-0.9.0 --model artifacts/message-0.9.0 --output artifacts/verification-message-0.9.0/indian.json --suite artifacts/verification-message-0.9.0/summary.json
```

Preparation, fitting, and evaluation refuse to overwrite their prior results. The additional source is frozen against the already selected artifact, screened against all recorded earlier data, and scored once. Its result joins the aggregate verification gates. The financial and ExAIS sets remain outside fitting but are now observed regressions. The Indian source is publisher-labelled and unaudited; a passing result would still require independent human review and genuine-device image testing.

### Corrected receipt families and multilingual comparison

The 0.10.0 multilingual experiment failed development gates and never evaluated test or external data. The audit found that 16/20 earlier authored receipt families crossed partitions. Version 0.11.0 uses complete family groups, balanced matched pairs, and identical neutral URLs/help numbers in both labels. All earlier external cohorts and the 0.9.0 test remain protected.

Run in a Colab T4 session with `requirements-semantic.lock`. The notebook limits installation concurrency and keeps long work in active cells. Restore the exact 0.9.0 input and Indian test snapshots, earlier references, OCR checkpoints, and `artifacts/multilingual-encoder.dvc` using its explicit DVC targets. The pinned encoder is frozen; the smoke check verifies CPU/GPU parity and long-message tail retention.

```bash
python -m message.paired_data --root data/paired-0.11.0 --base data/repair-0.9.0
python -m message.train --broader --data data/paired-0.11.0 --encoder artifacts/multilingual-encoder --output artifacts/message-0.11.0 --version message-0.11.0
python -c "import shutil; shutil.copytree('data/paired-0.11.0', 'data/verification-0.11.0')"
python -m message.verify_repair --model artifacts/message-0.11.0 --data data/verification-0.11.0 --output artifacts/verification-message-0.11.0
python -m message.additional_validation regression --from-root data/indian-external-0.9.0 --root data/indian-external-0.11.0 --model artifacts/message-0.11.0 --training-data data/paired-0.11.0
python -m message.additional_validation evaluate --root data/indian-external-0.11.0 --model artifacts/message-0.11.0 --output artifacts/verification-message-0.11.0/indian.json --suite artifacts/verification-message-0.11.0/summary.json
python -m message.proof --model artifacts/message-0.11.0 --ocr artifacts/ocr --output artifacts/proof-message-0.11.0
```

The declared grid compares four sparse word/character configurations and six multilingual configurations on development data. The selected artifact carries encoder assets only if it uses them. Input snapshots stay immutable; verification writes to a separate copy. It reloads the saved artifact, reproduces the recorded internal test and channel metrics, and checks the current financial and paired-notification subsets separately. The Indian regression-copy command requires either identical protected training groups or a checksum-verified new training manifest explicitly protecting that frozen cohort.

Encoder files, preprocessing code, and exact inference dependencies are checked before model loading. Inference loads local files only and runs on CPU. The first/last 126 wordpieces bound encoder work; full-message lexical features also remain, with limited semantic coverage in long-message middles. These are experimental commands; passing code checks does not establish model acceptance.

## Private tracking and storage

MLflow tracking URI: `https://dagshub.com/Hanzala-Shadow/threatlens.mlflow`. Experiments: `message-baseline`, `message-broader-training`, and `message-validation`. Configure `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` at runtime with the owner's DagsHub username and existing access token. For a new run, add `--track` to the training command. The Colab publication cell requests the token through a hidden prompt, logs the completed run, pushes DVC data, and retrieves the model into an empty temporary cache to verify its checksum and inference. It removes temporary credential configuration afterward. No raw email bodies are logged to MLflow.

DVC remote name: `dagshub`, URL: `s3://dvc`, endpoint: `https://dagshub.com/Hanzala-Shadow/threatlens.s3`. DagsHub uses the access token as both the access key ID and secret access key, configured only in ignored `.dvc/config.local`. The publication helper creates that temporary configuration and removes it afterward. Track raw, processed, split, model, and OCR directories by DVC pointers. `dvc push` uploads their bytes to private DagsHub storage; commit only pointer files and configuration. MLflow and DVC have separate purposes: run evidence and reproducible data/artifact retrieval. Configuration follows the [DagsHub DVC documentation](https://dagshub.com/docs/integration_guide/dvc/).

## Run the service

Download the selected trusted artifact and OCR checkpoint directories from private storage. Do not accept uploaded model files. The pipeline checksum and exact scikit-learn version are checked before deserialization. A checksum detects corruption; the configured model directory itself must be trusted.

```bash
export MESSAGE_MODEL_DIR="$PWD/artifacts/message-0.6.0"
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
