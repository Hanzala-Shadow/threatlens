# Private model preflight

Run these checks only where the private model directories are mounted. They
load the selected CPU artifacts and score fixed, harmless fixtures. The output
contains model versions and pass/fail state, not messages or row scores.

Use separate Python 3.12 environments for the message and C8 URL services.
The C8 environment uses `url_explain/requirements-c8-service.in`; the older
lexical URL lock pins a different MLflow version.

```sh
python -m integration.private_model_preflight message --model-dir /private/artifacts/message-0.12.0
python -m integration.private_model_preflight url --model-dir /private/artifacts/loadable_model
```

The URL path must be the downloaded registered MLflow `loadable_model`
directory containing `MLmodel`, `code/`, and `artifacts/`. The loader verifies
its saved C8 threshold against the committed C8 report and fails closed if the
model or output contract differs. Set `URL_MODEL_DIR` to that same directory
when starting the URL API.

For the scanner's complete engine and APK acceptance, use its existing
`scanner/docker/verify_runtime.py` with the pinned database snapshots and a
controlled APK in the private scanner environment. A `partial` response is
useful diagnostic evidence, but is not a complete scanner acceptance.
