# Private model preflight

Run these checks only where the private model directories are mounted. They
load the selected CPU artifacts and score fixed, harmless fixtures. The output
contains model versions and pass/fail state, not messages or row scores.

Use separate environments for the message and C8 URL services. The message
service lock targets Python 3.11; its CPU preflight also passed on Python 3.12
with the pinned sparse-model packages. The C8 environment uses Python 3.12 and
`url_explain/requirements-c8-service.in`; the older lexical URL lock pins a
different MLflow version.

```sh
python -m integration.private_model_preflight message --model-dir /private/artifacts/message-0.12.0
python -m integration.prepare_c8_linux --model-dir /private/artifacts/loadable_model
python -m integration.private_model_preflight url --model-dir /private/artifacts/loadable_model
```

The URL path must be the downloaded registered MLflow `loadable_model`
directory containing `MLmodel`, `code/`, and `artifacts/`. The loader verifies
its saved C8 threshold against the committed C8 report and fails closed if the
model or output contract differs. Set `URL_MODEL_DIR` to that same directory
when starting the URL API.

The registered C8 `MLmodel` stores two Windows-style relative artifact paths.
On Linux, `prepare_c8_linux` adds relative symlink aliases in the trusted,
writable local download. It checks the expected paths and targets, and leaves
the downloaded `MLmodel`, code, and weights unchanged. Run it once before
mounting that directory into a Linux container; it is safe to rerun.

For the scanner's complete engine and APK acceptance, use its existing
`scanner/docker/verify_runtime.py` with the pinned database snapshots and a
controlled APK in the private scanner environment. A `partial` response is
useful diagnostic evidence, but is not a complete scanner acceptance.

The final-system recording sequence and its current limitations are in
`integration/FINAL_DEMO.md`.
