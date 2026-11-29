# Local classifier containers

These two CPU services use the selected `message-0.12.0` and registered C.8
artifacts. The images contain source and dependencies only. Keep model weights,
OCR checkpoints, and job inputs in private directories and mount them read-only.

Prepare an offline wheelhouse in a private directory, then build from the
repository root. The preparation step checks wheel names and versions against
the source lock and records SHA-256 digests of the downloaded files, so the
offline image build uses those exact bytes.

```sh
export MESSAGE_WHEELHOUSE="$HOME/threatlens-private/container-wheels/message"
mkdir -p "$MESSAGE_WHEELHOUSE"
python3 -m pip download --index-url https://pypi.org/simple --timeout 120 --retries 5 \
  --no-deps --only-binary=:all: -r message/requirements-ocr.lock -d "$MESSAGE_WHEELHOUSE"
python3 -m integration.docker.prepare_message_wheels --directory "$MESSAGE_WHEELHOUSE"
sudo docker buildx build --load --build-context "wheels=$MESSAGE_WHEELHOUSE" \
  -f integration/docker/Dockerfile.message -t threatlens-message:local .
sudo docker buildx build --load -f integration/docker/Dockerfile.url -t threatlens-url:local .
```

Prepare a private jobs directory. The C.8 directory must contain `MLmodel`,
`code/`, and `artifacts/`; on Linux, first run
`python -m integration.prepare_c8_linux --model-dir "$HOME/threatlens-private/url"`
in the C.8 environment. The OCR directory must contain both versioned
checkpoint subdirectories.

Set the four host paths in the shell and start the services:

```sh
export MESSAGE_MODEL_DIR_HOST="$PWD/artifacts/message-0.12.0"
export OCR_DIR_HOST="$PWD/artifacts/ocr"
export URL_MODEL_DIR_HOST="$HOME/threatlens-private/url"
export JOBS_DIRECTORY_HOST="$HOME/threatlens-private/jobs"
mkdir -p "$JOBS_DIRECTORY_HOST"
sudo --preserve-env=MESSAGE_MODEL_DIR_HOST,OCR_DIR_HOST,URL_MODEL_DIR_HOST,JOBS_DIRECTORY_HOST,MESSAGE_WHEELHOUSE \
  docker compose -f integration/docker/compose.yaml up -d --no-build
```

Both health endpoints should return `{"status":"ok"}` on local ports 8011
and 8013. The message endpoint is `/v1/message/analyze`; the URL endpoint is
`/v1/url/classify`. A healthy endpoint proves the private artifact loaded,
not model quality on independent data. Stop the stack with `docker compose
-f integration/docker/compose.yaml stop`. Keep the containers until the owner
has verified deployment, then remove only this Compose project's containers.

The scanner has a separate Compose stack in `scanner/docker/compose.yaml` and
requires verified OSV and ClamAV database snapshots plus MobSF for full live
acceptance. Its test image can run the offline suite without those snapshots.

Check free disk space before building both classifiers. On the local 38 GiB
drive, unpacking the message image briefly consumed all remaining space even
with 5.4 GiB free at build start. Allow substantially more headroom for the
URL and MobSF images and advisory/signature snapshots; do not run their builds
on a nearly full system drive.
