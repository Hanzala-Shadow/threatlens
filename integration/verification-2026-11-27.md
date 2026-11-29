# Local integration verification — 27–28 November 2026

This report covers the combined `feature/message-image`, `feature/url-explain`,
and `feature/security-scanner` source in `feature/integration`. It is local
service and container verification, not model-quality or deployment acceptance.

| Check | Result | Limit |
| --- | --- | --- |
| Message service and contract | 34 tests passed; downloaded `message-0.12.0` loaded on Linux CPU. The real FastAPI app returned 200 health and analyzed a controlled printed image with real PaddleOCR. OpenCV extracted a controlled QR URL. A separately built message container returned 200 health and `ok` for a controlled OCR+QR image using read-only private mounts. | These are controlled functional checks, not a new quality evaluation. |
| URL service, explanation, and C.8 adapter | 29 tests passed; registered C.8 loaded on Linux CPU after local path aliases. The standalone CPU URL image built and loaded the private artifact through one read-only mount. Host API checks returned 200 health, 200 `ok` classification with model version `c8-urlbert-mixture-v1`, 422 for an invalid URL, and 200 `ok` template explanation. The URL-only Compose service became healthy. | The registered `MLmodel` has Windows-style artifact paths, handled by relative aliases within the private artifact directory. This is functional container verification, not a new model-quality or full-stack load test. |
| CPU fixture timing | Message: 30 scores, median 1.94 ms, p95 3.24 ms, peak process RSS 238.5 MiB. C.8: 12 scores, median 5.60 ms, p95 6.41 ms, peak process RSS 537.7 MiB. | Warm, serial scores on a 2-core/4-thread i5-7200U; excludes OCR, scanner, API overhead, concurrency, and container limits. |
| Scanner | 161 current source tests passed; the earlier test image passed 160 offline tests. On 28 November, all four live Docker services became healthy and the full controlled acceptance suite passed, including a real open-source APK with `READ_SMS`. The MobSF adapter's handling of an `unknown` permission level was fixed and tested. | This is local functional acceptance, not a production deployment or malware-detection quality study. The final source Dockerfile must be rebuilt without the temporary local overlay before deployment. |
| Repository scan | The live scanner reported `ok` for a controlled repository ZIP. Semgrep, Gitleaks, OSV-Scanner, and ClamAV all completed; 12 sanitized findings were produced. | The ZIP is a controlled fixture, not an audit of every file in this repository. |
| Cross-service chain | A previous source-fixture chain covered message → URL → Semgrep repository scan → explanation and explained all three fixture findings. A separate real-model API check passed message → URL in separate Python environments and processes. | The source-fixture chain used synthetic classifiers and OCR; the real-model chain did not include a live scanner. |

The selected private models were downloaded by the owner to separate local
directories and checked without rerunning any evaluation cohort. The message
preflight used scikit-learn 1.7.2. The C.8 preflight used the pinned CPU-only
PyTorch 2.13.0 and service dependencies. The C.8 download was left intact;
two relative symlink aliases addressed its Windows-style MLflow paths.
Transformers also warned that the saved `bos_token_id` and `eos_token_id`
exceed its 8,192-token vocabulary. Controlled predictions completed in the
standalone image, but the artifact warning needs model-owner review before
deployment acceptance.

The owner restored the DVC OCR checkpoints locally. Both detector and
recognizer directories were present, and the controlled image check used the
real checkpoints. The QR-only case returned `partial` because it had no
meaningful message text to score; the URL was extracted successfully.

The scanner's actual source archive was previously scanned: Semgrep returned
`ok` with no findings. The other engines were unavailable in that first pass.
On 28 November, a fresh private OSV snapshot for PyPI, npm, crates.io, Go,
and RubyGems passed generation, checksum, and archive validation. Official
FreshClam 1.5.4 downloaded the current ClamAV databases; its built-in database
tests and detached-signature verification passed for main 63, daily 28194,
and bytecode 339. The local `tool-versions.json` and Compose example now pin
daily 28194 and the exact database file checksums. The earlier failed
FreshClam attempt is superseded by this verified snapshot.

The scanner image build used locally verified Linux wheels and tool binaries;
the image test ran with network access disabled. For the live run, the scanner
production image was rebuilt, then the fresh database pin and MobSF adapter
fix were applied in two local image overlay layers. The current source contains
both changes. The message image installed
71 pinned OCR dependency wheels from an offline, hash-locked wheelhouse. Its
local container previously passed the controlled OCR and QR check. Docker
briefly filled the 38 GiB system drive while unpacking that image. At the
owner's direction, the earlier message and scanner containers/images were
removed to free space for the URL build. Their private artifacts, wheelhouse,
source, and test evidence remain local. A new scanner stack is now running.

The URL image built with CPU-only PyTorch 2.13.0. It contains source and
dependencies, while the private C.8 artifact stays outside the image. Its
container runs as named UID/GID 10001, with a read-only root, 2 GiB memory
limit, two CPU cores, and one read-only model mount. MLflow's local tracing
directory points to writable `/tmp` tmpfs. This removed the earlier
read-only-path warning, and adding the user account removed MLflow's UID
lookup warning. The URL-only Compose container was healthy on
`127.0.0.1:8013`; observed post-start memory was about 399 MiB. It was removed
after verification to make room for the scanner stack. The saved model's
token-ID warnings remain for review.

The 28 November scanner suite used a checksum-verified `adbsms` 0.0.13 release
APK (SHA-256 `8a9fb81260e3ec7183089572f41ab39097dc69c6287ca0361055fb2d2492f97a`).
Its first scan was partial because MobSF returned `unknown` for
`READ_CELL_BROADCASTS` and the adapter rejected the report. After the focused
fix, the full suite passed on the current image: benign, EICAR, zipped EICAR,
repository, and APK scans returned `ok`; an over-limit archive returned the
expected error; a repository without a lockfile returned the expected partial
result. Eight invalid-input cases passed. The APK produced eight permission
findings, including `READ_SMS` and an explicitly `unknown` finding for
`READ_CELL_BROADCASTS`. Service isolation and post-scan cleanup checks passed;
the MobSF database had no scan rows or residual uploads. The full private
report is at `/home/hanzala/threatlens-private/scanner/live-verification-2026-11-28.json`.

The scanner stack remains healthy locally on `127.0.0.1:8012`, with about
2.1 GiB of disk space free after its image builds. The verified URL container
was rotated out; the message container also remains absent. Before full-stack
acceptance, rebuild the updated scanner image directly from its Dockerfile,
restore the message and URL services, and measure combined-service CPU latency
and memory under expected concurrency. No deployment has been performed.
