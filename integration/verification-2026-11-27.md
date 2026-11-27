# Local integration verification — 27 November 2026

This report covers the combined `feature/message-image`, `feature/url-explain`,
and `feature/security-scanner` source in `feature/integration`. It is a local
source and fixture check, not private-model or deployment acceptance.

| Check | Result | Limit |
| --- | --- | --- |
| Message service and contract | 34 tests passed; downloaded `message-0.12.0` loaded and scored a harmless fixture on Linux CPU | OCR and broader service inputs remain unverified with real assets. |
| URL service, explanation, and C.8 adapter | 29 tests passed; registered C.8 loaded and scored a harmless URL on Linux CPU after local path aliases | The registered `MLmodel` has Windows-style artifact paths; container packaging is not yet accepted. |
| CPU fixture timing | Message: 30 scores, median 1.94 ms, p95 3.24 ms, peak process RSS 238.5 MiB. C.8: 12 scores, median 5.60 ms, p95 6.41 ms, peak process RSS 537.7 MiB. | Warm, serial scores on a 2-core/4-thread i5-7200U; excludes OCR, scanner, API overhead, concurrency, and container limits. |
| Scanner | 159 deterministic tests passed; 13 live tests deselected | Full-engine evidence in `scanner/reports/acceptance.json` is historical, dated 16 November. |
| Repository scan | Semgrep, checksum-verified Gitleaks, and checksum-verified OSV-Scanner ran against a controlled repository ZIP; all three reported `ok` and produced 12 sanitized findings in total | ClamAV lacked a verified signature database, so the overall scan was `partial`. |
| Cross-service chain | Message → URL → Semgrep repository scan → explanation passed and explained all three fixture findings | The classifiers and OCR were synthetic; the scanner correctly reported partial coverage. |

The selected private models were downloaded by the owner to separate local
directories and checked without rerunning any evaluation cohort. The message
preflight used scikit-learn 1.7.2. The C.8 preflight used the pinned CPU-only
PyTorch 2.13.0 and service dependencies. The C.8 download was left intact;
two relative symlink aliases addressed its Windows-style MLflow paths.
Transformers also warned that the saved `bos_token_id` and `eos_token_id`
exceed its 8,192-token vocabulary. The harmless-URL prediction completed, but
the warning needs review before container or deployment acceptance.

The scanner's actual source archive was also scanned: Semgrep returned `ok`
with no findings. The other engines were unavailable in that first pass. The
OSV check used an official PyPI advisory snapshot with its recorded generation
and checksum. The pinned ClamAV 1.5.4 package was verified and extracted, but
FreshClam rejected the downloaded daily database during its integrity test;
ClamAV coverage was therefore not counted as passing.

Before container acceptance, exercise real OCR and QR inputs, run
`scanner/docker/verify_runtime.py` with its pinned OSV and ClamAV snapshots
and a controlled APK, and measure full-service CPU latency and memory under
expected concurrency.
The local Docker daemon is reachable with `sudo`, but no ThreatLens image or
stack has been built or accepted in this verification.
