# Local integration verification — 27 November 2026

This report covers the combined `feature/message-image`, `feature/url-explain`,
and `feature/security-scanner` source in `feature/integration`. It is a local
source and fixture check, not private-model or deployment acceptance.

| Check | Result | Limit |
| --- | --- | --- |
| Message service and contract | 34 tests passed | Synthetic model and OCR fixtures; the private `message-0.12.0` artifact was not loaded. |
| URL service, explanation, and C.8 adapter | 29 tests passed | The C.8 predictor was a fixture; the registered artifact was not loaded on Linux. |
| Scanner | 159 deterministic tests passed; 13 live tests deselected | Full-engine evidence in `scanner/reports/acceptance.json` is historical, dated 16 November. |
| Repository scan | Semgrep, checksum-verified Gitleaks, and checksum-verified OSV-Scanner ran against a controlled repository ZIP; all three reported `ok` and produced 12 sanitized findings in total | ClamAV lacked a verified signature database, so the overall scan was `partial`. |
| Cross-service chain | Message → URL → Semgrep repository scan → explanation passed and explained all three fixture findings | The classifiers and OCR were synthetic; the scanner correctly reported partial coverage. |

The scanner's actual source archive was also scanned: Semgrep returned `ok`
with no findings. The other engines were unavailable in that first pass. The
OSV check used an official PyPI advisory snapshot with its recorded generation
and checksum. The pinned ClamAV 1.5.4 package was verified and extracted, but
FreshClam rejected the downloaded daily database during its integrity test;
ClamAV coverage was therefore not counted as passing.

Before container acceptance, load the private selected model directories with
`python -m integration.private_model_preflight`, exercise real OCR and QR
inputs, run `scanner/docker/verify_runtime.py` with its pinned OSV and ClamAV
snapshots and a controlled APK, and measure CPU latency and memory. The C.8
registered artifact was packaged on Windows and needs a Linux load check.
The local Docker daemon is reachable with `sudo`, but no ThreatLens image or
stack has been built or accepted in this verification.
