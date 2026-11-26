# ThreatLens scanner service

The scanner implements `POST /v1/scanner/scan` using the shared version 1.0
request and response envelope. It accepts APKs, repository ZIPs, and files
from the configured read-only jobs directory. The service returns a per-tool
coverage record and sanitized findings; a response is `partial` when at least
one requested check cannot complete.

| Input | Checks |
| --- | --- |
| APK | MobSF, ClamAV |
| Repository ZIP | Semgrep, Gitleaks, OSV-Scanner, ClamAV |
| File | ClamAV |

The API, adapters, extraction limits, rules, deployment checks, and pinned
dependencies are in this directory. The container configuration is in
[`docker/compose.yaml`](docker/compose.yaml). The scanner accepts only staged
artifact IDs; it does not fetch URLs or Git repositories from a request.

Run the deterministic checks from the repository root with
`python -m pytest scanner/tests -q -k 'not live'`. Live engine acceptance
requires the pinned tools, database snapshots, and MobSF service configured
by the Docker setup. `reports/acceptance.json` records a historical acceptance
run and does not establish the state of a new deployment.
