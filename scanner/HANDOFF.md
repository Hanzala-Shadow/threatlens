# ThreatLens scanner handoff

Owner: Abdul Moeed (23L-0686). Service: `scanner.scan`, port `8012`.
Development branch: `feature/23l-0686-security-scanner`; PR targets the team’s `main`.

## Status and scope

All five adapters and the standalone Docker deployment are implemented. On
16 November 2026 the real Docker API checks passed for a benign file, EICAR,
EICAR in a ZIP, an archive exceeding scanner coverage, a seeded repository,
a repository without a lockfile, and a team-owned APK. Every required repository
check completed for the seeded fixture; MobSF retained `android.permission.READ_SMS`
as a capability, without declaring the APK malicious. Signature/advisory updates
are separate operator work. Shared gateway, frontend, message/URL services and
AWS deployment remain team-owned.

`tool-versions.json` pins tools, rules and signature hashes. Sanitized responses
are in `examples/`; `reports/acceptance.json` records the final runtime evidence.
Scanner-owned JSON schemas are in `contract/`, generated with
`python -m scanner.export`. Shared message contracts are not changed.

## Verified release results

- Local deterministic suite: 165 passed, no failures.
- Clean isolated Linux test image: 165 passed, no failures.
- Real offline tool tests: 12 passed; the optional online OSV test is excluded.
- Real API: seven fixture outcomes plus eight invalid-input/artifact cases passed.
- Deployment isolation, source hashes and zero tool/file/database residue verified.

The saved report includes exact serving-image IDs, source hashes, OSV archive
provenance, tool versions and sanitized envelopes. It contains no runtime keys.

## Local testing page

Open **http://127.0.0.1:8014** to test files in a browser. The page shows live
scanner readiness, file/type selection, per-tool coverage, findings, warnings,
and the exact JSON response with copy/download controls. The scanner remains on
8012 and keeps its original artifact-ID JSON contract. This optional test harness
is owned inside `scanner/lab/`; it does not replace the shared team frontend.

Start Docker Desktop and the scanner stack, then run from the repository root:

```sh
docker compose --env-file artifacts/docker/stack.env -f scanner/docker/compose.yaml up -d
scanner/.venv/bin/python -m scanner.lab
```

Keep the second terminal running and open http://127.0.0.1:8014. Select a file
(or click **Use a benign sample**), choose File, Repository ZIP or Android APK,
and click **Run scanner**. Review findings and scroll to **JSON response**.
`ok` describes completed checks; it is not a safety verdict. Ctrl+C in that
terminal stops the page; the Docker scanner can continue running separately.

The page reads only the job-directory setting from the private stack env file.
`--env-file` selects another private configuration; `--jobs-root` can explicitly
select the same directory mounted by the scanner; `--port` changes the loopback
UI port. It never accepts server-side paths or upstream URLs from the browser.
Selected filenames stay in the page. Uploads use random opaque IDs, actual-byte
limits and a single admitted request. Temporary copies and job files are removed
after success, scanner failure or timeout. Host/origin and custom-header checks
prevent ordinary cross-site submissions and DNS rebinding to the local harness.

Validation on 17 November 2026: 16 harness tests passed; the combined deterministic
suite passed 181 tests. Installed Chrome verified real benign-file, seeded
repository and controlled-APK scans, correct findings, no JavaScript exceptions,
and a mobile layout without horizontal overflow. Browser artifacts stay private
under ignored `artifacts/lab-browser/`. Run the combined suite with:

```sh
scanner/.venv/bin/python -m pytest scanner/tests scanner/lab/tests -q -k 'not live'
```

## Python setup and deterministic tests

Use Python 3.11 from the repository root:

```sh
python3 -m venv scanner/.venv
scanner/.venv/bin/python -m pip install -r scanner/requirements.lock
scanner/.venv/bin/python -m pytest scanner/tests -q -k 'not live'
```

These tests require no other ThreatLens service, real scanner binary or model.
They cover strict fields, IDs, envelopes, symlinks, ZIP paths and limits,
redaction, tool failures, request deadlines, cancellation and process cleanup.
A Starlette TestClient deprecation warning is currently expected with the pinned
HTTPX dependency; it does not affect the scanner protocol.

For local adapter development:

```sh
JOBS_ROOT=/absolute/private/jobs scanner/.venv/bin/python -m uvicorn scanner.app:app --host 127.0.0.1 --port 8012
```

Direct uvicorn mode is for controlled development. Its health endpoint stays
503 until deployment startup verification has completed. The supported ready
standalone deployment is Docker below. Do not manually set
`SCANNER_DEPLOYMENT_READY`: the deployment launcher sets it after verification.

## Standalone Docker setup

The verified platform is Intel/macOS with Docker Engine 28.0.4, Compose 2.34.0,
Linux amd64 containers and approximately 7 GiB assigned to Docker (8 virtual
CPUs available). Allow about 7–8 GiB Docker memory for this stack. Each analysis
service has a 2 GiB ceiling; existing unrelated containers also need headroom.
The scan acceptance run stays within the agreed tool budgets; Semgrep’s budget
has not been extended to conceal slow or incomplete scans.

Prepare checksum-verified Linux tools and pinned wheels outside the serving stack:

```sh
scanner/.venv/bin/python -m scanner.docker.prepare --output artifacts/docker/build-inputs
```

This fetches pinned packages from their official distribution sources and records
hashes. Docker dependency installation runs offline with wheel hashes enforced.
Prepare advisory data independently:

```sh
scanner/.venv/bin/python -m scanner.provision_osv --output artifacts/osv/snapshots/NEW-SNAPSHOT
```

Use a new directory for each update. Five archives (PyPI, npm, crates.io, Go,
RubyGems) are pinned by source generation and SHA-256. The command prints the
snapshot directory and content-derived revision. For the exact accepted release,
obtain the private approved OSV and ClamAV snapshots from the service owner.
ClamAV requires engine 1.5.4 and frozen daily revision 28183, main 63, bytecode 339;
all six CVD/signature file hashes are recorded in `tool-versions.json`. Serving
startup verifies every pinned database hash. FreshClam must run separately against
a staging directory, never against the read-only serving snapshot. Updating ClamAV
requires reviewing the new signature snapshot and updating metadata, not just
changing an environment variable. No runtime database or APK is committed.

Create a private environment file from `scanner/docker/.env.example`. Set:

| Variable | Value |
| --- | --- |
| `SCANNER_BUILD_INPUTS` | Absolute verified build-input directory |
| `JOBS_DIRECTORY` | Absolute existing private job directory |
| `OSV_SNAPSHOT` | Absolute directory containing `snapshot.json` and `osv-scanner/` |
| `OSV_DATABASE_REVISION` | `revision` from that snapshot’s JSON |
| `CLAMAV_SNAPSHOT` | Absolute verified ClamAV CVD/signature directory |
| `CLAMAV_DATABASE_REVISION` | `28183` for the accepted snapshot |
| `MOBSF_API_KEY` | Private locally generated value, shared only by this dedicated stack |

Keep the file under ignored `artifacts/docker/stack.env`, mode 0600, and never
commit or print its contents. The current machine already has this file and all
required snapshots. It can start directly with:

```sh
docker compose --env-file artifacts/docker/stack.env -f scanner/docker/compose.yaml build
docker compose --env-file artifacts/docker/stack.env -f scanner/docker/compose.yaml up -d
docker compose --env-file artifacts/docker/stack.env -f scanner/docker/compose.yaml ps
curl --fail http://127.0.0.1:8012/healthz
```

Expected health: HTTP 200, `{"status":"ok"}`. Initial database hashing, ClamAV
loading and MobSF migrations can take several minutes; missing or mismatched
inputs block startup. No other ThreatLens service is required. Only the ingress
relay publishes a port, bound to loopback. To stop this stack without deleting
volumes or affecting other projects:

```sh
docker compose --env-file artifacts/docker/stack.env -f scanner/docker/compose.yaml stop
```

## Requests and coverage

The gateway stores immutable original bytes at
`JOBS_ROOT/<job_id>/<artifact_id>` and sends JSON to `POST /v1/scanner/scan`.
`artifact_id` is exactly 32 lowercase hex characters; both IDs are lowercase
canonical UUIDs. Client filesystem paths and repository URLs are rejected.
`repo_zip` requires `commit_sha`, null for manually uploaded ZIPs. A supplied SHA
is provenance echoed from the gateway, never proof checked by the scanner.

```json
{
  "schema_version": "1.0",
  "job_id": "11111111-1111-4111-8111-111111111111",
  "request_id": "22222222-2222-4222-8222-222222222222",
  "input": {"kind": "repo_zip", "artifact_id": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "commit_sha": null}
}
```

| Input | Planned tools, in order | Byte limit |
| --- | --- | --- |
| `file` | ClamAV | 25 MiB |
| `repo_zip` | Semgrep, Gitleaks, OSV-Scanner, ClamAV | 50 MiB |
| `apk` | MobSF, ClamAV | 100 MiB |

ZIP extraction rejects unsafe paths, links, encrypted entries, duplicate targets
and special files; it enforces 5,000 entries and 200 MiB extracted bytes. Nested
archives are not unpacked by the service. ClamAV has its own bounded archive
inspection and reports incomplete coverage as failure.

An accepted execution returns HTTP 200 with `ok`, `partial` or `error`. Every
planned tool has one check when results are available. Findings do not make a
completed check fail. No completed check yields `NO_CHECKS_COMPLETED` with a null
result; no lockfile yields an OSV `skipped` check and partial coverage when the
other tools finish. Invalid inputs return 422; byte limits return 413. Findings
are sanitized, deduplicated, stably sorted and numbered `scan-N`. Raw source,
credential values and private tool reports are excluded from responses/logs.

## Real acceptance and cleanup

A harmless team-owned APK’s source is provided under
`tests/fixtures/android-demo/`. It declares READ_SMS and displays static text;
it never requests the permission at runtime or reads SMS. It was built with
Java 21.0.9, Gradle 9.1.0, Android Gradle Plugin 9.0.1, platform 35 and build tools
36.0.0. With that Android SDK configured, build only this controlled fixture:

```sh
gradle --project-dir scanner/tests/fixtures/android-demo --no-daemon :app:assembleDebug
```

The debug APK goes under that project’s ignored `app/build/` directory. APK
analysis remains static: do not install or launch it. Debug signing/build metadata
can change the APK hash across machines. The accepted artifact hash is retained
in the report; no private signing key is committed.

Run the real API matrix against the ready stack:

```sh
PYTHONPATH=. scanner/.venv/bin/python scanner/docker/verify_runtime.py \
  --env-file artifacts/docker/stack.env \
  --apk /absolute/path/to/team-demo.apk \
  --output artifacts/docker/runtime-acceptance.json
```

The verifier creates and removes private fixtures. It checks actual findings and
hashes, no-lockfile partial coverage, invalid requests/artifacts, memory/PID limits,
non-root users, dropped capabilities, seccomp, blocked analysis-service Internet
access, read-only mounts, noexec scratch, and absence of tool/file/database residue.
Reports contain sanitized envelopes and deployment properties, not API keys.
`--fixtures` selects cases; `--resume` retains previous scan results when requested.

Build and run deterministic tests inside the pinned Linux image:

```sh
docker build --build-context inputs=/absolute/path/to/artifacts/docker/build-inputs \
  --target test -t threatlens-scanner-tests:local -f scanner/docker/Dockerfile .
docker run --rm --init --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true --security-opt seccomp=scanner/docker/seccomp.json \
  --memory 2g --memory-swap 2g --cpus 2 --pids-limit 128 \
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=536870912,mode=1777 threatlens-scanner-tests:local
```

The optional `live` pytest cases additionally require the pinned tool environment,
read-only database snapshots, and a private MobSF endpoint/key plus
`MOBSF_TEST_APK`. `test_live_osv` intentionally queries online advisories and is
excluded from offline deployment acceptance; all other live cases were executed
successfully, including vulnerable dependencies in every supported ecosystem.

## Limits and release review

Semgrep 1.182.1 covers the pinned Python shell/eval patterns; Gitleaks 8.30.1 covers
the documented generic API/GitHub token patterns. OSV 2.3.0 scans explicit supported
lockfiles/manifests without installing dependencies, resolving transitive packages,
or running call analysis. MobSF 4.4.2 emits dangerous manifest permissions only;
component/code findings and dynamic analysis are outside this adapter’s coverage.
These limits are deliberate and should remain visible in the combined UI.

ClamAV, Semgrep, Gitleaks and OSV each have a 60-second tool budget. MobSF static
analysis has 180 seconds plus a five-second cleanup allowance. A single admitted
scan worker and a 300-second whole-request deadline bound combined execution;
additional scans receive a retryable busy response. Cancellation terminates tool
groups and removes private scratch. A timed-out MobSF server scan can require
operator cleanup; never reuse an instance retaining private data.

The Compose stack uses explicit seccomp, no-new-privileges, dropped capabilities,
read-only roots/data, separate scratch and resource limits. Controlled fixture
verification does not establish a hardened sandbox for arbitrary hostile content.
A clean result never proves safety.

PR #3’s GitGuardian history finding concerns a synthetic test token in commit
3371744, removed from current source by c38ebbc. Runtime verification now generates
that fixture value. No real service credential was involved. The GitGuardian
incident may require owner review as a false positive; shared history was not
rewritten and the check was not bypassed.
