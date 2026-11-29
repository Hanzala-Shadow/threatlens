# Pull-request release gate

`.github/workflows/release-gate.yml` runs on every pull request. Its first jobs
check message, URL, scanner, gateway and release unit tests, plus generated contracts.
Its second job restores the private frozen `coverage-0.12.0` DVC snapshot and
selected `message-0.12.0` artifact, checks the complete data schema and split
membership, then reloads and scores the saved model at its saved threshold.
The gate rejects a candidate with lower precision, recall or F1, higher
legitimate false-positive rate, or changed test denominators, both overall and
for SMS and email. The frozen champion is
`message/reports/repair-0.12.0-training.json`.

Before enabling that job in GitHub, create a protected `private-eval`
environment and add **read-only** DVC object-store credentials as environment
secrets `DVC_READONLY_ACCESS_KEY_ID` and `DVC_READONLY_SECRET_ACCESS_KEY`.
Configure those credentials for only the DagsHub DVC objects required by the
gate. The workflow rejects fork PRs, which cannot safely receive these
secrets. Require both jobs and current-branch status checks in the branch
protection rule. Until the environment, secrets, and branch protection exist,
the workflow file alone does not enforce release policy. Never use
`pull_request_target` to execute a candidate checkout with private credentials.

The candidate directory is currently `artifacts/message-0.12.0`. A new message
version needs its own DVC pointer and an explicit workflow update to pull and
score it. A derived challenger carries its separate batch and split lineage;
the gate still restores the unchanged 0.12.0 test snapshot. The benchmark role
and expected test hashes must remain unchanged.
Observed external cohorts and reserved data are outside this gate and must
not be used to select model parameters or thresholds. The URL C.8 model does
not yet have a private PR evaluation gate; do not describe this workflow as
covering both classifiers or as proof of external English acceptance.

On 29 November 2026, draft PR #4 ran the new workflow. The unit, scanner, and
URL jobs passed. The `frozen-message-eval` job failed closed because the
`private-eval` environment has no read-only DVC secrets. The `main` branch
requires all four jobs with up-to-date status checks, including administrator
pushes. No merge or deployment is permitted while the private evaluation job
is failing. The existing message-service workflow is scoped to the message
runtime and message tests because repository-wide research scripts contain
pre-existing lint debt.
