# Pull-request release gate

`.github/workflows/release-gate.yml` runs on every pull request. Its first jobs
check message, URL, scanner, gateway and release unit tests, plus generated contracts.
The private evaluator code is prepared to restore the frozen
`coverage-0.12.0` DVC snapshot and selected `message-0.12.0` artifact,
check complete data schema and split membership, then reload and score the
saved model at its saved threshold. It rejects a candidate with lower precision, recall or F1, higher
legitimate false-positive rate, or changed test denominators, both overall and
for SMS and email. The frozen champion is
`message/reports/repair-0.12.0-training.json`.

The GitHub plan rejected required-reviewer protection for the `private-eval`
environment. **Do not add DVC credentials to GitHub Actions pull-request
jobs.** PR code can change the workflow or evaluator and leak the private
benchmark. The required `frozen-message-eval` job now fails explicitly until
a trusted evaluation runner and verifiable result channel are implemented.
`integration.pull_release_benchmark` and `integration.release_gate` remain
available to run in controlled private compute, with credentials confined to
that environment. Never use `pull_request_target` to execute candidate code
with private credentials.

Install `integration/requirements-private-eval.txt` in an isolated private
environment before running the pull. It pins DVC and `pathspec==0.12.1`;
PathSpec 1.x removed an internal symbol still imported by this DVC release.
The DagsHub token is used as both S3 access key and secret, and should be
supplied only to the private process, not written to tracked configuration.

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
URL jobs passed. The `frozen-message-eval` job remains intentionally closed. The `main` branch
requires all four jobs with up-to-date status checks, including administrator
pushes. No merge or deployment is permitted while the private evaluation job
is failing. The existing message-service workflow is scoped to the message
runtime and message tests because repository-wide research scripts contain
pre-existing lint debt.
