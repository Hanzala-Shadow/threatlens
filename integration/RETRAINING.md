# Controlled message drift response

`integration/retrain_message.py` prepares a CPU-only challenger after a
reviewed, newly labelled batch is available. It never updates the running
container, DVC pointer, or MLflow champion alias. Input data and any accepted
candidate artifact must stay in private compute.

The new CSV uses exactly these columns:

```text
message_id,text,label,source,group_id
```

Supply a separate JSON manifest with `schema_version: 1`, the CSV's
`batch_sha256`, `source_role: "new_labeled_drift_batch"`,
`independent_of_frozen_test: true`, `labels_human_reviewed: true`, a
`source_description`, and `collected_at_utc`. Review these assertions against
the actual source before use. Merely changing IDs or groups on old evaluation
messages does not make them independent.
The `source` field must begin with `new_sms_` or `new_email_`; this naming
rule is an intake check, not proof of provenance.

In an authorized private environment with the complete frozen DVC snapshot:

```sh
python -m integration.retrain_message \
  --champion-dir artifacts/message-0.12.0 \
  --data-dir data/coverage-0.12.0 \
  --batch /private/new-batch.csv \
  --batch-manifest /private/new-batch-manifest.json \
  --output /private/retraining-run-001
```

The script rejects malformed inputs, duplicate IDs, and group overlap with
the original snapshot. It makes a deterministic whole-group split of the new
batch, fits the same financial word/character Logistic Regression with fixed
`C=4`, uses the selected 0.12.0 threshold without searching on either test,
and compares the challenger with the champion on the original frozen test and
new batch holdout. Both comparisons must be non-regressing. A failed comparison
writes only an aggregate rollback report; a passing comparison writes an
eligible challenger artifact, still marked pending further evaluation.

The stopped staging EC2 host has the private DVC-restored training snapshot;
the laptop does not. No newly labelled batch exists, so no real retraining,
registry entry, promotion, or rollback has occurred. A challenger must also
pass fresh independent original-English SMS and email acceptance before
production promotion. Unlabelled drift alone cannot establish that a
challenger is better.

For a demonstration without new data, run the segregated synthetic rehearsal
on the private EC2 host after starting and warming it:

```sh
cd /home/ubuntu/threatlens-eval-482ffa1
source /home/ubuntu/threatlens-eval-venv/bin/activate
python -m integration.demo_drift_response \
  --champion-dir artifacts/message-0.12.0 \
  --data-dir data/coverage-0.12.0 \
  --baseline /home/ubuntu/threatlens-private/drift-baseline.json \
  --output /home/ubuntu/threatlens-private/demo-rehearsal-001
```

The command verifies the reference hashes against the frozen champion,
simulates 50 requests through the gateway's `Monitor`, and requires a drift
alert. That alert triggers one fixed-parameter retraining attempt on 160
fictional, visibly labelled SMS/email examples. It compares aggregate
challenger and champion metrics on the frozen internal test and the synthetic
holdout. The output contains only aggregate reports and a decision to retain
the champion; synthetic mode cannot write model weights, change MLflow, or
update the running service. The temporary fictional CSV is deleted. Use a new
private output directory each time. Do not describe this as a live HTTP alert,
new independent acceptance, production promotion, or evidence of model
quality. The real path above remains gated on reviewed, independent data.

On 29 November 2026, the private EC2 rehearsal emitted a message-size drift
alert (PSI 20.19), completed the fixed comparison, and returned
`champion_retained`. The synthetic comparison gate passed, but the rehearsal
still wrote no candidate model artifact and made no registry or serving change.
Only aggregate JSON reports remain in the private output directory.

MLflow logging and registry promotion for a future genuine batch still need
their trusted execution and approval path. The pull-request fixed-data gate
also remains fail-closed until a trusted private evaluation can attest to its
result without exposing DVC credentials to pull-request code.
