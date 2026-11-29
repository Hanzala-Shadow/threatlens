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

The current host has only inference artifacts, not the private training
snapshot or a newly labelled batch. No real retraining run, registry entry,
promotion, or rollback has occurred. A model must also pass independent
original-English SMS and email acceptance before a production promotion.
The retraining step is deliberately separate from the drift alert: unlabeled
drift alone cannot establish that a challenger is better. MLflow logging,
registry comparison, approved promotion, and an end-to-end alert-triggered
run remain to be implemented and demonstrated.
