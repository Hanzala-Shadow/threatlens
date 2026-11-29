# ThreatLens gateway monitoring

The web gateway publishes Prometheus text at `127.0.0.1:8080/internal/metrics`.
Its counters and latency histogram use only fixed route and status categories.
Input length and primary model-score histograms contain five bins; submitted
text, URLs, repository names, IP addresses, and row scores are never exported.
The public Caddy route returns 404 for `/internal/*`.

On the EC2 host, from the runtime checkout:

```sh
sudo docker compose -f integration/monitoring/compose.yaml up -d
curl -fsS http://127.0.0.1:8080/internal/metrics | head
curl -fsS http://127.0.0.1:9090/-/healthy
curl -fsS 'http://127.0.0.1:9090/api/v1/alerts'
```

Prometheus keeps seven days of samples with a 150 MB TSDB cap and listens only
on loopback. Its container has a 384 MB memory limit. Use an SSH tunnel to
inspect its UI without opening a security-group port:

```sh
ssh -L 9090:127.0.0.1:9090 ubuntu@13.211.83.120
```

Then open `http://127.0.0.1:9090/alerts`. The rules cover gateway 5xx rate,
p95 latency, and input/prediction distribution drift. Alert state is visible
locally in Prometheus; no external notification destination is configured.

Drift alerts require an explicit frozen reference. The staging EC2 host has
one for message traffic, built from the selected 0.12.0 model and DVC-restored
`data/coverage-0.12.0` validation role. To rebuild it in another authorized
private environment, run:

```sh
python -m integration.web.build_drift_baseline \
  --model-dir artifacts/message-0.12.0 \
  --data-dir data/coverage-0.12.0 \
  --output "$HOME/threatlens-private/drift-baseline.json"
```

The builder verifies the dataset and split manifest, scores the previously
frozen validation role, and writes only aggregate bin counts with mode 0600.
It does not change the classifier or threshold. Staging enables the baseline
through `threatlens-web.service.d/drift-baseline.conf`. On a new host, add
`--drift-baseline /home/ubuntu/threatlens-private/drift-baseline.json` to the
web service's `ExecStart`, then restart it. The current builder provides a
message reference only; URL and scan inputs need their own reviewed reference
before those route-level drift alerts are valid.

The drift statistic is population stability index over the latest 50 requests,
with an alert threshold of 0.2 and no labels. This detects distribution shift,
not reduced accuracy. A drift alert should initiate review of new labeled data;
it must never auto-promote a model on its own.

On 29 November 2026 the staging EC2 host ran Prometheus 3.16.0 with its gateway
target `up`. The public HTTPS `/internal/metrics` route returned 404; the
loopback route continued to serve metrics. With the message reference loaded,
50 clearly fictional 40-byte messages were sent through the live HTTP gateway:
25 from localhost and 25 through public HTTPS. All 50 returned 200. The
gateway reported `threatlens_drift_alert` equal to 1 for both message size and
score; Prometheus showed two `ThreatLensInputOrPredictionDrift` alerts firing
after the 30-second rule interval. The aggregate evidence and Prometheus
screenshot are saved outside Git in the local `Downloads/ThreatLens-final-evidence`
folder. No model or threshold changed. The staging instance was stopped again
to save credits.

To repeat this bounded live drill while the instance is running, use
`integration/live_drift_drill.py` from two ordinary client addresses. The
gateway permits 30 analysis requests per client per hour, so send at most 25
from each address and avoid other demo traffic in that hour. For example, run
25 against `http://127.0.0.1:8080/api/message` on EC2 and 25 against the public
`https://13-211-83-120.sslip.io/api/message` from a separate client. The script
rejects non-fictional text and more than 25 requests per invocation. Inspect
`/internal/metrics` and `http://127.0.0.1:9090/alerts` through the SSH tunnel.
This verifies the alert path, not reduced model accuracy. The separate
`integration/demo_drift_response.py` exercises a synthetic retraining and
champion-retention decision; see `integration/RETRAINING.md`. Genuine retraining
still requires newly labeled, independent data.
