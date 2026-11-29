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
target `up`. A controlled message request appeared in the Prometheus request
counter, and the three rules loaded. The public HTTPS `/internal/metrics` route
returned 404 after the updated Caddyfile was installed; the loopback route
continued to serve metrics. The message reference was installed later on 29
November; a local scrape showed the gateway target `up`. The staging instance
is currently stopped to save credits. No live HTTP drift alert or production
retraining is claimed. `integration/demo_drift_response.py` provides a
separate synthetic rehearsal; see `integration/RETRAINING.md`.
