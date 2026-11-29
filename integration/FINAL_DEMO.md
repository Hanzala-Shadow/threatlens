# Five-minute final-system demo

Start `threatlens-staging` (EC2 `i-02933ef17cedb7535`) before recording and
allow its containers to become healthy. The fixed public URL is
`https://13-211-83-120.sslip.io/`. Stop the instance after recording. The
Prometheus port remains private; use a tunnel from the demo computer:

```sh
ssh -i "$HOME/Downloads/threatlens_keypair.pem" \
  -L 19090:127.0.0.1:9090 ubuntu@13.211.83.120
```

Open `http://127.0.0.1:19090/alerts` locally. Never open port 9090 in the
EC2 security group.

| Time | Show | Evidence to narrate |
| --- | --- | --- |
| 0:00–0:45 | Public HTTPS page and one live message prediction | Selected message 0.12.0 classifier returns a label and confidence through the containerized service. |
| 0:45–1:30 | A URL or repository analysis and the service health view | Message, URL and scanner services are integrated behind the gateway. |
| 1:30–2:45 | Run the bounded fictional request drill below | Fifty accepted messages fill the monitor window. They are a distribution-shift simulation, not new labeled evidence. |
| 2:45–3:30 | Private Prometheus Alerts page | `ThreatLensInputOrPredictionDrift` fires for message size and score after its 30-second interval. |
| 3:30–4:35 | Run the private synthetic rehearsal below | A drift alert triggers a fixed challenger comparison; the decision retains the champion. |
| 4:35–5:00 | `demo-summary.json` and current registry/serving version | Synthetic data cannot justify promotion. No weights, registry version or serving model changed. |

On EC2, send at most 25 fictional messages through localhost:

```sh
cd /home/ubuntu/threatlens-eval-482ffa1
python3 -m integration.live_drift_drill \
  --endpoint http://127.0.0.1:8080/api/message \
  --count 25 --text-bytes 40
```

On the demo computer, send 25 through public HTTPS. These must be two ordinary
client addresses; do not spoof forwarding headers or bypass the gateway's
30-per-client hourly limit:

```sh
cd /home/hanzala/ThreatLens-runtime
python3 -m integration.live_drift_drill \
  --endpoint https://13-211-83-120.sslip.io/api/message \
  --count 25 --text-bytes 40
```

Wait for the Prometheus alert to change from pending to firing. Then, on EC2,
run one synthetic rehearsal with a *new* private output directory:

```sh
cd /home/ubuntu/threatlens-eval-482ffa1
source /home/ubuntu/threatlens-eval-venv/bin/activate
python -m integration.demo_drift_response \
  --champion-dir artifacts/message-0.12.0 \
  --data-dir data/coverage-0.12.0 \
  --baseline /home/ubuntu/threatlens-private/drift-baseline.json \
  --output /home/ubuntu/threatlens-private/demo-rehearsal-002
cat /home/ubuntu/threatlens-private/demo-rehearsal-002/demo-summary.json
```

The existing November 29 rehearsal used `demo-rehearsal-001`. Choose another
unused suffix if `002` already exists. Show `champion_retained`,
`model_artifact_written: false`, `registry_changed: false`, and
`serving_changed: false`. Do not describe this as a production retraining,
promotion, or executed rollback. It demonstrates the safe hold decision while
real intake remains closed until a newly labeled independent SMS/email batch
exists. The requested promotion/rollback demonstration is still outstanding.

The pull-request `frozen-message-eval` check still fails closed pending a
trusted private attestation path. The demo must not imply that CI/CD deployment
or fresh independent English acceptance has passed. Aggregate live-alert
evidence is stored outside Git in `~/Downloads/ThreatLens-final-evidence`.
