# AWS Free-plan staging runbook

This is a CPU-only, single-host staging path for the selected message 0.12.0,
registered C.8 URL, and scanner services. It transfers the current local
integration source and the private runtime inputs directly over SSH. It does
not push models, snapshots, credentials, or job data to Git. The scanner image
must be rebuilt from the current source on EC2; the local live image used a
small overlay after its initial build.

## Host choice and cost boundary

For an AWS Free account created on or after July 15, 2025, try one
**Free Tier eligible `m7i-flex.large`** with an x86_64 Ubuntu 24.04 LTS AMI
and a **100 GiB gp3 root EBS volume**. This is a capacity trial for a serial
demonstration, not a verified deployment size. AWS lists this type at 2 vCPU,
8 GiB RAM, and a 40% sustained CPU baseline per vCPU. The scanner alone has
a 7 GiB recommended Docker memory setting, and all six service memory limits
sum to about 10.1 GiB. An 8 GiB host may fail when the complete stack runs
or scans under load. Build sequentially, bring up the scanner first, then
add the classifiers and test the full chain. Stop if the host swaps heavily,
OOM-kills a container, or cannot meet the required response time. A split
deployment across two eligible hosts would need additional private-network
integration before it is ready; do not assume it already works. A GPU is
unnecessary for the selected CPU inference artifacts.

Check the [AWS EC2 Free Tier eligibility table](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html)
for the account creation date and verify that the launch console marks the
instance type and AMI eligible. Accounts created before July 15, 2025 have
different eligible types, and their micro instances are too small for this
stack. `m7i.xlarge` is not on the new-account eligible list and is outside
this Free-plan handoff.

For a Pakistan-based demonstration, Asia Pacific (Mumbai, `ap-south-1`) is a
reasonable region to try first if the instance is offered there. The current
staging instance is in Asia Pacific (Sydney, `ap-southeast-2`). Free Tier
eligible does not mean unlimited zero-cost usage: eligible EC2, EBS, and public
IPv4 consumption draw down the Free account credit balance. Confirm the
remaining credit, instance availability, storage allowance, and seven-day
estimate in [AWS Billing](https://console.aws.amazon.com/billing/home) and
the [AWS Pricing Calculator](https://calculator.aws/) before launch. The
[AWS Free plan](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html)
incurs no charges, but the account closes when credits are exhausted or the
six-month period ends. Do not add a NAT Gateway, load balancer, or GPU instance
for this one-week staging setup.

## Launch and transfer

1. In EC2, select `ap-south-1` if available and launch Ubuntu 24.04 LTS
   **amd64** on Free Tier eligible `m7i-flex.large` with a 100 GiB gp3 root
   volume. Use an SSH key
   pair. Restrict security-group port 22 to
   your current public IP. Leave ports 8011, 8012, and 8013 closed; the Compose
   files bind those APIs to loopback. Keep the instance and volume in one
   region. Set a budget alert below the remaining credit balance.
2. Install Docker Engine, Buildx, and the Compose plugin using the official
   [Ubuntu installation instructions](https://docs.docker.com/engine/install/ubuntu/).
   Confirm `sudo docker compose version` and `uname -m` (`x86_64`).
3. On the owner's machine, from `/home/hanzala/ThreatLens-runtime`, run:

   ```sh
   python3 integration/aws/transfer.py check
   python3 integration/aws/transfer.py send \
     --remote ubuntu@EC2_PUBLIC_IP \
     --identity "$HOME/.ssh/YOUR_EC2_KEY.pem"
   ```

   The sender copies only `contracts`, `message`, `url_explain`, `scanner`,
   `integration`, `pyproject.toml`, the two private models, OCR checkpoints,
   verified Linux scanner inputs, pinned ClamAV and OSV snapshots, the message
   wheelhouse, and one controlled APK fixture. It omits `.git`, DVC caches,
   training datasets, MLflow data, local job data, and local secrets. Rerunning
   the command resumes file transfer through `rsync` without replacing any
   remote secret.

## Configure and build on EC2

SSH to the host and run:

```sh
cd "$HOME/threatlens-runtime"
python3 -m integration.prepare_c8_linux \
  --model-dir "$HOME/threatlens-private/url"
python3 integration/aws/transfer.py prepare-host
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f scanner/docker/compose.yaml config --quiet
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f integration/docker/compose.yaml config --quiet

# Build one image at a time to limit temporary disk and memory use.
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f scanner/docker/compose.yaml build scanner
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f scanner/docker/compose.yaml build mobsf
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f integration/docker/compose.yaml build message
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f integration/docker/compose.yaml build url

sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f scanner/docker/compose.yaml up -d --no-build
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f scanner/docker/compose.yaml ps
free -h
sudo docker stats --no-stream

# Continue only after scanner health and its controlled live test pass.
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f integration/docker/compose.yaml up -d --no-build
sudo docker compose --env-file "$HOME/threatlens-private/runtime.env" \
  -f integration/docker/compose.yaml ps
df -h /
free -h
sudo docker stats --no-stream
```

The host preparation script generates a fresh MobSF API key only on EC2 and
puts it in a mode-0600 environment file. It refuses to overwrite an existing
file. The model and snapshot paths are mounted read-only by Compose. The
private inputs are accessible to the dedicated container UIDs on this
single-user host; do not add untrusted shell accounts.

## Verify before public exposure

On EC2, check all three loopback APIs:

```sh
curl -fsS http://127.0.0.1:8011/healthz
curl -fsS http://127.0.0.1:8012/healthz
curl -fsS http://127.0.0.1:8013/healthz
```

For a laptop-side check without opening the API ports, use an SSH tunnel:

```sh
ssh -i "$HOME/.ssh/YOUR_EC2_KEY.pem" \
  -L 8011:127.0.0.1:8011 \
  -L 8012:127.0.0.1:8012 \
  -L 8013:127.0.0.1:8013 ubuntu@EC2_PUBLIC_IP
```

Repeat the controlled scanner suite on EC2 before starting the classifiers,
then run the real-model message-to-URL-to-scanner chain and a small concurrent
CPU/load check. For the
scanner suite, create a dedicated Python environment with
`scanner/requirements.lock` and run `scanner/docker/verify_runtime.py` with
`--env-file`, the transferred `scanner/apk-fixtures/adbsms.apk`, and a private
output path. Its script invokes Docker, so the invoking user must have Docker
access. Review the known C.8 tokenizer-ID warning before unrestricted
deployment acceptance. The earlier local results are documented in
`integration/verification-2026-11-27.md`.

For the one-week demonstration, the owner requested a publicly reachable page.
Caddy terminates HTTPS on 443 and redirects 80 to HTTPS; the gateway and all
model/scanner APIs remain on loopback. See the [web gateway](../web/README.md)
for the public hostname and bounded demo traffic. The scanner's Compose design
is a prototype; do not treat the public demo as a production file-analysis
service.
When deployment has succeeded and been verified, remove the local containers
on the owner's machine as requested; retain private model files until the
deployment is backed up and reproducible. After the one-week hosting window,
terminate the EC2 instance and verify that its EBS volume and any allocated
public IP are released so billing stops.

## Staging verification, 28 November 2026

The Sydney `m7i-flex.large` host has a 96 GiB root filesystem. The direct SSH
transfer, Linux C.8 path preparation, and sequential image builds succeeded.
The controlled live scanner suite passed its APK, repository, benign, isolation,
cleanup, and invalid-input checks. A real-model synthetic message-to-URL chain
returned `ok` from message 0.12.0 and C.8. The combined stack also completed a
small concurrent message, URL, and APK scan check, with scanner checks reporting
`ok`. All six containers were healthy afterward, with no OOM kills or restarts;
roughly 75 GiB disk and 4.9 GiB RAM remained available. All three API ports
were bound to loopback, and laptop-side health checks passed through an SSH
tunnel. The six containers have `unless-stopped` restart policies; reboot
recovery has not been tested. The four local scanner containers were removed
after this private cloud verification. These checks establish a controlled
demonstration, not model-quality acceptance or unrestricted public scanning.

## Web workspace

The lightweight [web gateway](../web/README.md) is installed as the
`threatlens-web.service` host service. It serves the page on
`127.0.0.1:8080`, stages uploads briefly in the private jobs directory, and
calls the three loopback APIs. The SSH tunnel remains available for maintenance.
Public TLS requires inbound security-group rules for 80 and 443 only. On this
host, text and URL
scoring, `.eml` and PNG screenshot uploads, an APK upload, and a public GitHub
repository link were exercised through the gateway. The GitHub fixture returned `partial`
because two checks were skipped; its result includes per-check coverage.
The temporary jobs directory was empty after the upload and repository runs.

## Start/stop and monitoring verification, 29 November 2026

The existing Sydney instance started with its Elastic IP unchanged. The six
classifier/scanner containers recovered through their restart policies, and
the host web and Caddy services were active. All three private service health
checks passed. The public HTTPS page and gateway health endpoint returned 200,
and one controlled message request returned `ok`.

Prometheus 3.16.0 is installed as a seventh, loopback-only container with a
150 MB data cap. Its gateway scrape target was `up`, the controlled request
appeared in its counter, and the three alert rules loaded. After the updated
Caddyfile was installed, public `/internal/metrics` returned 404 while the
loopback metrics endpoint remained available. Drift alerts still need a frozen
aggregate reference; this check did not produce a drift alert or retrain a
model. See [monitoring](../monitoring/README.md). When the instance is stopped,
the public URL remains stable but is unavailable until the next warm-up.
