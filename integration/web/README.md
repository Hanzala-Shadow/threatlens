# ThreatLens web demo

The page at port 8080 presents the running message, URL, and scanner services
through one local-only gateway. It has no JavaScript package or external asset
dependency. The browser never calls the model ports directly. The gateway and
all three APIs bind to `127.0.0.1`; Caddy publishes only the HTTPS page.
Every result includes a plain-language description grounded in the recorded
evidence. The optional on-instance [local explanation model](../llm/README.md)
writes a short overview from checked finding categories and guidance;
individual finding descriptions remain deterministic. Explanations never
change scores, thresholds, scanner checks, or findings.

| Input | Route | Service behavior |
| --- | --- | --- |
| Message text | `/api/message` | Message 0.12.0; up to three extracted links are also checked by C.8. |
| HTTP(S) URL | `/api/url` | C.8 URL pattern classification; the site is not visited. |
| PNG/JPEG screenshot or `.eml` | `/api/upload?kind=image` or `eml` | Staged briefly for OCR, QR extraction, and message scoring. |
| APK, repository ZIP, other file | `/api/upload?kind=apk`, `repo_zip`, or `file` | Staged briefly for the matching scanner checks. |
| Public GitHub repository root or full commit link | `/api/repository` | Resolve a full commit SHA, download GitHub's ZIP archive within 50 MiB, then scan it. |

Uploads use generated job and artifact IDs. The gateway deletes the staged
copy before returning the response. GitHub input accepts only `https://github.com`
repository roots or commit links; it cannot fetch private repositories or
arbitrary remote addresses. Scanner archives remain subject to the existing
entry-count, path, extraction-size, and request-time limits. There is no
hourly request quota. The small demo instance accepts one concurrent scan and
four concurrent message or URL analyses; an additional simultaneous request
receives a temporary busy response.

On the EC2 host, place this directory under
`/home/ubuntu/threatlens-runtime/integration/web`, then run:

```sh
sudo install -m 0644 integration/web/threatlens-web.service /etc/systemd/system/threatlens-web.service
sudo systemctl daemon-reload
sudo systemctl enable --now threatlens-web.service
curl -fsS http://127.0.0.1:8080/api/health
```

Install Caddy from its official package repository, then install the included
`Caddyfile` at `/etc/caddy/Caddyfile` and reload the `caddy` service. The AWS
security group must allow inbound TCP 80 and 443 from `0.0.0.0/0` so Caddy can
obtain and renew a public TLS certificate. Keep 8080, 8011, 8012, 8013, and 8014
closed. The public URL is `https://13-211-83-120.sslip.io/`, backed by the
Elastic IP address `13.211.83.120` allocated to `threatlens-staging` in
`ap-southeast-2`. Plain HTTP requests to that IP redirect to the HTTPS name.
The Elastic IP remains associated across EC2 stop/start cycles. Releasing or
disassociating it would require updating this Caddyfile and the shared URL.

An SSH tunnel remains available for private maintenance:

```sh
ssh -i /home/hanzala/Downloads/threatlens_keypair.pem \
  -L 8080:127.0.0.1:8080 ubuntu@13.211.83.120
```

The EC2 security group should keep 8080 and model/scanner ports closed. If the
the Elastic IP is changed, use its new address in the tunnel command.
The host service is intentionally separate from the six model/scanner
containers to keep the lightweight page independent of their image builds.

Local gateway checks use only Python's standard library:

```sh
python3 -m unittest discover -s integration/web/tests -v
node --check integration/web/static/app.js
```
