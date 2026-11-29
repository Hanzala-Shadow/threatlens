"""Serve the ThreatLens page and bridge browser inputs to local services.

The gateway binds only to loopback. Uploaded bytes are staged under a random
job/artifact name, read by the existing services, and deleted after each call.
"""

import argparse
import json
import os
import re
import shutil
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .monitoring import Monitor, load_baseline

STATIC = Path(__file__).with_name("static")
API_ROOT = "https://api.github.com"
GITHUB_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "ThreatLens-private-demo",
}
FILE_LIMITS = {
    "image": 10 * 1024**2,
    "eml": 2 * 1024**2,
    "apk": 100 * 1024**2,
    "repo_zip": 50 * 1024**2,
    "file": 25 * 1024**2,
}
SERVICE_PORTS = {"message": 8011, "scanner": 8012, "url": 8013}
OWNER = re.compile(r"[A-Za-z0-9-]{1,39}\Z")
REPO = re.compile(r"[A-Za-z0-9_.-]{1,100}\Z")
SHA = re.compile(r"[0-9a-fA-F]{40}\Z")


class GatewayError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def parse_github_url(value):
    """Accept public GitHub repository roots or immutable commit links only."""
    if not isinstance(value, str) or len(value) > 512:
        raise GatewayError("Enter a GitHub repository link.")
    try:
        url = urlsplit(value.strip())
        if (
            url.scheme != "https"
            or url.hostname != "github.com"
            or url.port is not None
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError
    except ValueError:
        raise GatewayError("Use an HTTPS github.com repository link.") from None
    parts = url.path.strip("/").split("/")
    if len(parts) not in (2, 4):
        raise GatewayError("Use a repository root or a full commit link.")
    owner, repo = parts[:2]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not OWNER.fullmatch(owner) or not REPO.fullmatch(repo) or repo in (".", ".."):
        raise GatewayError("The GitHub owner or repository name is invalid.")
    commit = None
    if len(parts) == 4:
        if parts[2] not in ("commit", "tree") or not SHA.fullmatch(parts[3]):
            raise GatewayError("Commit links must contain a full 40-character SHA.")
        commit = parts[3].lower()
    return owner, repo, commit


class GitHubArchiveRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (
            target.scheme != "https"
            or target.hostname != "codeload.github.com"
            or target.port is not None
            or target.username
            or target.password
        ):
            raise GatewayError(
                "GitHub returned an unexpected archive location.", HTTPStatus.BAD_GATEWAY
            )
        return super().redirect_request(request, fp, code, msg, headers, newurl)


class GitHubApiRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (
            target.scheme != "https"
            or target.hostname != "api.github.com"
            or target.port is not None
            or target.username
            or target.password
        ):
            raise GatewayError("GitHub returned an unexpected API location.", 502)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def github_json(path):
    request = Request(API_ROOT + path, headers=GITHUB_HEADERS)
    try:
        with build_opener(GitHubApiRedirect()).open(request, timeout=20) as response:
            data = response.read(512 * 1024 + 1)
    except HTTPError as exc:
        if exc.code == 404:
            raise GatewayError("Public GitHub repository or commit was not found.", 404) from None
        if exc.code in (403, 429):
            raise GatewayError(
                "GitHub's unauthenticated API limit was reached. Try later.", 503
            ) from None
        raise GatewayError("GitHub could not resolve that repository.", 502) from None
    except (URLError, TimeoutError):
        raise GatewayError("GitHub is currently unreachable.", 502) from None
    if len(data) > 512 * 1024:
        raise GatewayError("GitHub returned an oversized response.", 502)
    try:
        return json.loads(data)
    except (UnicodeError, ValueError):
        raise GatewayError("GitHub returned an invalid response.", 502) from None


def resolve_github_commit(owner, repo, selected):
    base = f"/repos/{quote(owner)}/{quote(repo)}"
    metadata = github_json(base)
    if metadata.get("private") is not False:
        raise GatewayError("Only public GitHub repositories are supported.")
    ref = selected or metadata.get("default_branch")
    if not isinstance(ref, str) or not ref or len(ref) > 255:
        raise GatewayError("GitHub did not provide a usable branch.", 502)
    commit = github_json(base + "/commits/" + quote(ref, safe=""))
    sha = commit.get("sha")
    if not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise GatewayError("GitHub did not provide a full commit SHA.", 502)
    return sha.lower()


def download_github_archive(owner, repo, sha, destination):
    url = f"{API_ROOT}/repos/{quote(owner)}/{quote(repo)}/zipball/{sha}"
    request = Request(url, headers=GITHUB_HEADERS)
    opener = build_opener(GitHubArchiveRedirect())
    try:
        with opener.open(request, timeout=60) as response, destination.open("xb") as output:
            if urlsplit(response.geturl()).hostname != "codeload.github.com":
                raise GatewayError("GitHub did not return a repository archive.", 502)
            total = 0
            while block := response.read(64 * 1024):
                total += len(block)
                if total > FILE_LIMITS["repo_zip"]:
                    raise GatewayError("Repository archive exceeds 50 MiB.", 413)
                output.write(block)
    except HTTPError as exc:
        raise GatewayError(f"GitHub archive request failed ({exc.code}).", 502) from None
    except (URLError, TimeoutError):
        raise GatewayError("GitHub archive download failed.", 502) from None
    with destination.open("rb") as archive:
        signature = archive.read(4)
    if total < 4 or signature != b"PK\x03\x04":
        raise GatewayError("GitHub did not return a valid ZIP archive.", 502)


def envelope(job_id, value):
    return {
        "schema_version": "1.0",
        "job_id": job_id,
        "request_id": str(uuid.uuid4()),
        "input": value,
    }


def service_request(service, path, payload, timeout=30):
    url = f"http://127.0.0.1:{SERVICE_PORTS[service]}{path}"
    request = Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            raw = response.read(4 * 1024**2 + 1)
    except HTTPError as exc:
        raw = exc.read(4 * 1024**2 + 1)
    except (URLError, TimeoutError):
        raise GatewayError(f"The {service} service is unavailable.", 502) from None
    if len(raw) > 4 * 1024**2:
        raise GatewayError(f"The {service} response is too large.", 502)
    try:
        return json.loads(raw)
    except (UnicodeError, ValueError):
        raise GatewayError(f"The {service} returned an invalid response.", 502) from None


def classify_links(message, job_id):
    result = message.get("result") or {}
    links = result.get("links") or []
    outcomes = []
    for link in links[:3]:
        url = link.get("url")
        if not isinstance(url, str):
            continue
        try:
            score = service_request("url", "/v1/url/classify", envelope(job_id, {"url": url}))
        except GatewayError as exc:
            score = {"status": "error", "error": {"message": str(exc)}}
        outcomes.append({"url": url, "origin": link.get("origin"), "analysis": score})
    return outcomes


def response_score(answer):
    """Select one primary classifier score, never a submitted value."""
    if not isinstance(answer, dict):
        return None
    kind = answer.get("kind")
    if kind == "message":
        value = (answer.get("message") or {}).get("result") or {}
        value = (value.get("message_score") or {}).get("score")
    elif kind == "url":
        value = ((answer.get("url") or {}).get("result") or {}).get("score")
    else:
        return None
    return float(value) if type(value) in (float, int) else None


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, jobs_root, monitor=None):
        self.jobs_root = Path(jobs_root).resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.light_slots = threading.BoundedSemaphore(4)
        self.scan_slots = threading.BoundedSemaphore(1)
        self.limit_lock = threading.Lock()
        self.usage = {}
        self.monitor = monitor or Monitor()
        super().__init__(address, GatewayHandler)

    def admit(self, client, scan):
        """Bound public demo work per client and avoid parallel expensive scans."""
        now = time.monotonic()
        with self.limit_lock:
            if len(self.usage) > 4096:
                self.usage = {
                    key: value for key, value in self.usage.items() if now - value[0] < 3600
                }
            key = (client, scan)
            started, count = self.usage.get(key, (now, 0))
            if now - started >= 3600:
                started, count = now, 0
            if count >= (4 if scan else 30):
                raise GatewayError("Demo request limit reached. Try again in an hour.", 429)
            if scan:
                global_started, global_count = self.usage.get(("*", True), (now, 0))
                if now - global_started >= 3600:
                    global_started, global_count = now, 0
                if global_count >= 24:
                    raise GatewayError("Scanner demo capacity reached. Try later.", 429)
            slot = self.scan_slots if scan else self.light_slots
            if not slot.acquire(blocking=False):
                raise GatewayError("All demo workers are busy. Try again shortly.", 503)
            self.usage[key] = (started, count + 1)
            if scan:
                self.usage[("*", True)] = (global_started, global_count + 1)
            return slot


class GatewayHandler(BaseHTTPRequestHandler):
    server: Gateway

    def log_message(self, _format, *_args):
        # Request paths can contain submitted repository names; do not log them.
        return

    def reply(self, status, data, content_type="application/json; charset=utf-8", head_only=False):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        if hasattr(self, "_post_started"):
            self._post_status = status
            if not getattr(self, "_post_observed", False):
                self.server.monitor.observe(
                    self._post_route,
                    status,
                    time.monotonic() - self._post_started,
                    self._post_bytes,
                    self._post_score,
                )
                self._post_observed = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def fail(self, error):
        self.reply(error.status, {"error": str(error)})

    def browser_origin_allowed(self):
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parsed = urlsplit(origin)
        return (
            parsed.scheme in ("http", "https")
            and parsed.netloc == self.headers.get("Host")
            and not parsed.path
            and not parsed.query
            and not parsed.fragment
        )

    def client_ip(self):
        # Only the loopback reverse proxy may supply this header. Caddy overwrites
        # it with the actual remote address before forwarding the request.
        if self.client_address[0] in ("127.0.0.1", "::1"):
            forwarded = self.headers.get("X-Forwarded-For", "")
            if forwarded and len(forwarded) <= 64 and "," not in forwarded:
                return forwarded
        return self.client_address[0]

    def json_input(self, limit=512 * 1024):
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise GatewayError("Use application/json.", 415)
        length = self.content_length(limit)
        try:
            data = json.loads(self.rfile.read(length))
        except (UnicodeError, ValueError):
            raise GatewayError("Request JSON is invalid.") from None
        if not isinstance(data, dict):
            raise GatewayError("Request must be a JSON object.")
        return data

    def content_length(self, limit):
        try:
            value = int(self.headers.get("Content-Length", ""))
        except ValueError:
            value = -1
        if value < 1:
            raise GatewayError("A nonempty request body is required.")
        if value > limit:
            raise GatewayError("Input exceeds the byte limit.", 413)
        if hasattr(self, "_post_started"):
            self._post_bytes = value
        return value

    def stage_upload(self, job_id, length):
        directory = self.server.jobs_root / job_id
        directory.mkdir(mode=0o755)
        artifact_id = uuid.uuid4().hex
        artifact = directory / artifact_id
        try:
            with artifact.open("xb") as output:
                os.chmod(artifact, 0o644)
                remaining = length
                while remaining:
                    block = self.rfile.read(min(64 * 1024, remaining))
                    if not block:
                        raise GatewayError("Upload ended before all bytes arrived.")
                    output.write(block)
                    remaining -= len(block)
            return directory, artifact_id
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def do_GET(self):
        if self.path == "/internal/metrics":
            # Caddy blocks this path publicly; also reject any nonlocal direct client.
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self.fail(GatewayError("Page not found.", 404))
            else:
                self.reply(
                    200,
                    self.server.monitor.prometheus(),
                    "text/plain; version=0.0.4; charset=utf-8",
                )
            return
        if self.path == "/api/health":
            services = {}
            for name, port in SERVICE_PORTS.items():
                try:
                    with build_opener(ProxyHandler({})).open(
                        f"http://127.0.0.1:{port}/healthz", timeout=3
                    ) as response:
                        services[name] = json.load(response).get("status") == "ok"
                except (URLError, TimeoutError, ValueError):
                    services[name] = False
            self.reply(200, {"services": services})
            return
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        if self.path not in files:
            self.fail(GatewayError("Page not found.", 404))
            return
        name, content_type = files[self.path]
        self.reply(200, (STATIC / name).read_bytes(), content_type)

    def do_HEAD(self):
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        if self.path not in files:
            self.reply(404, {"error": "Page not found."}, head_only=True)
            return
        name, content_type = files[self.path]
        self.reply(200, (STATIC / name).read_bytes(), content_type, head_only=True)

    def do_POST(self):
        slot = None
        self._post_started = time.monotonic()
        self._post_status = 500
        self._post_bytes = None
        self._post_score = None
        self._post_observed = False
        route = urlsplit(self.path)
        self._post_route = {
            "/api/message": "message",
            "/api/url": "url",
            "/api/repository": "repository",
            "/api/upload": "upload_message"
            if route.query in ("kind=image", "kind=eml")
            else "upload_scan",
        }.get(route.path, "other")
        try:
            self.connection.settimeout(30)
            if not self.browser_origin_allowed():
                raise GatewayError("Request origin is not allowed.", 403)
            scan = route.path in ("/api/upload", "/api/repository")
            if route.path not in ("/api/message", "/api/url", "/api/upload", "/api/repository"):
                raise GatewayError("API route not found.", 404)
            slot = self.server.admit(self.client_ip(), scan)
            if route.path == "/api/message" and not route.query:
                data = self.json_input()
                text = data.get("text")
                if not isinstance(text, str) or not text.strip() or len(text.encode()) > 256 * 1024:
                    raise GatewayError("Enter message text up to 256 KiB.")
                job_id = str(uuid.uuid4())
                message = service_request(
                    "message",
                    "/v1/message/analyze",
                    envelope(job_id, {"kind": "text", "text": text}),
                    90,
                )
                answer = {
                    "kind": "message",
                    "message": message,
                    "links": classify_links(message, job_id),
                }
                self._post_score = response_score(answer)
                self.reply(200, answer)
            elif route.path == "/api/url" and not route.query:
                data = self.json_input(4096)
                url = data.get("url")
                if not isinstance(url, str) or not url.strip() or len(url) > 2048:
                    raise GatewayError("Enter an HTTP(S) URL up to 2,048 characters.")
                result = service_request(
                    "url", "/v1/url/classify", envelope(str(uuid.uuid4()), {"url": url.strip()})
                )
                answer = {"kind": "url", "url": result}
                self._post_score = response_score(answer)
                self.reply(200, answer)
            elif route.path == "/api/upload":
                if self.headers.get("Content-Type", "").split(";")[0] != "application/octet-stream":
                    raise GatewayError("Upload a raw file.", 415)
                if not route.query.startswith("kind=") or "&" in route.query:
                    raise GatewayError("Choose a supported file type.")
                kind = route.query[5:]
                if kind not in FILE_LIMITS:
                    raise GatewayError("Choose a supported file type.")
                length = self.content_length(FILE_LIMITS[kind])
                job_id = str(uuid.uuid4())
                directory, artifact_id = self.stage_upload(job_id, length)
                try:
                    if kind in ("image", "eml"):
                        result = service_request(
                            "message",
                            "/v1/message/analyze",
                            envelope(job_id, {"kind": kind, "artifact_id": artifact_id}),
                            90,
                        )
                        answer = {
                            "kind": "message",
                            "message": result,
                            "links": classify_links(result, job_id),
                        }
                    else:
                        value = {"kind": kind, "artifact_id": artifact_id}
                        if kind == "repo_zip":
                            value["commit_sha"] = None
                        result = service_request(
                            "scanner", "/v1/scanner/scan", envelope(job_id, value), 320
                        )
                        answer = {"kind": "scan", "scan": result}
                finally:
                    shutil.rmtree(directory, ignore_errors=True)
                self._post_score = response_score(answer)
                self.reply(200, answer)
            elif route.path == "/api/repository" and not route.query:
                data = self.json_input(4096)
                owner, repo, selected = parse_github_url(data.get("url"))
                sha = resolve_github_commit(owner, repo, selected)
                job_id = str(uuid.uuid4())
                directory = self.server.jobs_root / job_id
                directory.mkdir(mode=0o755)
                artifact_id = uuid.uuid4().hex
                try:
                    artifact = directory / artifact_id
                    download_github_archive(owner, repo, sha, artifact)
                    os.chmod(artifact, 0o644)
                    result = service_request(
                        "scanner",
                        "/v1/scanner/scan",
                        envelope(
                            job_id,
                            {"kind": "repo_zip", "artifact_id": artifact_id, "commit_sha": sha},
                        ),
                        320,
                    )
                finally:
                    shutil.rmtree(directory, ignore_errors=True)
                self.reply(
                    200,
                    {
                        "kind": "scan",
                        "scan": result,
                        "repository": {"name": f"{owner}/{repo}", "commit": sha},
                    },
                )
            else:
                raise GatewayError("API route not found.", 404)
        except GatewayError as exc:
            self.fail(exc)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.fail(GatewayError("The request could not be completed.", 500))
        finally:
            if not self._post_observed:
                self.server.monitor.observe(
                    self._post_route,
                    self._post_status,
                    time.monotonic() - self._post_started,
                    self._post_bytes,
                    self._post_score,
                )
            if slot is not None:
                slot.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument(
        "--drift-baseline",
        type=Path,
        help="Frozen aggregate distribution JSON; omit to disable drift alerts",
    )
    args = parser.parse_args()
    with Gateway(
        ("127.0.0.1", args.port), args.jobs, Monitor(load_baseline(args.drift_baseline))
    ) as server:
        print(f"ThreatLens page listening on 127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
