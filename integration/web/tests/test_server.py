"""Exercise the browser gateway without loading private models."""

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from integration.web.server import Gateway, GatewayError, parse_github_url


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.temp.name) / "jobs"
        self.server = Gateway(("127.0.0.1", 0), self.jobs)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def post(self, path, data, content_type):
        request = Request(
            self.root + path, data=data, method="POST", headers={"Content-Type": content_type}
        )
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def test_page_and_message_link_flow(self):
        with urlopen(self.root + "/", timeout=5) as response:
            page = response.read().decode()
            self.assertIn("GitHub repo", page)
            self.assertIn("default-src 'self'", response.headers["Content-Security-Policy"])
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=5
        )
        connection.request("HEAD", "/")
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertGreater(int(response.headers["Content-Length"]), 0)
        self.assertEqual(response.read(), b"")
        connection.close()

        def score(service, _path, payload, _timeout=30):
            self.assertEqual(payload["schema_version"], "1.0")
            if service == "message":
                return {
                    "status": "ok",
                    "result": {
                        "message_score": {"score": 0.2},
                        "links": [{"url": "https://example.org", "origin": "text"}],
                    },
                }
            return {"status": "ok", "result": {"score": 0.3, "label": "low_risk"}}

        with patch("integration.web.server.service_request", side_effect=score):
            result = self.post(
                "/api/message",
                json.dumps({"text": "See https://example.org"}).encode(),
                "application/json",
            )
        self.assertEqual(result["kind"], "message")
        self.assertEqual(result["links"][0]["analysis"]["result"]["label"], "low_risk")
        with urlopen(self.root + "/internal/metrics", timeout=5) as response:
            metrics = response.read().decode()
        self.assertIn('threatlens_requests_total{route="message",status="2xx"} 1', metrics)
        self.assertNotIn("https://example.org", metrics)

    def test_upload_is_staged_for_scan_and_removed(self):
        observed = []

        def score(service, _path, payload, _timeout=30):
            self.assertEqual(service, "scanner")
            artifact = self.jobs / payload["job_id"] / payload["input"]["artifact_id"]
            observed.append(artifact.read_bytes())
            return {"status": "ok", "result": {"kind": "file", "checks": [], "findings": []}}

        with patch("integration.web.server.service_request", side_effect=score):
            result = self.post(
                "/api/upload?kind=file", b"controlled fixture", "application/octet-stream"
            )
        self.assertEqual(result["scan"]["status"], "ok")
        self.assertEqual(observed, [b"controlled fixture"])
        self.assertEqual(list(self.jobs.iterdir()), [])

    def test_oversized_upload_is_rejected_without_staging(self):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=5
        )
        connection.putrequest("POST", "/api/upload?kind=eml")
        connection.putheader("Content-Type", "application/octet-stream")
        connection.putheader("Content-Length", str(2 * 1024 * 1024 + 1))
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual(response.status, 413)
        connection.close()
        self.assertEqual(list(self.jobs.iterdir()), [])

    def test_public_https_origin_and_cross_site_rejection(self):
        host = "13-211-83-120.sslip.io"
        body = json.dumps({"url": "https://example.org"}).encode()
        headers = {"Content-Type": "application/json", "Host": host, "Origin": f"https://{host}"}
        with patch("integration.web.server.service_request", return_value={"status": "ok"}):
            request = Request(self.root + "/api/url", body, headers, method="POST")
            with urlopen(request, timeout=5) as response:
                self.assertEqual(json.load(response)["kind"], "url")
            headers["Origin"] = "https://other.example"
            request = Request(self.root + "/api/url", body, headers, method="POST")
            with self.assertRaises(HTTPError) as rejected:
                urlopen(request, timeout=5)
            self.assertEqual(rejected.exception.code, 403)

    def test_public_scan_quota_and_concurrency(self):
        slots = [self.server.admit("192.0.2.4", True)]
        with self.assertRaises(GatewayError) as busy:
            self.server.admit("192.0.2.5", True)
        self.assertEqual(busy.exception.status, 503)
        slots.pop().release()
        for _ in range(3):
            slot = self.server.admit("192.0.2.4", True)
            slot.release()
        with self.assertRaises(GatewayError) as limited:
            self.server.admit("192.0.2.4", True)
        self.assertEqual(limited.exception.status, 429)


class GitHubLinkTests(unittest.TestCase):
    def test_public_repository_and_commit_links(self):
        self.assertEqual(
            parse_github_url("https://github.com/octocat/Hello-World"),
            ("octocat", "Hello-World", None),
        )
        sha = "a" * 40
        self.assertEqual(
            parse_github_url(f"https://github.com/octocat/Hello-World/commit/{sha}"),
            ("octocat", "Hello-World", sha),
        )

    def test_non_github_and_mutable_paths_are_rejected(self):
        for link in (
            "http://github.com/a/b",
            "https://github.com.evil.test/a/b",
            "https://github.com/a/b/tree/main",
            "https://github.com/a/b?ref=main",
        ):
            with self.subTest(link=link), self.assertRaises(GatewayError):
                parse_github_url(link)


if __name__ == "__main__":
    unittest.main()
