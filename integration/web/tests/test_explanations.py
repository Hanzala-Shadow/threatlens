"""Check the explanation boundary without loading a model or private input."""

import json
import os
import unittest
from unittest.mock import patch

from integration.web.explanations import describe


def scan_answer(findings=None, checks=None):
    return {
        "kind": "scan",
        "scan": {
            "status": "partial",
            "result": {
                "kind": "repo_zip",
                "findings": findings or [],
                "checks": checks or [{"tool": "semgrep", "status": "ok"}],
            },
        },
        "repository": {"name": "private/example", "commit": "a" * 40},
    }


def finding(source="gitleaks", rule="threatlens-generic-api-key"):
    return {
        "id": "scan-1",
        "source": source,
        "rule_id": rule,
        "title": "Potential hardcoded credential",
        "severity": "high",
        "evidence": {"kind": "file", "value": "PRIVATE-SECRET-VALUE", "path": "secret.py"},
    }


class FakeResponse:
    def __init__(self, summary, ids):
        self.body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": summary,
                                    "finding_ids": ids,
                                }
                            )
                        }
                    }
                ]
            }
        ).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        return self.body


class FakeOpener:
    def __init__(self, response, captured):
        self.response = response
        self.captured = captured

    def open(self, request, timeout):
        self.captured.append((json.loads(request.data), timeout))
        return self.response


class ExplanationTests(unittest.TestCase):
    def test_scanner_findings_and_incomplete_checks_are_explained(self):
        answer = scan_answer(
            [finding()],
            [
                {"tool": "gitleaks", "status": "ok"},
                {"tool": "semgrep", "status": "timeout"},
            ],
        )
        with patch.dict(os.environ, {"THREATLENS_LLM_URL": ""}):
            result = describe(answer)
        self.assertEqual(result["mode"], "evidence")
        self.assertIn("1 finding", result["summary"])
        self.assertIn("1 check did not complete", result["summary"])
        self.assertIn("rotate", result["details"][0]["action"])
        self.assertNotIn("PRIVATE-SECRET-VALUE", json.dumps(result))

    def test_no_findings_does_not_claim_clean(self):
        with patch.dict(os.environ, {"THREATLENS_LLM_URL": ""}):
            result = describe(scan_answer())
        self.assertIn("does not establish", result["summary"])

    def test_local_model_receives_only_allowlisted_facts(self):
        captured = []
        response = FakeResponse(
            "A possible credential is present and needs private verification. "
            "Rotate it if the finding is real.",
            ["scan-1"],
        )
        with (
            patch.dict(
                os.environ, {"THREATLENS_LLM_URL": "http://127.0.0.1:8014/v1/chat/completions"}
            ),
            patch(
                "integration.web.explanations.build_opener",
                return_value=FakeOpener(response, captured),
            ),
        ):
            result = describe(scan_answer([finding()]))
        self.assertEqual(result["mode"], "local_llm")
        payload = json.dumps(captured[0][0])
        self.assertNotIn("PRIVATE-SECRET-VALUE", payload)
        self.assertNotIn("private/example", payload)
        self.assertNotIn("secret.py", payload)

    def test_unsupported_model_output_keeps_evidence_summary(self):
        response = FakeResponse("Confirmed malicious behavior and safe to delete.", ["wrong-id"])
        with (
            patch.dict(
                os.environ, {"THREATLENS_LLM_URL": "http://127.0.0.1:8014/v1/chat/completions"}
            ),
            patch(
                "integration.web.explanations.build_opener", return_value=FakeOpener(response, [])
            ),
        ):
            result = describe(scan_answer([finding()]))
        self.assertEqual(result["mode"], "evidence")

    def test_model_cannot_announce_malware_without_evidence(self):
        response = FakeResponse(
            "Malware was found and the repository is compromised. Delete the entire project.",
            ["scan-1"],
        )
        with (
            patch.dict(
                os.environ, {"THREATLENS_LLM_URL": "http://127.0.0.1:8014/v1/chat/completions"}
            ),
            patch(
                "integration.web.explanations.build_opener", return_value=FakeOpener(response, [])
            ),
        ):
            result = describe(scan_answer([finding()]))
        self.assertEqual(result["mode"], "evidence")

    def test_message_and_url_low_risk_limitations(self):
        with patch.dict(os.environ, {"THREATLENS_LLM_URL": ""}):
            message = describe(
                {
                    "kind": "message",
                    "message": {
                        "status": "ok",
                        "result": {"message_score": {"label": "low_risk"}},
                    },
                }
            )
            url = describe(
                {
                    "kind": "url",
                    "url": {
                        "status": "ok",
                        "result": {"label": "low_risk"},
                    },
                }
            )
        self.assertIn("not proof", message["summary"])
        self.assertIn("not visited", url["summary"])

    def test_suspicious_message_and_url_have_specific_actions(self):
        with patch.dict(os.environ, {"THREATLENS_LLM_URL": ""}):
            message = describe(
                {
                    "kind": "message",
                    "message": {
                        "status": "ok",
                        "result": {
                            "message_score": {"label": "suspicious"},
                            "findings": [{"id": "msg-1", "source": "message_classifier"}],
                        },
                    },
                }
            )
            url = describe(
                {
                    "kind": "url",
                    "url": {
                        "status": "ok",
                        "result": {
                            "label": "suspicious",
                            "findings": [{"id": "url-1", "source": "url_classifier"}],
                        },
                    },
                }
            )
        self.assertIn("sender", message["details"][0]["action"])
        self.assertIn("destination", url["details"][0]["action"])


if __name__ == "__main__":
    unittest.main()
