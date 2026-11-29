"""Bounded live drill sends only fictional text and a limited request count."""

import unittest
from unittest.mock import patch

from integration.live_drift_drill import drill


class FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return b"{}"


class LiveDriftDrillTests(unittest.TestCase):
    def test_request_is_bounded_and_fictional(self):
        with patch("integration.live_drift_drill.urlopen", return_value=FakeResponse()) as open_url:
            result = drill("http://127.0.0.1:8080/api/message", 2, "SYNTHETIC DRIFT DRILL x")
        self.assertEqual(result["responses"], {200: 2})
        self.assertEqual(open_url.call_count, 2)
        self.assertEqual(open_url.call_args.args[0].data, b'{"text":"SYNTHETIC DRIFT DRILL x"}')

    def test_rejects_excess_requests_and_unmarked_text(self):
        with self.assertRaises(ValueError):
            drill("http://127.0.0.1:8080/api/message", 26, "SYNTHETIC DRIFT DRILL x")
        with self.assertRaises(ValueError):
            drill("http://127.0.0.1:8080/api/message", 1, "ordinary message")


if __name__ == "__main__":
    unittest.main()
