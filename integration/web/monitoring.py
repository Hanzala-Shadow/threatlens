"""Small, bounded, payload-free gateway metrics and drift alerts."""

import json
import math
import threading
from collections import Counter, deque
from pathlib import Path

ROUTES = ("message", "url", "upload_message", "upload_scan", "repository", "other")
BUCKETS = (0.2, 0.4, 0.6, 0.8, 1.0)
SIZE_BUCKETS = (64, 256, 1024, 4096, math.inf)
LATENCY_BUCKETS = (0.1, 0.5, 1, 5, 15, 60, 300)


def bucket(value, limits):
    for index, limit in enumerate(limits):
        if value <= limit:
            return index
    return len(limits)


def population_stability_index(reference, observed):
    """Population drift, with smoothing only to avoid log(0)."""
    if len(reference) != len(observed) or not observed:
        raise ValueError("Reference and observed histograms must have equal bins")
    if any(value < 0 for value in reference + observed):
        raise ValueError("Histogram counts cannot be negative")
    if sum(reference) <= 0 or sum(observed) <= 0:
        raise ValueError("Histograms cannot be empty")
    width = len(reference)
    ref_total = sum(reference) + width * 1e-6
    obs_total = sum(observed) + width * 1e-6
    return sum(
        (q - p) * math.log(q / p)
        for previous, current in zip(reference, observed, strict=True)
        for p, q in [((previous + 1e-6) / ref_total, (current + 1e-6) / obs_total)]
    )


def load_baseline(path):
    if path is None:
        return {}
    data = json.loads(Path(path).read_text())
    if data.get("schema_version") != 1 or not isinstance(data.get("routes"), dict):
        raise ValueError("Invalid drift baseline schema")
    for route, metrics in data["routes"].items():
        if route not in ROUTES or not isinstance(metrics, dict):
            raise ValueError("Unknown drift baseline route")
        for name, values in metrics.items():
            if name not in ("score", "size") or not isinstance(values, list) or len(values) != 5:
                raise ValueError("Invalid drift baseline histogram")
            if any(type(v) is not int or v < 0 for v in values) or sum(values) < 30:
                raise ValueError("Drift baseline needs at least 30 nonnegative samples")
    return data["routes"]


class Monitor:
    def __init__(self, baseline=None, window=50, psi_threshold=0.2):
        if window < 30 or not 0 < psi_threshold < 10:
            raise ValueError("Invalid drift monitor policy")
        self.lock = threading.Lock()
        self.baseline = baseline or {}
        self.window = window
        self.psi_threshold = psi_threshold
        self.requests = Counter()
        self.latencies = Counter()
        self.latency_sum = Counter()
        self.size = Counter()
        self.score = Counter()
        self.history = {
            (route, name): deque(maxlen=window) for route in ROUTES for name in ("score", "size")
        }
        self.drift = {}
        self.alerted = set()

    def observe(self, route, status, elapsed, input_bytes=None, score=None):
        route = route if route in ROUTES else "other"
        status_class = f"{status // 100}xx"
        with self.lock:
            self.requests[route, status_class] += 1
            self.latency_sum[route] += max(0.0, elapsed)
            for limit in LATENCY_BUCKETS:
                if elapsed <= limit:
                    self.latencies[route, limit] += 1
            self.latencies[route, math.inf] += 1
            if input_bytes is not None:
                self._observe_distribution(route, "size", bucket(input_bytes, SIZE_BUCKETS))
            if score is not None and math.isfinite(score) and 0 <= score <= 1:
                self._observe_distribution(route, "score", bucket(score, BUCKETS))

    def _observe_distribution(self, route, name, index):
        counts = self.size if name == "size" else self.score
        counts[route, index] += 1
        recent = self.history[route, name]
        recent.append(index)
        reference = self.baseline.get(route, {}).get(name)
        if reference is None or len(recent) < self.window:
            return
        observed = [recent.count(i) for i in range(5)]
        value = population_stability_index(reference, observed)
        key = (route, name)
        self.drift[key] = value
        if value >= self.psi_threshold and key not in self.alerted:
            self.alerted.add(key)
            print(
                json.dumps(
                    {
                        "event": "drift_alert",
                        "route": route,
                        "feature": name,
                        "psi": round(value, 5),
                        "window": self.window,
                    }
                ),
                flush=True,
            )
        elif value < self.psi_threshold:
            self.alerted.discard(key)

    def prometheus(self):
        with self.lock:
            lines = [
                "# TYPE threatlens_requests_total counter",
                "# TYPE threatlens_request_duration_seconds histogram",
                "# TYPE threatlens_input_bucket_total counter",
                "# TYPE threatlens_prediction_bucket_total counter",
                "# TYPE threatlens_drift_psi gauge",
                "# TYPE threatlens_drift_alert gauge",
            ]
            for (route, status), count in sorted(self.requests.items()):
                lines.append(
                    f'threatlens_requests_total{{route="{route}",status="{status}"}} {count}'
                )
            for route in ROUTES:
                for limit in (*LATENCY_BUCKETS, math.inf):
                    upper = "+Inf" if math.isinf(limit) else str(limit)
                    labels = f'{{route="{route}",le="{upper}"}}'
                    lines.append(
                        f"threatlens_request_duration_seconds_bucket{labels} "
                        f"{self.latencies[route, limit]}"
                    )
                lines.append(
                    f'threatlens_request_duration_seconds_count{{route="{route}"}} '
                    f"{self.latencies[route, math.inf]}"
                )
                lines.append(
                    f'threatlens_request_duration_seconds_sum{{route="{route}"}} '
                    f"{self.latency_sum[route]:.6f}"
                )
                for index in range(5):
                    lines.append(
                        f'threatlens_input_bucket_total{{route="{route}",bucket="{index}"}} '
                        f"{self.size[route, index]}"
                    )
                    lines.append(
                        f'threatlens_prediction_bucket_total{{route="{route}",bucket="{index}"}} '
                        f"{self.score[route, index]}"
                    )
                for name in ("score", "size"):
                    key = (route, name)
                    if key in self.drift:
                        lines.append(
                            f'threatlens_drift_psi{{route="{route}",feature="{name}"}} '
                            f"{self.drift[key]:.6f}"
                        )
                        lines.append(
                            f'threatlens_drift_alert{{route="{route}",feature="{name}"}} '
                            f"{int(key in self.alerted)}"
                        )
            return ("\n".join(lines) + "\n").encode()
