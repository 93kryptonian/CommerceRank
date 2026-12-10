"""In-process operational metrics (request count, latency percentiles, error and empty rates). No customer identifiers are stored."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from typing import Any

import numpy as np


class ServiceMetrics:
    def __init__(self, model_version: str, window: int = 5000) -> None:
        self.model_version = model_version
        self._lock = threading.Lock()
        self._latency: deque[float] = deque(maxlen=window)
        self._requests = 0
        self._errors = 0
        self._by_endpoint: Counter[str] = Counter()
        self._by_status: Counter[int] = Counter()
        self._rec_requests = 0
        self._fallbacks = 0
        self._empty = 0
        self._items = 0
        self._started = time.time()

    def record(
        self,
        endpoint: str,
        status: int,
        latency_ms: float,
        personalized: bool | None = None,
        n_items: int | None = None,
    ) -> None:
        with self._lock:
            self._requests += 1
            self._by_endpoint[endpoint] += 1
            self._by_status[status] += 1
            self._latency.append(latency_ms)
            if status >= 500:
                self._errors += 1
            if personalized is not None:  # a recommendation response
                self._rec_requests += 1
                self._fallbacks += int(not personalized)
                self._empty += int(not n_items)
                self._items += int(n_items or 0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = np.asarray(self._latency, dtype=float)
            q = (lambda p: float(np.percentile(lat, p))) if len(lat) else (lambda p: 0.0)  # noqa: E731
            rec = max(self._rec_requests, 1)
            return {
                "model_version": self.model_version,
                "uptime_seconds": round(time.time() - self._started, 1),
                "request_count": self._requests,
                "error_count": self._errors,
                "error_rate": self._errors / self._requests if self._requests else 0.0,
                "latency_ms": {
                    "p50": round(q(50), 3),
                    "p95": round(q(95), 3),
                    "p99": round(q(99), 3),
                    "window": len(lat),
                },
                "recommendation_requests": self._rec_requests,
                "fallback_rate": self._fallbacks / rec if self._rec_requests else 0.0,
                "empty_recommendation_rate": self._empty / rec if self._rec_requests else 0.0,
                "mean_items_per_recommendation": self._items / rec if self._rec_requests else 0.0,
                "requests_by_endpoint": dict(self._by_endpoint),
                "requests_by_status": {str(k): v for k, v in sorted(self._by_status.items())},
            }
