"""Lightweight bounded in-process operational metrics (zero external dependencies).

Stores only aggregate counters and bounded latency samples — never document contents,
filenames, prompts, user emails, credentials, tokens, or internal URLs.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

_MAX_LATENCY_SAMPLES = 256


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


def _summarize(samples: deque[float]) -> dict[str, float | int]:
    if not samples:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples)
    n = len(ordered)
    mid = n // 2
    p50 = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "count": n,
        "mean_ms": round(sum(ordered) / n, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


class AppMetrics:
    """Thread-safe in-memory counters and bounded latency rings for one process."""

    def __init__(self, *, max_samples: int = _MAX_LATENCY_SAMPLES) -> None:
        self._lock = threading.Lock()
        self._max_samples = max(16, max_samples)
        self._counters: dict[str, int] = {}
        self._latencies: dict[str, deque[float]] = {}

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def observe_ms(self, name: str, duration_ms: float) -> None:
        clamped = max(0.0, float(duration_ms))
        with self._lock:
            ring = self._latencies.get(name)
            if ring is None:
                ring = deque(maxlen=self._max_samples)
                self._latencies[name] = ring
            ring.append(clamped)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(sorted(self._counters.items()))
            latencies = {k: _summarize(v) for k, v in sorted(self._latencies.items())}
        return {
            "counters": counters,
            "latencies_ms": latencies,
        }
