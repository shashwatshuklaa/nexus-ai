"""Bounded per-process concurrency limiter for blocking local Ollama requests."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class ConcurrencyLimitExceeded(RuntimeError):
    """Raised when a concurrency slot cannot be acquired before timeout."""


class BoundedConcurrencyLimiter:
    """Thread-safe bounded semaphore tracking active and rejected request counts."""

    def __init__(self, *, max_concurrent: int, acquire_timeout_seconds: float) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1.")
        if acquire_timeout_seconds <= 0.0:
            raise ValueError("acquire_timeout_seconds must be positive.")
        self.max_concurrent = max_concurrent
        self.acquire_timeout_seconds = acquire_timeout_seconds
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._in_flight = 0
        self._peak_in_flight = 0
        self._rejected_total = 0

    @contextmanager
    def slot(self, *, timeout_seconds: float | None = None) -> Iterator[None]:
        """Acquire one concurrency slot, always releasing it on return or exception."""
        wait = self.acquire_timeout_seconds if timeout_seconds is None else timeout_seconds
        acquired = self._semaphore.acquire(timeout=max(0.0, wait))
        if not acquired:
            with self._lock:
                self._rejected_total += 1
            raise ConcurrencyLimitExceeded("Concurrency slot could not be acquired before timeout.")

        with self._lock:
            self._in_flight += 1
            if self._in_flight > self._peak_in_flight:
                self._peak_in_flight = self._in_flight
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= 1
            self._semaphore.release()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_concurrent": self.max_concurrent,
                "in_flight": self._in_flight,
                "peak_in_flight": self._peak_in_flight,
                "rejected_total": self._rejected_total,
            }
