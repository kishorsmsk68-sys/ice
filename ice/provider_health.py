"""Small, thread-safe circuit breakers for remote AI providers.

The breaker is intentionally provider-agnostic. It prevents repeated calls to
an unavailable or rate-limited provider while allowing one health-check probe
after the cooldown expires.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock


class CircuitOpenError(RuntimeError):
    """Raised when a provider is temporarily unavailable by policy."""


@dataclass(frozen=True)
class CircuitSnapshot:
    name: str
    consecutive_failures: int
    open_until: float
    half_open: bool


class ProviderCircuit:
    """Bounded failure counter with cooldown and a single half-open probe."""

    def __init__(self, name: str, failure_threshold: int = 3, cooldown_s: float = 60.0) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._failures = 0
        self._open_until = 0.0
        self._half_open = False
        self._lock = Lock()

    def allow(self) -> bool:
        """Return whether a call may proceed, admitting one cooldown probe."""
        now = time.monotonic()
        with self._lock:
            if self._open_until and now < self._open_until:
                return False
            if self._open_until:
                if self._half_open:
                    return False
                self._half_open = True
            return True

    def require_allowed(self) -> None:
        if not self.allow():
            remaining = max(0.0, self.snapshot().open_until - time.monotonic())
            raise CircuitOpenError(
                f"{self.name} circuit is open; retry in {remaining:.1f}s"
            )

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0
            self._half_open = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            self._half_open = False
            if self._failures >= self.failure_threshold:
                self._open_until = time.monotonic() + self.cooldown_s

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            return CircuitSnapshot(
                name=self.name,
                consecutive_failures=self._failures,
                open_until=self._open_until,
                half_open=self._half_open,
            )
