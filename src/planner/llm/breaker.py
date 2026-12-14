"""Per-model circuit breaker with half-open probe recovery."""

from __future__ import annotations

import time
from collections.abc import Callable


class CircuitBreaker:
    """Opens after N consecutive failures for recovery_s, then allows 1 half-open probe."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_s: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock or time.monotonic
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    def allow_request(self) -> bool:
        """Return True if a call may proceed (closed or single half-open probe)."""
        if self._opened_at is None:
            return True
        now = self._clock()
        if now - self._opened_at >= self.recovery_s:
            if not self._half_open_probe_in_flight:
                self._half_open_probe_in_flight = True
                return True
            return False
        return False

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        return (self._clock() - self._opened_at) < self.recovery_s

    def success(self) -> None:
        """Reset failure count and close the circuit."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_probe_in_flight = False

    def failure(self) -> None:
        """Record a failure; open the circuit if threshold reached or half-open probe failed."""
        if self._opened_at is not None:
            # Half-open probe failed -> re-open for full recovery window
            self._opened_at = self._clock()
            self._half_open_probe_in_flight = False
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_at = self._clock()
            self._half_open_probe_in_flight = False
