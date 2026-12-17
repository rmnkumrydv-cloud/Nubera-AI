"""Sliding-window FIFO-fair async rate limiter (RPM, TPM, optional RPD/TPD)."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from planner.llm.config import ModelConfig


class RateLimitWaitExceeded(Exception):
    """Raised when waiting for rate-limit capacity would exceed request deadline."""

    def __init__(self, model_id: str, retry_after: float) -> None:
        super().__init__(
            f"Rate limit wait exceeded for {model_id} (retry_after={retry_after:.2f}s)"
        )
        self.model_id = model_id
        self.retry_after = retry_after


@dataclass
class RateLimitTicket:
    """Handle returned by acquire() so actual token usage can be settled later."""

    timestamp: float
    est_tokens: int
    entry: list[float | int]


class ModelLimiter:
    """Per-model 4-bucket sliding-window limiter with FIFO queueing."""

    def __init__(
        self,
        model_id: str,
        rpm: int,
        tpm: int,
        rpd: int | None = None,
        tpd: int | None = None,
        headroom: float = 0.9,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.rpm_cap = max(1, int(math.floor(rpm * headroom)))
        self.tpm_cap = max(1, int(math.floor(tpm * headroom)))
        self.rpd_cap = max(1, int(math.floor(rpd * headroom))) if rpd is not None else None
        self.tpd_cap = max(1, int(math.floor(tpd * headroom))) if tpd is not None else None
        self.headroom = headroom

        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or asyncio.sleep
        self._lock = asyncio.Lock()
        self._waiters: deque[asyncio.Future[None]] = deque()
        self._min_window: deque[list[float | int]] = deque()  # [ts, tokens]
        self._day_window: deque[list[float | int]] = deque()  # [ts, tokens]
        self._blocked_until: float = 0.0

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        headroom: float = 0.9,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> ModelLimiter:
        return cls(
            model_id=cfg.id,
            rpm=cfg.limits.requests_per_minute,
            tpm=cfg.limits.tokens_per_minute,
            rpd=cfg.limits.requests_per_day,
            tpd=cfg.limits.tokens_per_day,
            headroom=headroom,
            clock=clock,
            sleep_fn=sleep_fn,
        )

    def _prune(self, now: float) -> None:
        min_cutoff = now - 60.0
        while self._min_window and float(self._min_window[0][0]) <= min_cutoff:
            self._min_window.popleft()
        day_cutoff = now - 86400.0
        while self._day_window and float(self._day_window[0][0]) <= day_cutoff:
            self._day_window.popleft()

    @staticmethod
    def _window_wait_for_tokens(
        window: deque[list[float | int]],
        window_seconds: float,
        cap_req: int,
        cap_tok: int,
        needed_tokens: int,
        now: float,
    ) -> float:
        wait = 0.0
        if len(window) + 1 > cap_req and window:
            wait = max(wait, float(window[0][0]) + window_seconds - now)

        used_tok = sum(int(e[1]) for e in window)
        if used_tok + needed_tokens > cap_tok and window:
            freed = 0
            for entry in window:
                freed += int(entry[1])
                if used_tok - freed + needed_tokens <= cap_tok:
                    wait = max(wait, float(entry[0]) + window_seconds - now)
                    break
            else:
                wait = max(wait, float(window[-1][0]) + window_seconds - now)
        return max(0.0, wait)

    def _compute_wait(self, now: float, est_tokens: int) -> float:
        self._prune(now)
        wait = max(0.0, self._blocked_until - now)
        wait = max(
            wait,
            self._window_wait_for_tokens(
                self._min_window, 60.0, self.rpm_cap, self.tpm_cap, est_tokens, now
            ),
        )
        if self.rpd_cap is not None and self.tpd_cap is not None:
            wait = max(
                wait,
                self._window_wait_for_tokens(
                    self._day_window, 86400.0, self.rpd_cap, self.tpd_cap, est_tokens, now
                ),
            )
        return wait

    def _wake_next_waiter(self) -> None:
        while self._waiters:
            fut = self._waiters[0]
            if fut.done():
                self._waiters.popleft()
            else:
                fut.set_result(None)
                break

    async def peek_wait(self, est_tokens: int) -> float:
        """Return estimated wait in seconds without enqueuing."""
        async with self._lock:
            wait = self._compute_wait(self._clock(), est_tokens)
            if self._waiters:
                return max(5.0, wait)
            return wait

    async def acquire(self, est_tokens: int, deadline: float) -> RateLimitTicket:
        """Wait in FIFO order until capacity is available or deadline is exceeded."""
        loop = asyncio.get_running_loop()
        my_turn: asyncio.Future[None] | None = None

        try:
            while True:
                async with self._lock:
                    now = self._clock()
                    # Respect FIFO ordering if others are already waiting ahead of us
                    ahead = (
                        bool(self._waiters)
                        and (my_turn is None or self._waiters[0] is not my_turn)
                    )
                    if not ahead:
                        wait = self._compute_wait(now, est_tokens)
                        if wait <= 0.0:
                            if (
                                my_turn is not None
                                and self._waiters
                                and self._waiters[0] is my_turn
                            ):
                                self._waiters.popleft()
                            entry: list[float | int] = [now, est_tokens]
                            self._min_window.append(entry)
                            if self.rpd_cap is not None:
                                self._day_window.append(entry)
                            self._wake_next_waiter()
                            return RateLimitTicket(
                                timestamp=now, est_tokens=est_tokens, entry=entry
                            )
                    else:
                        wait = 0.05

                    if now + wait > deadline:
                        raise RateLimitWaitExceeded(self.model_id, retry_after=wait)

                    if my_turn is None:
                        my_turn = loop.create_future()
                        self._waiters.append(my_turn)
                        is_head = self._waiters[0] is my_turn
                    else:
                        is_head = self._waiters[0] is my_turn
                        if my_turn.done():
                            my_turn = loop.create_future()
                            self._waiters[0] = my_turn

                if is_head:
                    await self._sleep(max(0.001, wait))
                else:
                    remaining = max(0.001, deadline - self._clock())
                    try:
                        await asyncio.wait_for(asyncio.shield(my_turn), timeout=remaining)
                    except TimeoutError as exc:
                        raise RateLimitWaitExceeded(self.model_id, retry_after=wait) from exc
        except BaseException:
            if my_turn is not None:
                async with self._lock:
                    if my_turn in self._waiters:
                        self._waiters.remove(my_turn)
                    self._wake_next_waiter()
            raise

    async def settle(self, ticket: RateLimitTicket, actual_tokens: int) -> None:
        """Adjust recorded tokens in sliding window to reflect actual usage."""
        async with self._lock:
            ticket.entry[1] = max(1, actual_tokens)

    async def release(self, ticket: RateLimitTicket) -> None:
        """Remove an unexecuted/400-rejected ticket so failed requests do not waste TPM."""
        async with self._lock:
            if ticket.entry in self._min_window:
                self._min_window.remove(ticket.entry)
            if ticket.entry in self._day_window:
                self._day_window.remove(ticket.entry)
            self._wake_next_waiter()

    async def block_until(self, until_ts: float) -> None:
        """Block this model until at least until_ts (e.g. after 429 Retry-After)."""
        async with self._lock:
            self._blocked_until = max(self._blocked_until, until_ts)

    async def sync_from_headers(self, headers: dict[str, str]) -> None:
        """Lower remaining capacity if server reports fewer tokens/requests than local state."""
        rem_tok_raw = headers.get("x-ratelimit-remaining-tokens")
        if rem_tok_raw is not None:
            try:
                server_rem = int(rem_tok_raw)
            except ValueError:
                return
            async with self._lock:
                now = self._clock()
                self._prune(now)
                local_used = sum(int(e[1]) for e in self._min_window)
                local_rem = max(0, self.tpm_cap - local_used)
                if server_rem < local_rem:
                    deficit = local_rem - server_rem
                    self._min_window.append([now, deficit])

    def worst_case_fits(self, worst_case_tokens: int) -> bool:
        """Check whether a single worst-case call can ever fit inside TPM headroom."""
        return worst_case_tokens <= self.tpm_cap
