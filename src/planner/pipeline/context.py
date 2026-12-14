"""Per-request execution context shared across pipeline steps."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from planner.llm.budget import RequestBudgetState, micro_to_usd, usd_to_micro


@dataclass
class RequestContext:
    """Tracks request deadline, budget state, step latencies, and trace metadata."""

    request_id: str
    deadline: float
    budget: RequestBudgetState
    started_at: float = field(default_factory=time.perf_counter)
    retrieval_ms: int = 0
    step_latencies_ms: dict[str, int] = field(default_factory=dict)
    drop_logs: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        request_id: str,
        cap_usd: float,
        timeout_s: float,
        clock: float | None = None,
    ) -> RequestContext:
        now_mono = clock if clock is not None else time.monotonic()
        return cls(
            request_id=request_id,
            deadline=now_mono + timeout_s,
            budget=RequestBudgetState(request_id=request_id, cap_micro=usd_to_micro(cap_usd)),
        )

    @property
    def total_cost_usd(self) -> float:
        return micro_to_usd(self.budget.spent_micro)

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self.started_at) * 1000)
