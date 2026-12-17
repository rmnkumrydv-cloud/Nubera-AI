"""Concurrency-safe micro-USD budget ledger backed by SQLite spend journal."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from planner.llm.config import ModelConfig

MICRO_USD_PER_USD = 1_000_000


def usd_to_micro(usd: float) -> int:
    """Convert USD float to integer micro-USD."""
    return int(round(usd * MICRO_USD_PER_USD))


def micro_to_usd(micro: int) -> float:
    """Convert integer micro-USD to USD float (rounded to 6 decimals)."""
    return round(micro / MICRO_USD_PER_USD, 6)


def compute_cost_micro(model: ModelConfig, input_tokens: int, output_tokens: int) -> int:
    """Exact integer micro-USD cost (price per 1M tokens == micro-USD per 1 token)."""
    raw = (
        input_tokens * model.price_per_million_tokens.input
        + output_tokens * model.price_per_million_tokens.output
    )
    return int(math.ceil(raw))


class BudgetExceeded(Exception):
    """Raised before making an LLM call that would exceed a request or total cap."""

    def __init__(self, scope: str, cap_usd: float, needed_usd: float) -> None:
        self.scope = scope
        self.cap_usd = cap_usd
        self.needed_usd = needed_usd
        super().__init__(
            f"{scope} budget exceeded (cap=${cap_usd:.6f}, needed=${needed_usd:.6f})"
        )


@dataclass
class BudgetReservation:
    """Reservation handle released or committed after an LLM call."""

    amount_micro: int
    settled: bool = False


@dataclass
class RequestBudgetState:
    """Per-request spend, reservation, and token accumulator."""

    request_id: str
    cap_micro: int
    spent_micro: int = 0
    reserved_micro: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    models_used: list[tuple[str, str]] = field(default_factory=list)


class BudgetLedger:
    """Atomic micro-USD ledger with SQLite journal persistence."""

    def __init__(self, db_path: Path, total_budget_usd: float) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_budget_micro = usd_to_micro(total_budget_usd)
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spend_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                request_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                step TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_micro_usd INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_micro_usd), 0) FROM spend_journal"
        ).fetchone()
        self.global_spent_micro: int = int(row[0]) if row else 0
        self.global_reserved_micro: int = 0
        self.overrun_count: int = 0

    def close(self) -> None:
        self._conn.close()

    def per_model_usage(self) -> dict[str, dict[str, float | int]]:
        """Aggregate spend and tokens per model from the SQLite journal."""
        rows = self._conn.execute(
            """
            SELECT model_id, COUNT(*), COALESCE(SUM(input_tokens), 0),
                   COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cost_micro_usd), 0)
            FROM spend_journal
            GROUP BY model_id
            """
        ).fetchall()
        out: dict[str, dict[str, float | int]] = {}
        for mid, calls, in_tok, out_tok, cost_m in rows:
            out[str(mid)] = {
                "calls": int(calls),
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "cost_usd": micro_to_usd(int(cost_m)),
            }
        return out

    async def reserve(self, req: RequestBudgetState, amount_micro: int) -> BudgetReservation:
        """Reserve worst-case micro-USD atomically or raise BudgetExceeded."""
        async with self._lock:
            projected = self.global_spent_micro + self.global_reserved_micro + amount_micro
            if projected > self.total_budget_micro:
                remaining_global = max(
                    0,
                    self.total_budget_micro
                    - self.global_spent_micro
                    - self.global_reserved_micro,
                )
                raise BudgetExceeded(
                    scope="total",
                    cap_usd=micro_to_usd(self.total_budget_micro),
                    needed_usd=micro_to_usd(amount_micro - remaining_global),
                )
            if req.spent_micro + req.reserved_micro + amount_micro > req.cap_micro:
                raise BudgetExceeded(
                    scope="request",
                    cap_usd=micro_to_usd(req.cap_micro),
                    needed_usd=micro_to_usd(req.spent_micro + req.reserved_micro + amount_micro),
                )
            self.global_reserved_micro += amount_micro
            req.reserved_micro += amount_micro
            return BudgetReservation(amount_micro=amount_micro)

    async def commit(
        self,
        req: RequestBudgetState,
        res: BudgetReservation,
        model_id: str,
        step: str,
        input_tokens: int,
        output_tokens: int,
        actual_micro: int,
        record_model_used: bool = True,
    ) -> None:
        """Settle a reservation with actual cost and persist atomically to SQLite."""
        async with self._lock:
            if res.settled:
                return
            res.settled = True
            self.global_reserved_micro = max(0, self.global_reserved_micro - res.amount_micro)
            req.reserved_micro = max(0, req.reserved_micro - res.amount_micro)
            if actual_micro > res.amount_micro:
                self.overrun_count += 1
            self.global_spent_micro += actual_micro
            req.spent_micro += actual_micro
            req.input_tokens += input_tokens
            req.output_tokens += output_tokens
            if record_model_used:
                req.models_used.append((step, model_id))

            self._conn.execute(
                """
                INSERT INTO spend_journal
                (ts, request_id, model_id, step, input_tokens, output_tokens, cost_micro_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    req.request_id,
                    model_id,
                    step,
                    input_tokens,
                    output_tokens,
                    actual_micro,
                ),
            )
            self._conn.commit()

    async def release(self, req: RequestBudgetState, res: BudgetReservation) -> None:
        """Release an unused reservation cleanly (e.g. on provider failure or cancellation)."""
        async with self._lock:
            if res.settled:
                return
            res.settled = True
            self.global_reserved_micro = max(0, self.global_reserved_micro - res.amount_micro)
            req.reserved_micro = max(0, req.reserved_micro - res.amount_micro)

    async def snapshot(self) -> dict[str, float]:
        """Return consistent spend snapshot."""
        async with self._lock:
            remaining = max(
                0,
                self.total_budget_micro - self.global_spent_micro - self.global_reserved_micro,
            )
            return {
                "spent_usd": micro_to_usd(self.global_spent_micro),
                "reserved_usd": micro_to_usd(self.global_reserved_micro),
                "budget_usd": micro_to_usd(self.total_budget_micro),
                "remaining_usd": micro_to_usd(remaining),
            }
