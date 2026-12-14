"""Async parallel load test runner for Compliance Planner HTTP API."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np


@dataclass
class LoadTestRequestResult:
    status_code: int
    latency_ms: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    error_type: str | None = None


@dataclass
class LoadTestSummary:
    n_requests: int
    ok_200: int
    error_counts: dict[str, int]
    status_counts: dict[int, int]
    total_reported_cost_usd: float
    total_input_tokens: int
    total_output_tokens: int
    p50_ms: float
    p95_ms: float
    wall_ms: int
    results: list[LoadTestRequestResult]


def load_scenario_prompts(path: Path) -> list[str]:
    """Load scenario strings from eval JSONL."""
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            prompts.append(str(obj["scenario"]))
    return prompts


async def run_loadtest(
    *,
    n: int,
    target: str,
    scenarios_path: Path,
    max_cost_usd: float = 0.05,
    timeout_s: float = 130.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LoadTestSummary:
    """Fire N concurrent POST /v1/plan requests with asyncio.gather and aggregate results."""
    prompts = load_scenario_prompts(scenarios_path)
    if not prompts:
        raise ValueError(f"No scenarios found in {scenarios_path}")

    t_wall = time.perf_counter()
    client_kwargs: dict[str, Any] = {
        "base_url": target.rstrip("/"),
        "timeout": httpx.Timeout(timeout_s, connect=10.0),
        "limits": httpx.Limits(max_connections=max(100, n * 2), max_keepalive_connections=50),
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:

        async def _one(idx: int) -> LoadTestRequestResult:
            scenario = prompts[idx % len(prompts)]
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    "/v1/plan",
                    json={"scenario": scenario, "max_cost_usd": max_cost_usd},
                )
                lat = int((time.perf_counter() - t0) * 1000)
                if resp.status_code == 200:
                    data = resp.json()
                    usage = data["usage"]
                    return LoadTestRequestResult(
                        status_code=200,
                        latency_ms=lat,
                        cost_usd=float(usage["cost_usd"]),
                        input_tokens=int(usage["input_tokens"]),
                        output_tokens=int(usage["output_tokens"]),
                    )
                err = resp.json().get("error", {})
                return LoadTestRequestResult(
                    status_code=resp.status_code,
                    latency_ms=lat,
                    cost_usd=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    error_type=str(err.get("type", f"http_{resp.status_code}")),
                )
            except Exception as exc:
                lat = int((time.perf_counter() - t0) * 1000)
                return LoadTestRequestResult(
                    status_code=599,
                    latency_ms=lat,
                    cost_usd=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    error_type=type(exc).__name__,
                )

        results = list(await asyncio.gather(*(_one(i) for i in range(n))))

    wall_ms = int((time.perf_counter() - t_wall) * 1000)
    status_counts: dict[int, int] = {}
    error_counts: dict[str, int] = {}
    for r in results:
        status_counts[r.status_code] = status_counts.get(r.status_code, 0) + 1
        if r.error_type:
            error_counts[r.error_type] = error_counts.get(r.error_type, 0) + 1

    lats = [r.latency_ms for r in results] or [0]
    return LoadTestSummary(
        n_requests=n,
        ok_200=status_counts.get(200, 0),
        error_counts=error_counts,
        status_counts=status_counts,
        total_reported_cost_usd=round(sum(r.cost_usd for r in results), 6),
        total_input_tokens=sum(r.input_tokens for r in results),
        total_output_tokens=sum(r.output_tokens for r in results),
        p50_ms=round(float(np.percentile(lats, 50)), 1),
        p95_ms=round(float(np.percentile(lats, 95)), 1),
        wall_ms=wall_ms,
        results=results,
    )
