"""Synchronous and asynchronous Compliance Planner clients."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from compliance_planner_client._retry import (
    RETRYABLE_STATUS_CODES,
    backoff_delay,
    map_http_error,
    parse_retry_after,
)
from compliance_planner_client.errors import TimeoutError
from compliance_planner_client.models import PlanRequest, PlanResponse


class PlannerClient:
    """Synchronous HTTP client for Compliance Planner."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 130.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, max_retries)
        kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": httpx.Timeout(timeout, connect=10.0),
        }
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.Client(**kwargs)

    def __enter__(self) -> PlannerClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def healthz(self) -> dict[str, Any]:
        resp = self._client.get("/healthz")
        if resp.status_code >= 400:
            raise map_http_error(resp)
        return dict(resp.json())

    def usage(self) -> dict[str, Any]:
        resp = self._client.get("/v1/usage")
        if resp.status_code >= 400:
            raise map_http_error(resp)
        return dict(resp.json())

    def plan(
        self,
        scenario: str | PlanRequest,
        *,
        max_cost_usd: float | None = None,
    ) -> PlanResponse:
        """Submit a compliance scenario and return a typed PlanResponse."""
        req = (
            scenario
            if isinstance(scenario, PlanRequest)
            else PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd)
        )
        payload = req.model_dump(exclude_none=True)

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post("/v1/plan", json=payload)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    time.sleep(backoff_delay(attempt))
                    continue
                raise TimeoutError(f"Request timed out: {exc}") from exc
            except httpx.TransportError as exc:
                if attempt < self.max_retries:
                    time.sleep(backoff_delay(attempt))
                    continue
                raise map_http_error_from_transport(exc) from exc

            if resp.status_code < 400:
                return PlanResponse.model_validate(resp.json())

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                ra = parse_retry_after(resp.headers) if resp.status_code == 429 else None
                time.sleep(backoff_delay(attempt, retry_after=ra))
                continue

            raise map_http_error(resp)

        raise RuntimeError("Unreachable retry state")


class AsyncPlannerClient:
    """Asynchronous HTTP client for Compliance Planner."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 130.0,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, max_retries)
        kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": httpx.Timeout(timeout, connect=10.0),
        }
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.AsyncClient(**kwargs)

    async def __aenter__(self) -> AsyncPlannerClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def healthz(self) -> dict[str, Any]:
        resp = await self._client.get("/healthz")
        if resp.status_code >= 400:
            raise map_http_error(resp)
        return dict(resp.json())

    async def usage(self) -> dict[str, Any]:
        resp = await self._client.get("/v1/usage")
        if resp.status_code >= 400:
            raise map_http_error(resp)
        return dict(resp.json())

    async def plan(
        self,
        scenario: str | PlanRequest,
        *,
        max_cost_usd: float | None = None,
    ) -> PlanResponse:
        """Asynchronously submit a compliance scenario and return a typed PlanResponse."""
        req = (
            scenario
            if isinstance(scenario, PlanRequest)
            else PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd)
        )
        payload = req.model_dump(exclude_none=True)

        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post("/v1/plan", json=payload)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(backoff_delay(attempt))
                    continue
                raise TimeoutError(f"Request timed out: {exc}") from exc
            except httpx.TransportError as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(backoff_delay(attempt))
                    continue
                raise map_http_error_from_transport(exc) from exc

            if resp.status_code < 400:
                return PlanResponse.model_validate(resp.json())

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                ra = parse_retry_after(resp.headers) if resp.status_code == 429 else None
                await asyncio.sleep(backoff_delay(attempt, retry_after=ra))
                continue

            raise map_http_error(resp)

        raise RuntimeError("Unreachable retry state")


def map_http_error_from_transport(exc: httpx.TransportError) -> Any:
    from compliance_planner_client.errors import ServerError

    return ServerError(f"Transport error: {exc}", status_code=503, error_type="transport_error")
