"""Uniform JSON error handlers and HTTP exception mapping."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from planner.llm.budget import BudgetExceeded
from planner.llm.router import RateLimitedError, UpstreamProviderError, UpstreamTimeoutError

logger = logging.getLogger(__name__)


class OverloadedError(Exception):
    """Raised when server-side concurrency semaphore queue is full."""

    def __init__(self, message: str = "Server is overloaded; please retry shortly.") -> None:
        super().__init__(message)
        self.message = message


class ServiceNotReadyError(Exception):
    """Raised when index or models failed to initialize."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def error_body(error_type: str, message: str) -> dict[str, dict[str, str]]:
    """Build exact error payload mandated by the brief."""
    return {"error": {"type": error_type, "message": message}}


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers so every error matches {error: {type, message}}."""

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "invalid value")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return JSONResponse(
            status_code=422,
            content=error_body("invalid_request", "; ".join(parts) or "Invalid request payload"),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exc_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            etype = "not_found"
        elif exc.status_code == 405:
            etype = "method_not_allowed"
        else:
            etype = "http_error"
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(etype, str(exc.detail)),
        )

    @app.exception_handler(BudgetExceeded)
    async def budget_handler(_: Request, exc: BudgetExceeded) -> JSONResponse:
        etype = "budget_exhausted" if exc.scope == "total" else "budget_exceeded"
        return JSONResponse(status_code=402, content=error_body(etype, str(exc)))

    @app.exception_handler(RateLimitedError)
    async def rate_limit_handler(_: Request, exc: RateLimitedError) -> JSONResponse:
        ra = max(1, int(round(exc.retry_after_s)))
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(ra)},
            content=error_body("rate_limited", str(exc)),
        )

    @app.exception_handler(UpstreamTimeoutError)
    async def upstream_timeout_handler(_: Request, exc: UpstreamTimeoutError) -> JSONResponse:
        return JSONResponse(status_code=504, content=error_body("upstream_timeout", str(exc)))

    @app.exception_handler(UpstreamProviderError)
    async def upstream_error_handler(_: Request, exc: UpstreamProviderError) -> JSONResponse:
        return JSONResponse(status_code=502, content=error_body("upstream_error", str(exc)))

    @app.exception_handler(TimeoutError)
    async def deadline_timeout_handler(_: Request, exc: TimeoutError) -> JSONResponse:
        return JSONResponse(
            status_code=504,
            content=error_body("timeout", str(exc) or "Request deadline exceeded"),
        )

    @app.exception_handler(OverloadedError)
    async def overload_handler(_: Request, exc: OverloadedError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "2"},
            content=error_body("overloaded", exc.message),
        )

    @app.exception_handler(ServiceNotReadyError)
    async def not_ready_handler(_: Request, exc: ServiceNotReadyError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=error_body("service_unavailable", exc.message),
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during request: %s", exc)
        return JSONResponse(
            status_code=500,
            content=error_body("internal_error", "Internal server error"),
        )


def serialize_safe_model(m: Any) -> dict[str, Any]:
    """Return non-secret model metadata for /v1/config."""
    return {
        "id": m.id,
        "api": m.api,
        "base_url": m.base_url,
        "model": m.model,
        "response_format": m.response_format,
        "price_per_million_tokens": m.price_per_million_tokens.model_dump(),
        "limits": m.limits.model_dump(),
    }
