"""Typed client exceptions mapped from server HTTP status codes and error.type."""

from __future__ import annotations


class PlannerError(Exception):
    """Base exception for all Compliance Planner client errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type


class BudgetExceededError(PlannerError):
    """Raised on HTTP 402 budget_exceeded or budget_exhausted."""


class RateLimitedError(PlannerError):
    """Raised on HTTP 429 rate_limited."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = 429,
        error_type: str | None = "rate_limited",
    ) -> None:
        super().__init__(message, status_code=status_code, error_type=error_type)
        self.retry_after = retry_after


class TimeoutError(PlannerError):  # noqa: A001
    """Raised on HTTP 504 or client-side request timeout."""


class ServerError(PlannerError):
    """Raised on HTTP 5xx server or upstream errors."""


class InvalidRequestError(PlannerError):
    """Raised on HTTP 4xx client validation/not-found errors."""
