"""Standalone Pydantic request/response schemas mirroring the server API contract."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanItem(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class StepModel(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[StepModel]


class PlanResponse(BaseModel):
    plan: list[PlanItem]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=20, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)
