"""Shared Pydantic schemas for chunks, pipeline steps, and API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single indexed passage strictly scoped to one page of one document."""

    chunk_id: str  # e.g. "D05-p07-c02"
    doc_id: str  # e.g. "05"
    filename: str
    page: int  # 1-based page number
    section_path: list[str] = Field(default_factory=list)
    text: str
    indexed_text: str = ""  # header + text used for indexing
    tokens: int
    is_table: bool = False
    status: Literal["in_force", "replaced", "partly_amended", "clarification"] = "in_force"
    authority_rank: int = 3
    replaced_by: list[str] = Field(default_factory=list)
    amended_by: list[str] = Field(default_factory=list)


class Analysis(BaseModel):
    """Structured output from the analyze step."""

    actors: list[str]
    activities: list[str]
    facts_given: list[str]
    facts_missing: list[str]
    queries: list[str] = Field(min_length=2, max_length=8)
    families: list[Literal["algo", "nnf", "ra"]]


class DraftCitation(BaseModel):
    """Citation emitted by the draft LLM referencing a retrieved chunk_id."""

    chunk_id: str
    quote: str = Field(max_length=600)


class DraftPlanItem(BaseModel):
    step: str
    why: str
    citations: list[DraftCitation]


class DraftNotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[DraftCitation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class Draft(BaseModel):
    """Raw structured output from the draft step prior to deterministic/LLM verification."""

    plan: list[DraftPlanItem] = Field(default_factory=list)
    not_allowed: list[DraftNotAllowed] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)


class Citation(BaseModel):
    """Public API citation pointing to an exact document filename, page, and quote."""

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
    """Response body for POST /v1/plan."""

    plan: list[PlanItem]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


class PlanRequest(BaseModel):
    """Request body for POST /v1/plan."""

    scenario: str = Field(min_length=20, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)
