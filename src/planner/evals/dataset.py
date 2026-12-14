"""Load and validate eval/scenarios.jsonl including required tag & split mix."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ExpectedCitation(BaseModel):
    document: str
    page: int = Field(ge=1)


class KeyPoint(BaseModel):
    id: str
    section: Literal["plan", "not_allowed", "open_questions"]
    text: str
    citations: list[ExpectedCitation] = Field(default_factory=list)


class EvalScenario(BaseModel):
    id: str
    split: Literal["dev", "holdout"] = "dev"
    tags: list[Literal["allowed", "not_allowed", "unsettled", "amended"]] = Field(min_length=1)
    scenario: str = Field(min_length=20)
    key_points: list[KeyPoint] = Field(min_length=1)
    must_not_say: list[str] = Field(default_factory=list)


def load_eval_scenarios(
    path: Path,
    split: Literal["all", "dev", "holdout"] = "all",
    enforce_mix: bool = True,
) -> list[EvalScenario]:
    """Load JSONL evaluation scenarios and enforce Gate G8 diversity constraints."""
    scenarios = [
        EvalScenario.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if enforce_mix:
        validate_dataset_mix(scenarios)
    if split != "all":
        return [s for s in scenarios if s.split == split]
    return scenarios


def validate_dataset_mix(scenarios: list[EvalScenario]) -> None:
    """Ensure >=20 scenarios and required counts of not_allowed, unsettled, and amended cases."""
    if len(scenarios) < 20:
        raise ValueError(f"Need at least 20 scenarios, got {len(scenarios)}")

    not_allowed_cnt = sum(1 for s in scenarios if "not_allowed" in s.tags)
    unsettled_cnt = sum(1 for s in scenarios if "unsettled" in s.tags)
    amended_cnt = sum(1 for s in scenarios if "amended" in s.tags)

    if not_allowed_cnt < 3:
        raise ValueError(f"Need >= 3 'not_allowed' scenarios, got {not_allowed_cnt}")
    if unsettled_cnt < 3:
        raise ValueError(f"Need >= 3 'unsettled' scenarios, got {unsettled_cnt}")
    if amended_cnt < 2:
        raise ValueError(f"Need >= 2 'amended' scenarios, got {amended_cnt}")
