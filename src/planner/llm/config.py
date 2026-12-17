"""Model and selected-step YAML configuration loaders with validation and fallbacks."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

DEFAULT_STEP_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "analyze": 1000,
    "draft": 4096,
    "verify": 1000,
}


class PricePerMillionTokens(BaseModel):
    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class RateLimits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)
    requests_per_day: int | None = Field(default=None, gt=0)
    tokens_per_day: int | None = Field(default=None, gt=0)


class ModelConfig(BaseModel):
    """Single configured LLM endpoint."""

    id: str
    api: Literal["openai", "anthropic"]
    base_url: str
    api_key_env: str
    model: str
    price_per_million_tokens: PricePerMillionTokens
    limits: RateLimits
    response_format: Literal["json_schema", "json_object", "none"] = "json_object"
    timeout_s: float = Field(default=30.0, gt=0)
    max_output_tokens: dict[str, int] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    token_estimate_margin: float | None = Field(default=None, gt=0)
    exact_token_count: bool = False
    explicit_output_steps: set[str] = Field(default_factory=set, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _capture_explicit_steps(cls, data: Any) -> Any:
        if isinstance(data, dict) and "explicit_output_steps" not in data:
            raw_max = data.get("max_output_tokens") or {}
            if isinstance(raw_max, dict):
                return {**data, "explicit_output_steps": set(raw_max.keys())}
        return data

    @model_validator(mode="after")
    def _fill_defaults(self) -> ModelConfig:
        merged = dict(DEFAULT_STEP_MAX_OUTPUT_TOKENS)
        merged.update(self.max_output_tokens)
        self.max_output_tokens = merged
        if self.token_estimate_margin is None:
            self.token_estimate_margin = 1.30 if self.api == "anthropic" else 1.15
        return self

    def has_explicit_max_tokens(self, step: str) -> bool:
        return step in self.explicit_output_steps

    def max_tokens_for_step(self, step: str) -> int:
        return self.max_output_tokens.get(step, 1000)

    def resolve_api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.price_per_million_tokens.input
            + output_tokens * self.price_per_million_tokens.output
        ) / 1_000_000.0


class PipelineConfig(BaseModel):
    steps: list[str] = Field(default_factory=lambda: ["analyze", "draft", "verify"])


class EvalConfig(BaseModel):
    judge: str | None = None


class ModelsFileConfig(BaseModel):
    """Top-level schema for config/models.yaml (supports minimal brief-only files)."""

    models: list[ModelConfig] = Field(min_length=1)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)


class SelectedStepConfig(BaseModel):
    model: str
    fallbacks: list[str] = Field(default_factory=list)


class SelectedFileConfig(BaseModel):
    """Schema for config/selected.yaml."""

    generated_at: str | None = None
    min_quality: float | None = None
    quality: float | None = None
    cost_per_answer_usd: float | None = None
    meets_bar: bool = True
    steps: dict[str, SelectedStepConfig] = Field(default_factory=dict)


class LoadedModelsRuntime(BaseModel):
    """Validated runtime view with only models whose API keys are present."""

    all_models: dict[str, ModelConfig]
    active_models: dict[str, ModelConfig]
    skipped_models: list[str]
    steps: list[str]
    judge_model_id: str | None


def strongest_model_id(models: dict[str, ModelConfig]) -> str | None:
    """Return id of strongest model (highest output price, tie-break input price)."""
    if not models:
        return None
    return max(
        models.values(),
        key=lambda m: (m.price_per_million_tokens.output, m.price_per_million_tokens.input),
    ).id


def cheapest_sorted_ids(
    models: dict[str, ModelConfig], exclude: set[str] | None = None
) -> list[str]:
    """Return model ids ordered cheapest-first by output+input price."""
    excl = exclude or set()
    ordered = sorted(
        (m for m in models.values() if m.id not in excl),
        key=lambda m: (m.price_per_million_tokens.output + m.price_per_million_tokens.input),
    )
    return [m.id for m in ordered]


def load_models_config(path: Path) -> LoadedModelsRuntime:
    """Load models.yaml, resolve keys from env, and skip models missing keys."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parsed = ModelsFileConfig.model_validate(raw)

    all_models: dict[str, ModelConfig] = {}
    active_models: dict[str, ModelConfig] = {}
    skipped_models: list[str] = []

    for m in parsed.models:
        all_models[m.id] = m
        if m.resolve_api_key():
            active_models[m.id] = m
        else:
            skipped_models.append(m.id)
            logger.warning(
                "Skipping model '%s': environment variable '%s' is unset or empty",
                m.id,
                m.api_key_env,
            )

    judge_id = parsed.eval.judge
    if judge_id not in active_models:
        if judge_id is not None and active_models:
            logger.warning(
                "Configured eval.judge '%s' is unavailable; falling back to strongest active model",
                judge_id,
            )
        judge_id = strongest_model_id(active_models)

    return LoadedModelsRuntime(
        all_models=all_models,
        active_models=active_models,
        skipped_models=skipped_models,
        steps=list(parsed.pipeline.steps),
        judge_model_id=judge_id,
    )


def resolve_selected_steps(
    runtime: LoadedModelsRuntime,
    selected_path: Path | None = None,
) -> dict[str, SelectedStepConfig]:
    """Resolve step->model+fallbacks from selected.yaml, gracefully handling stale/missing files."""
    active = runtime.active_models
    default_primary = strongest_model_id(active)
    resolved: dict[str, SelectedStepConfig] = {}

    raw_steps: dict[str, SelectedStepConfig] = {}
    if selected_path is not None and selected_path.exists():
        raw = yaml.safe_load(selected_path.read_text(encoding="utf-8")) or {}
        sel = SelectedFileConfig.model_validate(raw)
        raw_steps = sel.steps

    for step in runtime.steps:
        entry = raw_steps.get(step)
        chosen: str | None = None
        fallbacks: list[str] = []

        if entry is not None:
            if entry.model in active:
                chosen = entry.model
            else:
                logger.warning(
                    "selected.yaml refers to unknown/inactive model '%s' for step '%s'; "
                    "using default active model. Run optimize to refresh.",
                    entry.model,
                    step,
                )
            for fb in entry.fallbacks:
                if fb in active:
                    if fb != chosen:
                        fallbacks.append(fb)
                else:
                    logger.warning(
                        "selected.yaml refers to unknown/inactive fallback '%s' for step '%s'",
                        fb,
                        step,
                    )

        if chosen is None:
            chosen = fallbacks.pop(0) if fallbacks else default_primary

        if chosen is not None:
            if not fallbacks:
                fallbacks = cheapest_sorted_ids(active, exclude={chosen})
            resolved[step] = SelectedStepConfig(model=chosen, fallbacks=fallbacks)

    return resolved
