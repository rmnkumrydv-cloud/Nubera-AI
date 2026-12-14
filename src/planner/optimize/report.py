"""CSV report and config/selected.yaml writers for optimize."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from planner.llm.config import ModelConfig, SelectedFileConfig, SelectedStepConfig

STANDARD_STEPS = ("analyze", "draft", "verify")


@dataclass
class OptimizeComboRecord:
    combo_id: str
    analyze: str
    draft: str
    verify: str
    phase: str  # screen | full
    n_scenarios: int
    quality: float
    accuracy: float
    hallucination_rate: float
    cost_per_answer_usd: float
    p50_ms: float
    p95_ms: float
    search_spend_usd: float
    status: str  # passed | failed | early_stopped | stopped_budget | stopped_quota


def write_optimize_csv(records: list[OptimizeComboRecord], out_path: Path) -> Path:
    """Write reports/optimize.csv with all required columns."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(OptimizeComboRecord.__dataclass_fields__.keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))
    return out_path


def build_fallbacks_for_step(
    chosen_model: str,
    passing_models: list[str],
    all_active: dict[str, ModelConfig],
) -> list[str]:
    """Order fallbacks cheapest-first, preferring different models than chosen_model."""
    pool = [m for m in passing_models if m != chosen_model and m in all_active]
    if not pool:
        pool = [m for m in all_active if m != chosen_model]
    pool.sort(
        key=lambda m: (
            all_active[m].price_per_million_tokens.output
            + all_active[m].price_per_million_tokens.input
        )
    )
    return pool


def write_selected_yaml(
    *,
    out_path: Path,
    combo: dict[str, str],
    surviving_by_step: dict[str, list[str]],
    all_active: dict[str, ModelConfig],
    min_quality: float,
    quality: float,
    cost_per_answer_usd: float,
    meets_bar: bool,
) -> Path:
    """Persist config/selected.yaml."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps_payload: dict[str, SelectedStepConfig] = {}
    for step, mid in combo.items():
        fbs = build_fallbacks_for_step(mid, surviving_by_step.get(step, []), all_active)
        steps_payload[step] = SelectedStepConfig(model=mid, fallbacks=fbs)

    cfg = SelectedFileConfig(
        generated_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        min_quality=round(min_quality, 4),
        quality=round(quality, 4),
        cost_per_answer_usd=round(cost_per_answer_usd, 6),
        meets_bar=meets_bar,
        steps=steps_payload,
    )
    out_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return out_path
