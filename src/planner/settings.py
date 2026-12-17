"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Compliance Planner."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str = ""
    anthropic_api_key: str = ""

    models_config: Path = Path("config/models.yaml")
    selected_config: Path = Path("config/selected.yaml")
    status_config: Path = Path("data/status.yaml")
    raw_dir: Path = Path("data/raw")
    index_dir: Path = Path("data/index")
    state_dir: Path = Path("data/state")

    total_budget_usd: float = 10.00
    max_cost_per_request_usd: float = 0.50
    request_timeout_s: float = 120.0
    llm_max_attempts_per_model: int = 2
    max_concurrent_pipelines: int = 50
    limit_headroom: float = 0.9
    cache_enabled: bool = True
    log_level: str = "INFO"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "compliance-planner"
    trace_sample_rate: float = 1.0


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        load_dotenv(override=False)
    return Settings()
