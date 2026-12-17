"""Application runtime container and dependency wiring."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from planner.llm.budget import BudgetLedger, compute_cost_micro
from planner.llm.cache import LLMCache
from planner.llm.config import (
    LoadedModelsRuntime,
    SelectedStepConfig,
    load_models_config,
    resolve_selected_steps,
)
from planner.llm.router import LLMRouter
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.settings import Settings

logger = logging.getLogger(__name__)

# Conservative minimum token floors for up-front cheapest-possible full pipeline cost check
_MIN_STEP_TOKENS: dict[str, tuple[int, int]] = {
    "analyze": (400, 150),
    "draft": (2000, 400),
    "verify": (600, 100),
}


@dataclass
class AppContainer:
    """Holds long-lived runtime components initialized during FastAPI lifespan."""

    settings: Settings
    models_runtime: LoadedModelsRuntime | None
    selected_steps: dict[str, SelectedStepConfig]
    index: RetrievalIndex | None
    ledger: BudgetLedger
    cache: LLMCache | None
    http_client: httpx.AsyncClient
    router: LLMRouter | None
    semaphore: asyncio.Semaphore
    owns_client: bool = True

    def is_ready(self) -> tuple[bool, str]:
        if self.index is None:
            return False, "Retrieval index not loaded (run `planner prep`)."
        if self.models_runtime is None or not self.models_runtime.active_models:
            return False, "No active models with configured API keys."
        if self.router is None:
            return False, "LLM router is not initialized."
        return True, "ready"

    def min_pipeline_cost_micro(self) -> int:
        """Compute minimum possible full-pipeline cost across configured step candidates."""
        if self.models_runtime is None:
            return 0
        total_micro = 0
        for step in self.models_runtime.steps:
            sc = self.selected_steps.get(step)
            cand_ids = (
                [sc.model, *sc.fallbacks]
                if sc is not None
                else list(self.models_runtime.active_models.keys())
            )
            step_costs: list[int] = []
            in_tok, out_tok = _MIN_STEP_TOKENS.get(step, (400, 150))
            for mid in cand_ids:
                mcfg = self.models_runtime.active_models.get(mid)
                if mcfg is not None:
                    step_costs.append(compute_cost_micro(mcfg, in_tok, out_tok))
            if step_costs:
                total_micro += min(step_costs)
        return total_micro

    async def close(self) -> None:
        if self.owns_client:
            await self.http_client.aclose()
        if self.cache is not None:
            self.cache.close()
        self.ledger.close()


def build_container(
    settings: Settings,
    http_client: httpx.AsyncClient | None = None,
    index_override: RetrievalIndex | None = None,
) -> AppContainer:
    """Construct AppContainer synchronously at startup."""
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(
        db_path=settings.state_dir / "ledger.db",
        total_budget_usd=settings.total_budget_usd,
    )
    cache = LLMCache(settings.state_dir / "cache.db") if settings.cache_enabled else None

    index: RetrievalIndex | None = index_override
    if index is None and (settings.index_dir / "chunks.jsonl").exists():
        index = load_retrieval_index(settings.index_dir, settings.status_config)

    models_runtime: LoadedModelsRuntime | None = None
    selected_steps: dict[str, SelectedStepConfig] = {}
    router: LLMRouter | None = None

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=40)
    )

    if settings.models_config.exists():
        models_runtime = load_models_config(settings.models_config)
        if not models_runtime.active_models and http_client is None:
            fake_cfg_path = Path("config/models.fake.yaml")
            if fake_cfg_path.exists():
                try:
                    socket.getaddrinfo("fake-llm", 9000)
                    for _ in range(10):
                        try:
                            resp = httpx.get("http://fake-llm:9000/_fake/stats", timeout=1.0)
                            if resp.status_code == 200:
                                os.environ.setdefault("FAKE_DEMO_KEY", "fake-demo-key")
                                models_runtime = load_models_config(fake_cfg_path)
                                logger.info("Loaded config/models.fake.yaml for test profile")
                                break
                        except httpx.HTTPError:
                            time.sleep(0.5)
                except OSError:
                    pass
        selected_steps = resolve_selected_steps(models_runtime, settings.selected_config)
        router = LLMRouter(
            models=models_runtime.active_models,
            client=client,
            ledger=ledger,
            cache=cache,
            headroom=settings.limit_headroom,
            max_attempts_per_model=settings.llm_max_attempts_per_model,
            cache_enabled=settings.cache_enabled,
        )
    else:
        logger.warning("Models config not found at %s", settings.models_config)

    return AppContainer(
        settings=settings,
        models_runtime=models_runtime,
        selected_steps=selected_steps,
        index=index,
        ledger=ledger,
        cache=cache,
        http_client=client,
        router=router,
        semaphore=asyncio.Semaphore(settings.max_concurrent_pipelines),
        owns_client=owns_client,
    )
