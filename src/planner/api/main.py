"""FastAPI application entrypoint, middleware, and endpoints."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from planner.api.deps import AppContainer, build_container
from planner.api.errors import (
    OverloadedError,
    ServiceNotReadyError,
    error_body,
    register_exception_handlers,
    serialize_safe_model,
)
from planner.llm.budget import BudgetExceeded, micro_to_usd, usd_to_micro
from planner.observe import (
    bind_request_id,
    clear_request_context,
    configure_logging,
    is_tracing_enabled,
    request_tracing_context,
)
from planner.observe.tracing import should_sample
from planner.pipeline.context import RequestContext
from planner.pipeline.run import run_plan_pipeline
from planner.retrieve import RetrievalIndex, retrieve_for_queries
from planner.schemas import PlanRequest, PlanResponse
from planner.settings import Settings, get_settings

SEMAPHORE_WAIT_TIMEOUT_S = 5.0
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    index_override: RetrievalIndex | None = None,
) -> FastAPI:
    """Create configured FastAPI app (supports test overrides without global mutation)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        configure_logging(cfg.log_level)
        container = build_container(
            settings=cfg,
            http_client=http_client,
            index_override=index_override,
        )
        application.state.container = container
        try:
            yield
        finally:
            await container.close()

    application = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)
    register_exception_handlers(application)

    @application.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        bind_request_id(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            clear_request_context()

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def ui_home() -> HTMLResponse:
        """Serve the single-page Compliance Planner workbench UI."""
        return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))

    @application.get("/healthz")
    async def healthz() -> dict[str, bool]:
        """Liveness probe."""
        return {"ok": True}

    @application.get("/readyz")
    async def readyz(request: Request) -> Response:
        """Readiness probe verifying index + active model availability."""
        container: AppContainer = request.app.state.container
        ok, reason = container.is_ready()
        if not ok:
            return JSONResponse(
                status_code=503,
                content=error_body("service_unavailable", reason),
            )
        assert container.index is not None
        assert container.models_runtime is not None
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "chunks": len(container.index.chunks),
                "active_models": list(container.models_runtime.active_models.keys()),
                "steps": {
                    step: {"model": sc.model, "fallbacks": sc.fallbacks}
                    for step, sc in container.selected_steps.items()
                },
            },
        )

    @application.get("/v1/usage")
    async def usage(request: Request) -> dict[str, Any]:
        """Return cumulative spend, reserved budget, remaining budget, and per-model breakdown."""
        container: AppContainer = request.app.state.container
        snap = await container.ledger.snapshot()
        return {
            **snap,
            "per_model": container.ledger.per_model_usage(),
        }

    @application.get("/v1/config")
    async def config_info(request: Request) -> dict[str, Any]:
        """Return active models (never secrets) and resolved step assignments."""
        container: AppContainer = request.app.state.container
        if container.models_runtime is None:
            return {"models": [], "steps": {}}
        return {
            "models": [
                serialize_safe_model(m)
                for m in container.models_runtime.active_models.values()
            ],
            "skipped_models": container.models_runtime.skipped_models,
            "steps": {
                step: {"model": sc.model, "fallbacks": sc.fallbacks}
                for step, sc in container.selected_steps.items()
            },
            "judge_model": container.models_runtime.judge_model_id,
        }

    @application.get("/v1/corpus")
    async def corpus_info(request: Request) -> dict[str, Any]:
        """Return indexed document metadata and regulatory currency links."""
        container: AppContainer = request.app.state.container
        if container.index is None:
            raise ServiceNotReadyError("Retrieval index not loaded (run `planner prep`).")
        grouped: dict[str, dict[str, Any]] = {}
        for doc_id, idxs in sorted(container.index.chunks_by_doc.items()):
            doc_chunks = [container.index.chunks[i] for i in idxs]
            first = doc_chunks[0]
            meta = container.index.doc_meta.get(doc_id)
            grouped[doc_id] = {
                "doc_id": doc_id,
                "filename": first.filename,
                "pages": max((c.page for c in doc_chunks), default=0),
                "chunks": len(doc_chunks),
                "tables": sum(1 for c in doc_chunks if c.is_table),
                "status": meta.status if meta else first.status,
                "authority_rank": meta.authority_rank if meta else first.authority_rank,
                "families": list(meta.families) if meta else [],
                "replaced_by": list(meta.replaced_by) if meta else list(first.replaced_by),
                "amended_by": list(meta.amended_by) if meta else list(first.amended_by),
                "clarified_by": list(meta.clarified_by) if meta else [],
            }
        return {
            "documents": list(grouped.values()),
            "missing_references": [
                {"ref": mr.ref, "cited_in": mr.cited_in}
                for mr in container.index.missing_references
            ],
        }

    @application.get("/v1/search")
    async def search_corpus(
        request: Request,
        q: str = Query(min_length=2, max_length=500),
        family: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Run zero-LLM hybrid status-aware retrieval across the indexed corpus."""
        container: AppContainer = request.app.state.container
        if container.index is None:
            raise ServiceNotReadyError("Retrieval index not loaded (run `planner prep`).")
        families: list[str] | None = None
        if family in {"algo", "nnf", "ra"}:
            families = [family]
        pack = await asyncio.to_thread(
            retrieve_for_queries, container.index, [q], families=families
        )
        return {
            "query": q,
            "total_tokens": pack.total_tokens,
            "missing_notes": pack.missing_notes,
            "override_notes": pack.override_notes,
            "chunks": [
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "filename": ch.filename,
                    "page": ch.page,
                    "section_path": ch.section_path,
                    "status": ch.status,
                    "is_table": ch.is_table,
                    "tokens": ch.tokens,
                    "text": ch.text,
                }
                for ch in pack.chunks
            ],
        }

    @application.post("/v1/plan", response_model=PlanResponse)
    async def create_plan(body: PlanRequest, request: Request) -> PlanResponse:
        """Generate a grounded SEBI/NSE compliance plan for a business scenario."""
        container: AppContainer = request.app.state.container
        ok, reason = container.is_ready()
        if not ok:
            raise ServiceNotReadyError(reason)
        assert container.index is not None
        assert container.router is not None

        effective_cap_usd = container.settings.max_cost_per_request_usd
        if body.max_cost_usd is not None:
            effective_cap_usd = min(body.max_cost_usd, effective_cap_usd)

        # Up-front cost and global budget checks before any LLM call
        snap = await container.ledger.snapshot()
        min_needed_micro = container.min_pipeline_cost_micro()
        if container.ledger.global_spent_micro >= container.ledger.total_budget_micro:
            raise BudgetExceeded(
                scope="total",
                cap_usd=snap["budget_usd"],
                needed_usd=micro_to_usd(min_needed_micro),
            )
        if min_needed_micro > usd_to_micro(effective_cap_usd):
            raise BudgetExceeded(
                scope="request",
                cap_usd=effective_cap_usd,
                needed_usd=micro_to_usd(min_needed_micro),
            )

        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        ctx = RequestContext.create(
            request_id=req_id,
            cap_usd=effective_cap_usd,
            timeout_s=container.settings.request_timeout_s,
            clock=time.monotonic(),
        )

        try:
            await asyncio.wait_for(
                container.semaphore.acquire(), timeout=SEMAPHORE_WAIT_TIMEOUT_S
            )
        except TimeoutError as exc:
            raise OverloadedError() from exc

        try:
            tracing_on = is_tracing_enabled(
                container.settings.langsmith_tracing,
                container.settings.langsmith_api_key,
            ) and should_sample(container.settings.trace_sample_rate)
            with request_tracing_context(
                enabled=tracing_on,
                project_name=container.settings.langsmith_project,
                tags=[f"request_id:{req_id}"],
                metadata={"request_id": req_id},
            ):
                result = await run_plan_pipeline(
                    scenario=body.scenario,
                    index=container.index,
                    router=container.router,
                    steps_cfg=container.selected_steps,
                    ctx=ctx,
                )
            return result.response
        finally:
            container.semaphore.release()

    return application


app = create_app()
