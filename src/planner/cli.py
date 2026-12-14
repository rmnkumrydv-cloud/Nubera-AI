"""Command-line entrypoints for Compliance Planner."""

from __future__ import annotations

import sys

import typer
import uvicorn

app = typer.Typer(name="planner", help="Compliance Planner CLI", no_args_is_help=True)


@app.command()
def prep() -> None:
    """Parse raw regulatory documents and build search indices."""
    from rich.console import Console
    from rich.table import Table

    from planner.prep.build_index import run_prep
    from planner.settings import get_settings

    settings = get_settings()
    result = run_prep(
        raw_dir=settings.raw_dir,
        index_dir=settings.index_dir,
        status_path=settings.status_config,
    )

    console = Console()
    table = Table(title="Document Preparation Summary")
    table.add_column("Doc", style="cyan")
    table.add_column("Filename")
    table.add_column("Pages", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Tables", justify="right")
    table.add_column("Redline Removals", justify="right")

    for st in result.stats:
        table.add_row(
            st.doc_id,
            st.filename,
            str(st.pages),
            str(st.chunks),
            str(st.tables),
            str(st.redline_removals),
        )
    console.print(table)
    console.print(
        f"Total chunks: {result.total_chunks} | Elapsed: {result.elapsed_s:.2f}s | "
        f"DOCX fallback used: {result.docx_fallback_used}"
    )
    if result.skipped_duplicates:
        console.print(f"Skipped duplicates: {result.skipped_duplicates}")


@app.command(name="llm-ping")
def llm_ping() -> None:
    """Call each configured active model once and print latency and tokens."""
    import asyncio

    import httpx
    from rich.console import Console
    from rich.table import Table

    from planner.llm.adapters import AnthropicMessagesAdapter, OpenAIChatAdapter
    from planner.llm.config import load_models_config
    from planner.settings import get_settings

    settings = get_settings()
    runtime = load_models_config(settings.models_config)
    console = Console()

    if not runtime.active_models:
        console.print("[yellow]No active models configured (all API keys missing).[/yellow]")
        raise typer.Exit(code=1)

    async def _ping_all() -> list[tuple[str, str, int, int, int, str]]:
        rows: list[tuple[str, str, int, int, int, str]] = []
        async with httpx.AsyncClient() as client:
            oa = OpenAIChatAdapter(client)
            an = AnthropicMessagesAdapter(client)
            for mid, mcfg in runtime.active_models.items():
                adapter = oa if mcfg.api == "openai" else an
                try:
                    res = await adapter.complete(
                        model=mcfg,
                        messages=[
                            {"role": "system", "content": "Respond in JSON only."},
                            {"role": "user", "content": 'Return {"ok": true}.'},
                        ],
                        max_tokens=64,
                        timeout_s=mcfg.timeout_s,
                    )
                    rows.append(
                        (mid, mcfg.model, res.latency_ms, res.input_tokens, res.output_tokens, "OK")
                    )
                except Exception as exc:
                    rows.append((mid, mcfg.model, 0, 0, 0, f"ERR: {exc}"))
        return rows

    results = asyncio.run(_ping_all())
    table = Table(title="LLM Ping")
    table.add_column("ID")
    table.add_column("Model")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("In Tok", justify="right")
    table.add_column("Out Tok", justify="right")
    table.add_column("Status")
    for row in results:
        table.add_row(row[0], row[1], str(row[2]), str(row[3]), str(row[4]), row[5])
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
) -> None:
    """Start the FastAPI service."""
    uvicorn.run("planner.api.main:app", host=host, port=port, reload=reload)


@app.command(name="eval")
def eval_cmd(
    combo: str = typer.Option("selected", help="Model combo ('selected' or JSON)"),
    concurrency: int = typer.Option(4, help="Max concurrent evaluations"),
    label: str = typer.Option("dev", help="Output report label"),
    scenarios: str = typer.Option("eval/scenarios.jsonl", help="Path to eval JSONL"),
    split: str = typer.Option("all", help="Split filter: all | dev | holdout"),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Bypass LLM cache for wall-clock timing"
    ),
) -> None:
    """Run evaluation suite against scenarios."""
    import asyncio
    import json
    from pathlib import Path

    import httpx
    from rich.console import Console
    from rich.table import Table

    from planner.evals.runner import run_evaluation
    from planner.llm.budget import BudgetLedger
    from planner.llm.cache import LLMCache
    from planner.llm.config import (
        SelectedStepConfig,
        load_models_config,
        resolve_selected_steps,
    )
    from planner.llm.router import LLMRouter
    from planner.retrieve import load_retrieval_index
    from planner.settings import get_settings

    settings = get_settings()
    console = Console()
    runtime = load_models_config(settings.models_config)
    if not runtime.active_models or runtime.judge_model_id is None:
        console.print("[red]No active models configured with API keys.[/red]")
        raise typer.Exit(code=1)

    if combo == "selected":
        steps_cfg = resolve_selected_steps(runtime, settings.selected_config)
    else:
        raw_combo = json.loads(combo)
        steps_cfg = {
            k: SelectedStepConfig(model=str(v))
            for k, v in raw_combo.items()
        }

    index = load_retrieval_index(settings.index_dir, settings.status_config)
    ledger = BudgetLedger(settings.state_dir / "eval_ledger.db", settings.total_budget_usd)
    cache = LLMCache(settings.state_dir / "cache.db") if settings.cache_enabled else None

    async def _run() -> object:
        async with httpx.AsyncClient() as client:
            router = LLMRouter(
                models=runtime.active_models,
                client=client,
                ledger=ledger,
                cache=cache,
                headroom=settings.limit_headroom,
                max_attempts_per_model=settings.llm_max_attempts_per_model,
                cache_enabled=settings.cache_enabled,
            )
            return await run_evaluation(
                scenarios_path=Path(scenarios),
                index=index,
                router=router,
                steps_cfg=steps_cfg,
                judge_model_id=runtime.judge_model_id or "",
                concurrency=concurrency,
                label=label,
                split=split,  # type: ignore[arg-type]
                bypass_cache=no_cache,
            )

    try:
        out = asyncio.run(_run())
    finally:
        if cache is not None:
            cache.close()
        ledger.close()

    from planner.evals.runner import EvalRunOutput

    assert isinstance(out, EvalRunOutput)
    table = Table(title=f"Evaluation Summary ({label})")
    table.add_column("Split")
    table.add_column("N", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Halluc Rate", justify="right")
    table.add_column("Pre-Verify Hal", justify="right")
    table.add_column("Quality", justify="right")
    table.add_column("Cost/Ans ($)", justify="right")
    table.add_column("p50/p95 (ms)", justify="right")

    for name, agg in [("overall", out.overall), ("dev", out.dev), ("holdout", out.holdout)]:
        table.add_row(
            name,
            str(agg.n_scenarios),
            f"{agg.accuracy:.3f}",
            f"{agg.hallucination_rate:.3f}",
            f"{agg.pre_verify_hallucination_rate:.3f}",
            f"{agg.quality:.3f}",
            f"{agg.cost_per_answer_usd:.5f}",
            f"{agg.p50_latency_ms:.0f}/{agg.p95_latency_ms:.0f}",
        )
    console.print(table)
    console.print(f"Wrote {out.csv_path} and {out.json_path}")


@app.command()
def optimize(
    eval_path: str = typer.Option("eval/scenarios.jsonl", "--eval", help="Path to eval JSONL"),
    min_quality: float = typer.Option(0.8, "--min-quality", help="Minimum quality bar"),
    budget_usd: float = typer.Option(5.0, "--budget-usd", help="Max search budget in USD"),
) -> None:
    """Search model combinations across pipeline steps and select the cheapest passing config."""
    import asyncio
    from pathlib import Path

    from rich.console import Console
    from rich.table import Table

    from planner.optimize.search import run_optimize
    from planner.settings import get_settings

    settings = get_settings()
    console = Console()

    res = asyncio.run(
        run_optimize(
            eval_path=Path(eval_path),
            min_quality=min_quality,
            budget_usd=budget_usd,
            settings=settings,
        )
    )

    table = Table(title="Optimize Results")
    table.add_column("ID")
    table.add_column("Phase")
    table.add_column("Analyze")
    table.add_column("Draft")
    table.add_column("Verify")
    table.add_column("Quality", justify="right")
    table.add_column("Cost/Ans", justify="right")
    table.add_column("Status")
    for r in res.records:
        table.add_row(
            r.combo_id,
            r.phase,
            r.analyze,
            r.draft,
            r.verify,
            f"{r.quality:.3f}",
            f"${r.cost_per_answer_usd:.5f}",
            r.status,
        )
    console.print(table)
    console.print(
        f"Selected: {res.selected_combo} | Quality={res.quality:.3f} | "
        f"Cost/Ans=${res.cost_per_answer_usd:.5f} (ref=${res.reference_cost_per_answer_usd:.5f}) | "
        f"Search Spend=${res.search_spend_usd:.5f} | meets_bar={res.meets_bar}"
    )
    if not res.meets_bar:
        console.print(
            f"[red]No combination met min_quality={min_quality}; "
            f"wrote best candidate to {res.selected_path} with meets_bar=false.[/red]"
        )
        raise typer.Exit(code=2)


@app.command()
def loadtest(
    n: int = typer.Option(25, "--n", help="Concurrent requests"),
    target: str = typer.Option("http://localhost:8000", help="Target service URL"),
    scenarios: str = typer.Option("eval/scenarios.jsonl", help="Scenarios JSONL path"),
    max_cost_usd: float = typer.Option(0.05, help="Per-request cost cap in USD"),
) -> None:
    """Run parallel load test against the running service."""
    import asyncio
    from pathlib import Path

    from rich.console import Console
    from rich.table import Table

    from planner.loadtest import run_loadtest

    console = Console()
    summary = asyncio.run(
        run_loadtest(
            n=n,
            target=target,
            scenarios_path=Path(scenarios),
            max_cost_usd=max_cost_usd,
        )
    )
    table = Table(title=f"Load Test Summary (N={n})")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("200 OK", str(summary.ok_200))
    table.add_row("Status counts", str(summary.status_counts))
    table.add_row("Error counts", str(summary.error_counts))
    table.add_row("Reported Cost ($)", f"{summary.total_reported_cost_usd:.6f}")
    table.add_row(
        "Total In/Out Tokens",
        f"{summary.total_input_tokens}/{summary.total_output_tokens}",
    )
    table.add_row("p50 / p95 (ms)", f"{summary.p50_ms:.0f} / {summary.p95_ms:.0f}")
    table.add_row("Wall Time (ms)", str(summary.wall_ms))
    console.print(table)


def optimize_main() -> None:
    """Standalone console script entrypoint for `optimize`."""
    typer.run(optimize)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "optimize":
        app()
    else:
        app()
