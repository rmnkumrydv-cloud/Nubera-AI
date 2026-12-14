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
) -> None:
    """Run evaluation suite against scenarios."""
    typer.echo(f"eval ({combo}, concurrency={concurrency}, label={label}): Gate G8")
    raise typer.Exit(code=1)


@app.command()
def optimize(
    eval_path: str = typer.Option("eval/scenarios.jsonl", "--eval", help="Path to eval JSONL"),
    min_quality: float = typer.Option(0.8, "--min-quality", help="Minimum quality bar"),
    budget_usd: float = typer.Option(5.0, "--budget-usd", help="Max search budget in USD"),
) -> None:
    """Search model combinations across pipeline steps and select the cheapest passing config."""
    typer.echo(
        f"optimize (eval={eval_path}, min_quality={min_quality}, budget_usd={budget_usd}): Gate G9"
    )
    raise typer.Exit(code=1)


@app.command()
def loadtest(
    n: int = typer.Option(25, "--n", help="Concurrent requests"),
    target: str = typer.Option("http://localhost:8000", help="Target service URL"),
    scenarios: str = typer.Option("eval/scenarios.jsonl", help="Scenarios JSONL path"),
) -> None:
    """Run parallel load test against the running service."""
    typer.echo(f"loadtest (n={n}, target={target}, scenarios={scenarios}): Gate G10")
    raise typer.Exit(code=1)


def optimize_main() -> None:
    """Standalone console script entrypoint for `optimize`."""
    typer.run(optimize)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "optimize":
        app()
    else:
        app()
