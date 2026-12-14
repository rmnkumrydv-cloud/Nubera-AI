"""Step 3: Draft grounded compliance plan from retrieved chunks."""

from __future__ import annotations

from pathlib import Path

from planner.llm.router import LLMRouter, RoutedCallResult
from planner.pipeline.context import RequestContext
from planner.retrieve.rerank import RetrievalPack
from planner.schemas import Analysis, Chunk, Draft

PROMPT_VERSION = "v1"
_PROMPT_PATH = Path(__file__).parent / "prompts" / "draft.md"


def load_draft_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


def format_numbered_sources(chunks: list[Chunk]) -> str:
    """Format retrieved chunks with explicit chunk_id, filename, status, and authority rank."""
    blocks: list[str] = []
    for ch in chunks:
        sec = ".".join(ch.section_path) if ch.section_path else "root"
        blocks.append(
            f"[{ch.chunk_id}] {ch.filename} · page {ch.page} · status={ch.status} · "
            f"authority_rank={ch.authority_rank} · §{sec}\n{ch.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_draft_messages(
    scenario: str,
    analysis: Analysis,
    pack: RetrievalPack,
) -> list[dict[str, str]]:
    """Construct draft system + user prompt messages."""
    sources_text = format_numbered_sources(pack.chunks)
    missing_block = (
        "\n".join(f"- {note}" for note in pack.missing_notes)
        if pack.missing_notes
        else "None"
    )
    override_block = (
        "\n".join(f"- {note}" for note in pack.override_notes)
        if pack.override_notes
        else "None"
    )
    user_content = (
        f"SCENARIO:\n{scenario}\n\n"
        f"EXTRACTED FACTS MISSING:\n{analysis.facts_missing}\n\n"
        f"ACTIVE AMENDMENTS / OVERRIDES APPLIED:\n{override_block}\n\n"
        f"MISSING EXTERNAL REFERENCES:\n{missing_block}\n\n"
        f"NUMBERED SOURCES:\n{sources_text}"
    )
    return [
        {"role": "system", "content": load_draft_prompt()},
        {"role": "user", "content": user_content},
    ]


async def run_draft(
    scenario: str,
    analysis: Analysis,
    pack: RetrievalPack,
    router: LLMRouter,
    ctx: RequestContext,
    candidates: list[str],
    bypass_cache: bool = False,
) -> tuple[Draft, RoutedCallResult]:
    """Run the draft LLM step and return validated Draft + router result."""
    messages = build_draft_messages(scenario=scenario, analysis=analysis, pack=pack)
    res = await router.call(
        step="draft",
        messages=messages,
        budget_ctx=ctx.budget,
        candidates=candidates,
        deadline=ctx.deadline,
        response_model=Draft,
        json_schema=Draft.model_json_schema(),
        schema_name="draft",
        prompt_version=PROMPT_VERSION,
        bypass_cache=bypass_cache,
    )
    assert isinstance(res.parsed, Draft)
    return res.parsed, res
