"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="Compliance Planner", version="0.1.0")


@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    """Liveness probe."""
    return {"ok": True}
