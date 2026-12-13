# Compliance Planner

SEBI and NSE algorithmic trading Compliance Planner service built gate-by-gate per [ARCHITECTURE.md](ARCHITECTURE.md).

> **Disclaimer:** The output of this system is an engineering exercise, not legal advice.

## Corpus

The 16 SEBI and NSE regulatory documents (PDF and DOCX) are stored unmodified in `data/raw/`. Note: the two uploaded zip copies provided with the assignment were byte-identical.

## Quick Start

```bash
cp .env.example .env
# Add your GROQ_API_KEY (or configured provider key) to .env
docker compose up
```

Check liveness:

```bash
curl http://localhost:8000/healthz
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
