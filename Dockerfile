# Multi-stage Dockerfile for Compliance Planner
# Stage 1: Install Python dependencies with uv
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock* README.md ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src/ src/
RUN uv sync --frozen --no-dev

# Stage 2: Document preparation stage (includes LibreOffice for DOCX -> PDF)
FROM builder AS prep

ENV TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

RUN apt-get update && \
    apt-get install -y --no-install-recommends libreoffice-writer && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /app/.cache/tiktoken /app/.cache/fastembed

COPY data/raw/ data/raw/
COPY data/status.yaml data/status.yaml
RUN /app/.venv/bin/planner prep

# Stage 3: Minimal runtime image (no LibreOffice)
FROM python:3.12-slim AS runtime

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY --from=builder /app/.venv /app/.venv
COPY --from=prep /app/.cache /app/.cache
COPY --from=prep /app/data/index /app/data/index
COPY src/ src/
COPY data/raw/ data/raw/
COPY data/status.yaml data/status.yaml
COPY eval/ eval/
COPY config/ config/
COPY tests/ tests/
COPY README.md pyproject.toml ./

RUN mkdir -p /app/data/state /app/reports

EXPOSE 8000

CMD ["uvicorn", "planner.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
