# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Created early so `COPY --chown=appuser` below can use the name.
RUN useradd --create-home --uid 10001 appuser

# Install dependencies first (cached layer), without dev tools.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY app ./app
# The index is built before `docker build` (scripts/ingest.py in the deploy workflow), so no API
# key ever enters the build. The build fails here if it is missing: no index, no deploy.
# Owned by appuser because Chroma's SQLite may write to its files (and create journal files in
# the folder) even when we only search. Each container writes to its own copy-on-write layer,
# so containers never affect each other or the image.
COPY --chown=appuser:appuser chroma_db ./chroma_db
# Fake logs, metrics and deploys for the agent's tools (committed, read-only).
COPY data/fake_telemetry ./data/fake_telemetry

USER appuser

# REQUIRE_INDEX makes startup fail if the index is missing.
ENV ENVIRONMENT=cloud \
    LOG_FORMAT=json \
    PORT=8080 \
    CHROMA_DIR=/app/chroma_db \
    REQUIRE_INDEX=true
EXPOSE 8080

# Cloud Run sets $PORT.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
