.PHONY: install run lint format test check ingest

install:
	uv sync

run:
	uv run uvicorn app.main:app --reload --port 8000

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

check: lint test

# Build/update ./chroma_db from data/ (needs OPENAI_API_KEY in .env).
ingest:
	uv run python -m scripts.ingest
