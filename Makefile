.PHONY: install run lint format test check ingest eval eval-agent fake-data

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

# Router, retrieval per config and answers end to end (needs OPENAI_API_KEY and the index; ~$0.05).
eval:
	uv run python -m evals.run_evals

# Agent cases: planted incident, red herring, refusals; LLM judge (~$0.06 per repeat).
eval-agent:
	uv run python -m evals.run_agent_evals --repeats 3

# Regenerate data/fake_telemetry (deterministic; commit the result).
fake-data:
	uv run python -m scripts.generate_fake_data
