"""Application settings, loaded from environment variables (and `.env` locally)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "incident-copilot"
    environment: Literal["local", "test", "cloud"] = "local"
    log_level: str = "INFO"
    # json on Cloud Run (Cloud Logging parses it; set in the Dockerfile), text locally.
    log_format: Literal["text", "json"] = "text"
    # Optional LangSmith tracing of every model call and agent step (app/observability).
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "incident-copilot"
    # Set at deploy time (e.g. the git SHA) so /health shows what is running.
    app_version: str = "dev"

    # OpenAI. Locally from .env; on Cloud Run from Secret Manager (see deploy.yml).
    openai_api_key: SecretStr | None = None
    openai_timeout_seconds: float = Field(default=30.0, gt=0)
    openai_max_retries: int = Field(default=3, ge=0)

    # Chat model (all pipeline steps). Cost is logged per call; models missing from
    # app/llm/pricing.py are logged with cost "unknown".
    chat_model: str = "gpt-4o-mini"
    # 0 = as repeatable as possible (routing, reranking). None = don't send it (some models,
    # e.g. reasoning models, reject the parameter).
    chat_temperature: float | None = Field(default=0.0, ge=0, le=2)

    # Semantic router (app/retrieval/routing.py). Off = the query plan LLM call decides scope.
    # Threshold/margin are cosine scores for text-embedding-3-small; retune them with the evals
    # if the embedding model changes.
    router_enabled: bool = True
    router_threshold: float = Field(default=0.20, ge=-1, le=1)
    router_margin: float = Field(default=0.10, ge=0, le=2)
    # Search rewrites from the query plan (multi-query). 0 = search with the question only.
    query_rewrites: int = Field(default=3, ge=0, le=5)

    # Retrieval pipeline (app/retrieval/pipeline.py). The *_enabled switches exist so the evals
    # can measure what each step adds.
    retrieval_dense_k: int = Field(default=20, ge=1)
    retrieval_bm25_k: int = Field(default=20, ge=1)
    retrieval_fused_k: int = Field(default=15, ge=1)  # candidates sent to the reranker
    retrieval_top_n: int = Field(default=5, ge=1)
    retrieval_min_filtered_hits: int = Field(default=3, ge=0)
    bm25_enabled: bool = True
    metadata_filter_enabled: bool = True
    # Reranker says "irrelevant" with the plan's filter -> retry once without it (1 more LLM call).
    retrieval_retry_unfiltered: bool = True
    reranker_enabled: bool = True
    rerank_max_words: int = Field(default=120, ge=10)  # words per passage shown to the reranker

    # Answer step (app/answer/). Small-to-big: each hit plus this many neighbouring chunks on
    # each side (0 = hits only), within a word budget for all sources together.
    answer_context_window: int = Field(default=1, ge=0)
    answer_context_max_words: int = Field(default=1200, ge=100)

    # Embeddings. Changing the model or dimensions means rebuilding the index.
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = Field(default=None, gt=0)  # None = model default
    embedding_batch_size: int = Field(default=100, ge=1, le=2048)

    # Knowledge base and its index (Chroma + BM25 + manifest.json, all in one folder).
    data_dir: Path = Path("data")  # runbooks/ and incidents/, read by scripts/ingest.py
    chroma_dir: Path = Path("chroma_db")
    chroma_collection: str = "knowledge-base"
    # If true, startup fails when there is no index (cloud). Locally the app starts without one.
    require_index: bool = False

    # Agent (app/agent/): /ask uses the LangGraph agent with tools; false = the Phase 2 pipeline.
    agent_enabled: bool = True
    agent_max_steps: int = Field(default=6, ge=1, le=20)  # rounds of tool calls
    agent_max_tool_calls_per_step: int = Field(default=4, ge=1, le=10)
    agent_tool_output_chars: int = Field(default=6000, ge=500)  # longer results are cut

    # Optional LLM judges around the agent (app/guardrails/judges.py): one extra LLM call each.
    # The free regex guardrails and secret redaction are always on.
    input_judge_enabled: bool = False
    output_judge_enabled: bool = False
    # The judges use a stronger model than the agent: with gpt-4o-mini the output judge
    # withheld correct answers (it called a rollback "destructive"; see the agent evals).
    guardrail_judge_model: str = "gpt-4.1-mini"

    # Fake telemetry read by the agent's tools (logs, metrics, deploys; see app/tools/).
    telemetry_dir: Path = Path("data/fake_telemetry")


@lru_cache
def get_settings() -> Settings:
    return Settings()
