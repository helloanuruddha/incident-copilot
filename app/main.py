"""FastAPI application entrypoint."""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.agent import build_agent
from app.api.ask import router as ask_router
from app.config import Settings, get_settings
from app.copilot import Assistant, build_copilot
from app.llm import LLMError
from app.observability import configure_langsmith, configure_logging, trace, trace_id_from_headers
from app.retrieval.embeddings import EmbeddingError, embedding_dimensions
from app.retrieval.index import MANIFEST_FILE, KnowledgeIndex, KnowledgeIndexError, open_index

logger = logging.getLogger(__name__)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
    version: str
    index: Literal["ready", "missing"]


def load_index(settings: Settings) -> KnowledgeIndex | None:
    """Open the index at startup. A missing index is allowed locally, unless REQUIRE_INDEX.

    An index that exists but does not match the settings always fails startup: better a
    failed deploy than an app that silently searches with the wrong embedding model.
    """
    if not (settings.chroma_dir / MANIFEST_FILE).is_file():
        if settings.require_index:
            raise KnowledgeIndexError(f"no index in {settings.chroma_dir}; run `make ingest`")
        logger.warning("no index in %s; run `make ingest` to build it", settings.chroma_dir)
        return None
    index = open_index(
        settings.chroma_dir,
        embedding_model=settings.embedding_model,
        embedding_dimensions=embedding_dimensions(settings),
        collection=settings.chroma_collection,
    )
    logger.info(
        "index ready: %d chunks, %s, data %s",
        index.manifest.chunks,
        index.manifest.embedding_model,
        index.manifest.data_hash,
    )
    return index


def load_copilot(settings: Settings, index: KnowledgeIndex | None) -> Assistant | None:
    """Build the assistant once at startup (clients, router, pipeline are shared by requests):
    the agent, or the Phase 2 copilot when AGENT_ENABLED=false.

    Without an index or an OpenAI key, `/ask` answers 503 locally; where the index is
    required (cloud), a missing key fails startup instead.
    """
    if index is None:
        return None
    try:
        return (
            build_agent(settings, index)
            if settings.agent_enabled
            else build_copilot(settings, index)
        )
    except (LLMError, EmbeddingError) as exc:
        if settings.require_index:
            raise
        logger.warning("/ask is disabled: %s", exc)
        return None


def create_app(settings: Settings | None = None, copilot: Assistant | None = None) -> FastAPI:
    """`copilot` lets tests pass one built with fakes; by default it is built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        current = settings or get_settings()
        configure_logging(current.log_level, current.log_format)
        configure_langsmith(current)
        app.state.index = load_index(current)
        app.state.copilot = copilot or load_copilot(current, app.state.index)
        yield

    app = FastAPI(title="Incident Copilot", version="0.1.0", lifespan=lifespan)
    app.state.index = None
    app.state.copilot = None
    app.include_router(ask_router)

    @app.middleware("http")
    async def trace_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """One trace id per request (in every log line and the X-Trace-Id header) and one
        summary line with status and latency."""
        started = time.perf_counter()
        with trace(trace_id_from_headers(request.headers)) as trace_id:
            response = await call_next(request)
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            response.headers["X-Trace-Id"] = trace_id
            # Health checks are frequent and boring: debug level.
            level = logging.DEBUG if request.url.path == "/health" else logging.INFO
            logger.log(
                level,
                "request %s %s status=%d latency_ms=%.1f",
                request.method,
                request.url.path,
                response.status_code,
                latency_ms,
                extra={
                    "event": "request",
                    "http": {
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                        "latency_ms": latency_ms,
                    },
                },
            )
            return response

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        """The web page: one static file, it calls `POST /ask` from the browser."""
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/health", response_model=HealthResponse)
    def health(
        request: Request, settings: Annotated[Settings, Depends(get_settings)]
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            environment=settings.environment,
            version=settings.app_version,
            index="ready" if request.app.state.index is not None else "missing",
        )

    return app


app = create_app()
