"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.retrieval.embeddings import embedding_dimensions
from app.retrieval.index import MANIFEST_FILE, KnowledgeIndex, KnowledgeIndexError, open_index

logger = logging.getLogger(__name__)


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


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.index = load_index(settings or get_settings())
        yield

    app = FastAPI(title="Incident Copilot", version="0.1.0", lifespan=lifespan)
    app.state.index = None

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
