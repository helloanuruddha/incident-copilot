"""Shared fixtures: the sample knowledge base indexed with the fake embedder (no OpenAI)."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from app.copilot import Copilot
from app.llm import FakeLLM
from app.retrieval.bm25 import BM25Index
from app.retrieval.chunking import Chunk, chunk_documents
from app.retrieval.documents import load_documents
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.rerank import LLMReranker
from app.retrieval.routing import SemanticRouter
from app.retrieval.store import ChromaStore

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class KnowledgeBase:
    chunks: list[Chunk]
    store: ChromaStore
    bm25: BM25Index
    embedder: FakeEmbedder

    def copilot(
        self, replies: Sequence[BaseModel | str | Exception], router: SemanticRouter | None = None
    ) -> tuple[Copilot, FakeLLM]:
        """A copilot whose LLM answers with `replies`, in order (plan, rerank, answer)."""
        llm = FakeLLM(replies)
        pipeline = RetrievalPipeline(self.store, self.bm25, self.embedder, LLMReranker(llm))
        return Copilot(llm, pipeline, self.chunks, router=router), llm


@pytest.fixture(scope="session")
def knowledge_base(tmp_path_factory: pytest.TempPathFactory) -> KnowledgeBase:
    chunks = chunk_documents(load_documents(DATA_DIR))
    embedder = FakeEmbedder(dimensions=256)
    store = ChromaStore.persistent(tmp_path_factory.mktemp("kb") / "chroma")
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    return KnowledgeBase(chunks=chunks, store=store, bm25=BM25Index(chunks), embedder=embedder)
