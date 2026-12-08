"""Vector store: keeps chunk embeddings and finds the nearest ones to a query embedding.

`VectorStore` is the interface; `ChromaStore` is the implementation (embedded Chroma, persisted
to a folder). A `PgVectorStore` could implement the same interface later.

The store does not embed anything itself: callers pass embeddings in. That keeps the store
independent of the embedding model and lets ingest batch the embedding calls.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, Self, cast, runtime_checkable

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, ConfigDict

from app.retrieval.chunking import Chunk
from app.retrieval.documents import DocType


class StoreError(RuntimeError):
    """Invalid input to the vector store."""


class MetadataFilter(BaseModel):
    """Which chunks a search may return. Fields are ANDed; values inside a field are ORed.

    Example: services=("payments", "all"), doc_types=("runbook",) means
    "(service is payments OR all) AND type is runbook". `None` means no condition.
    """

    model_config = ConfigDict(frozen=True)

    services: tuple[str, ...] | None = None
    doc_types: tuple[DocType, ...] | None = None

    def is_empty(self) -> bool:
        return self.services is None and self.doc_types is None

    def matches(self, chunk: Chunk) -> bool:
        """Same rule as the Chroma `where` clause, for searches done in Python (BM25)."""
        if self.services is not None and chunk.service not in self.services:
            return False
        return self.doc_types is None or chunk.doc_type in self.doc_types


class Hit(BaseModel):
    """A search result. `score` depends on the search: cosine similarity for vector search
    (higher is more similar, max 1.0), BM25 score for keyword search (higher is better)."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert chunks, or replace those whose `chunk_id` already exists."""
        ...

    def search(
        self, query_embedding: Sequence[float], k: int = 5, filters: MetadataFilter | None = None
    ) -> list[Hit]:
        """The `k` most similar chunks, best first."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Remove chunks by id (unknown ids are ignored)."""
        ...

    def ids(self) -> set[str]:
        """All chunk ids in the store (used by ingest to remove stale chunks)."""
        ...

    def count(self) -> int: ...


def to_chroma_where(filters: MetadataFilter | None) -> dict[str, Any] | None:
    """Translate our filter into a Chroma `where` clause."""
    if filters is None:
        return None
    conditions: list[dict[str, Any]] = []
    if filters.services is not None:
        conditions.append({"service": {"$in": list(filters.services)}})
    if filters.doc_types is not None:
        conditions.append({"doc_type": {"$in": list(filters.doc_types)}})
    if not conditions:
        return None
    if len(conditions) == 1:  # Chroma requires at least two items inside $and
        return conditions[0]
    return {"$and": conditions}


def _metadata(chunk: Chunk) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "doc_id": chunk.doc_id,
        "source": chunk.source,
        "title": chunk.title,
        "section": chunk.section,
        "heading_path": chunk.heading_path,
        "chunk_index": chunk.chunk_index,
        "part": chunk.part,
        "service": chunk.service,
        "doc_type": chunk.doc_type,
        "content": chunk.content,
    }
    if chunk.tags:  # Chroma rejects empty lists
        metadata["tags"] = list(chunk.tags)
    return metadata


def _chunk_from(chunk_id: str, document: str, metadata: Mapping[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=metadata["doc_id"],
        source=metadata["source"],
        title=metadata["title"],
        section=metadata["section"],
        heading_path=metadata["heading_path"],
        chunk_index=metadata["chunk_index"],
        part=metadata["part"],
        service=metadata["service"],
        doc_type=metadata["doc_type"],
        tags=tuple(metadata.get("tags") or ()),
        content=metadata["content"],
        text=document,
    )


class ChromaStore:
    """`VectorStore` backed by an embedded Chroma collection using cosine distance."""

    def __init__(self, client: ClientAPI, collection: str = "knowledge-base") -> None:
        self._client = client
        self._name = collection
        self._collection = self._open_collection()

    def _open_collection(self) -> Collection:
        return self._client.get_or_create_collection(
            self._name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # we always pass our own embeddings
        )

    def reset(self) -> None:
        """Drop the collection and start empty.

        Needed when the embedding model changes: Chroma fixes a collection's vector size at the
        first insert, so deleting every chunk is not enough.
        """
        self._client.delete_collection(self._name)
        self._collection = self._open_collection()

    @classmethod
    def persistent(cls, path: Path, collection: str = "knowledge-base") -> Self:
        """Open (or create) a store saved in the folder `path`."""
        client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        return cls(client, collection)

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise StoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        if len(set(ids)) != len(ids):
            raise StoreError("duplicate chunk ids in one upsert")
        if len({len(vector) for vector in embeddings}) != 1:
            raise StoreError("embeddings have different lengths")

        batch = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            vectors: list[Sequence[float]] = [list(v) for v in embeddings[start : start + batch]]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in part],
                embeddings=vectors,
                documents=[chunk.text for chunk in part],
                metadatas=[_metadata(chunk) for chunk in part],
            )

    def search(
        self, query_embedding: Sequence[float], k: int = 5, filters: MetadataFilter | None = None
    ) -> list[Hit]:
        if k < 1:
            raise StoreError("k must be at least 1")
        total = self._collection.count()
        if total == 0:
            return []
        query: list[Sequence[float]] = [list(query_embedding)]
        result = self._collection.query(
            query_embeddings=query,
            n_results=min(k, total),
            where=cast(Any, to_chroma_where(filters)),
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = (result["documents"] or [[]])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]
        return [
            # Chroma's cosine distance is 1 - cosine similarity.
            Hit(chunk=_chunk_from(chunk_id, document, metadata), score=1.0 - distance)
            for chunk_id, document, metadata, distance in zip(
                ids, documents, metadatas, distances, strict=True
            )
        ]

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self._collection.delete(ids=list(chunk_ids))

    def ids(self) -> set[str]:
        return set(self._collection.get(include=[])["ids"])

    def count(self) -> int:
        return self._collection.count()
