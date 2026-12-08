"""Build and open the knowledge index: one folder holding everything retrieval needs.

    chroma_db/
      chroma.sqlite3, <uuid>/   Chroma: chunk embeddings + metadata (vector search)
      bm25.json                 the same chunks for keyword search (BM25Index.save)
      manifest.json             how the index was built (IndexManifest)

`build_index` (run by scripts/ingest.py, locally and in CI) is incremental: chunk ids are content
hashes, so only new or changed chunks are embedded and chunks that no longer exist are deleted.
If the embedding model or collection changed, the collection is rebuilt from scratch.

`open_index` (run at app startup) reads the manifest first and refuses an index built with a
different embedding model than the app will use for questions: vectors from two different
models cannot be compared, so search would return nonsense without any error.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from app.retrieval.bm25 import BM25Config, BM25Index
from app.retrieval.chunking import ChunkingConfig, chunk_documents
from app.retrieval.documents import Document
from app.retrieval.embeddings import Embedder
from app.retrieval.store import ChromaStore

MANIFEST_FILE = "manifest.json"
BM25_FILE = "bm25.json"
MANIFEST_VERSION = 1


class KnowledgeIndexError(RuntimeError):
    """The index is missing, incomplete or does not match the app's settings."""


class IndexManifest(BaseModel):
    """Written last by `build_index`, so an index without a manifest is unfinished."""

    model_config = ConfigDict(frozen=True)

    version: int = MANIFEST_VERSION
    embedding_model: str
    embedding_dimensions: int
    collection: str
    chunking: ChunkingConfig
    bm25: BM25Config
    data_hash: str  # hash of all parsed documents: tells whether the data changed since
    documents: int
    chunks: int
    built_at: str  # ISO 8601, UTC


class IngestReport(BaseModel):
    """What `build_index` did."""

    documents: int
    chunks: int
    embedded: int  # chunks sent to the embedding API (new or changed)
    deleted: int  # stale chunks removed
    rebuilt: bool  # the collection was dropped and rebuilt from scratch
    data_hash: str


def data_hash(documents: Sequence[Document]) -> str:
    """A hash of the documents' content and metadata, independent of their order."""
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda d: d.source):
        digest.update(document.model_dump_json().encode())
        digest.update(b"\x1e")
    return digest.hexdigest()[:16]


def read_manifest(index_dir: Path) -> IndexManifest:
    path = index_dir / MANIFEST_FILE
    if not path.is_file():
        raise KnowledgeIndexError(f"no {MANIFEST_FILE} in {index_dir}; run `make ingest` first")
    try:
        manifest = IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise KnowledgeIndexError(f"invalid {path}: {exc}") from exc
    if manifest.version != MANIFEST_VERSION:
        raise KnowledgeIndexError(
            f"{path} has version {manifest.version}, expected {MANIFEST_VERSION}; rebuild the index"
        )
    return manifest


def build_index(
    documents: Sequence[Document],
    embedder: Embedder,
    index_dir: Path,
    collection: str = "knowledge-base",
    chunking: ChunkingConfig | None = None,
    bm25: BM25Config | None = None,
) -> IngestReport:
    """Create or update the index in `index_dir` so it matches `documents` exactly."""
    chunking = chunking or ChunkingConfig()
    bm25 = bm25 or BM25Config()
    chunks = chunk_documents(documents, chunking)
    index_dir.mkdir(parents=True, exist_ok=True)

    # Can the existing vectors be reused? Only if they came from the same model and collection.
    manifest_path = index_dir / MANIFEST_FILE
    try:
        old = read_manifest(index_dir)
        rebuild = (old.embedding_model, old.embedding_dimensions, old.collection) != (
            embedder.model,
            embedder.dimensions,
            collection,
        )
    except KnowledgeIndexError:  # no manifest (first run, or a previous run failed half-way)
        rebuild = True
    # Remove the manifest until the end: if this run fails, the index is clearly unfinished.
    manifest_path.unlink(missing_ok=True)

    store = ChromaStore.persistent(index_dir, collection)
    if rebuild:
        store.reset()

    existing = store.ids()
    wanted = {chunk.chunk_id for chunk in chunks}
    new = [chunk for chunk in chunks if chunk.chunk_id not in existing]
    stale = sorted(existing - wanted)

    if new:
        store.upsert(new, embedder.embed_documents([chunk.text for chunk in new]))
    store.delete(stale)
    if store.count() != len(chunks):
        raise KnowledgeIndexError(f"store has {store.count()} chunks, expected {len(chunks)}")

    BM25Index(chunks, bm25).save(index_dir / BM25_FILE)

    hashed = data_hash(documents)
    manifest = IndexManifest(
        embedding_model=embedder.model,
        embedding_dimensions=embedder.dimensions,
        collection=collection,
        chunking=chunking,
        bm25=bm25,
        data_hash=hashed,
        documents=len(documents),
        chunks=len(chunks),
        built_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return IngestReport(
        documents=len(documents),
        chunks=len(chunks),
        embedded=len(new),
        deleted=len(stale),
        rebuilt=rebuild,
        data_hash=hashed,
    )


@dataclass(frozen=True)
class KnowledgeIndex:
    """An opened index: vector store + BM25 index + how they were built.

    A dataclass, not a Pydantic model: it holds live objects (Chroma client, BM25 model) with
    nothing to validate or serialise. Frozen, because one index is shared by all requests.
    """

    manifest: IndexManifest
    store: ChromaStore
    bm25: BM25Index


def open_index(
    index_dir: Path,
    embedding_model: str,
    embedding_dimensions: int,
    collection: str = "knowledge-base",
) -> KnowledgeIndex:
    """Open the index for searching, after checking it matches the app's embedding settings.

    The folder must be writable: Chroma's SQLite may write to it even when we only search
    (in the Docker image the index folder is owned by the app user for this reason).
    """
    manifest = read_manifest(index_dir)
    if (manifest.embedding_model, manifest.embedding_dimensions) != (
        embedding_model,
        embedding_dimensions,
    ):
        raise KnowledgeIndexError(
            f"index was built with {manifest.embedding_model} ({manifest.embedding_dimensions} "
            f"dims) but the app embeds questions with {embedding_model} ({embedding_dimensions} "
            "dims); rebuild the index or fix EMBEDDING_MODEL / EMBEDDING_DIMENSIONS"
        )
    if manifest.collection != collection:
        raise KnowledgeIndexError(
            f"index has collection {manifest.collection!r}, settings say {collection!r}"
        )

    bm25_path = index_dir / BM25_FILE
    if not bm25_path.is_file():
        raise KnowledgeIndexError(f"no {BM25_FILE} in {index_dir}; rebuild the index")
    bm25 = BM25Index.load(bm25_path)
    store = ChromaStore.persistent(index_dir, collection)

    counts = {"manifest": manifest.chunks, "chroma": store.count(), "bm25": len(bm25)}
    if len(set(counts.values())) != 1:
        raise KnowledgeIndexError(f"index is inconsistent, chunk counts differ: {counts}")
    return KnowledgeIndex(manifest, store, bm25)
