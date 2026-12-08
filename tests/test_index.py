import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.retrieval.chunking import chunk_documents
from app.retrieval.documents import Document, load_documents
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.index import (
    BM25_FILE,
    MANIFEST_FILE,
    KnowledgeIndex,
    KnowledgeIndexError,
    build_index,
    data_hash,
    open_index,
    read_manifest,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DOCS = load_documents(DATA_DIR)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimensions=64)


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    return tmp_path / "index"


def open_with(
    index_dir: Path,
    embedder: FakeEmbedder,
    collection: str = "knowledge-base",
) -> KnowledgeIndex:
    """Open with the embedder's own model settings (the normal, matching case)."""
    return open_index(index_dir, embedder.model, embedder.dimensions, collection)


def test_build_then_open(index_dir: Path, embedder: FakeEmbedder) -> None:
    report = build_index(DOCS, embedder, index_dir)

    assert report.rebuilt
    assert report.documents == len(DOCS)
    assert report.embedded == report.chunks > 0
    assert report.deleted == 0

    index = open_with(index_dir, embedder)
    assert index.manifest.chunks == report.chunks == index.store.count() == len(index.bm25)
    assert index.manifest.embedding_model == "fake-embedding"
    assert index.manifest.embedding_dimensions == 64
    assert index.manifest.data_hash == data_hash(DOCS)

    # Both searches work on the opened index.
    query = "payments database connection pool exhausted"
    assert index.store.search(embedder.embed_query(query), k=3)
    assert index.bm25.search("INC-2026-031", k=1)[0].chunk.doc_id == "INC-2026-031"


def test_rerun_with_same_data_embeds_nothing(index_dir: Path, embedder: FakeEmbedder) -> None:
    build_index(DOCS, embedder, index_dir)
    calls = embedder.calls

    report = build_index(DOCS, embedder, index_dir)

    assert not report.rebuilt
    assert report.embedded == report.deleted == 0
    assert embedder.calls == calls  # no embedding API call at all


def test_changed_and_removed_documents_update_incrementally(
    index_dir: Path, embedder: FakeEmbedder
) -> None:
    first = build_index(DOCS, embedder, index_dir)
    removed = [c for c in chunk_documents(DOCS) if c.doc_id == "INC-2026-031"]
    edited = DOCS[0].model_copy(update={"body": DOCS[0].body + "\nOne more line.\n"})
    remaining = [edited, *(d for d in DOCS[1:] if d.doc_id != "INC-2026-031")]

    report = build_index(remaining, embedder, index_dir)

    assert not report.rebuilt
    assert report.embedded == 1  # only the edited (last) section of DOCS[0]
    assert report.deleted == 1 + len(removed)  # the old section + the removed incident's chunks
    index = open_with(index_dir, embedder)
    assert index.store.count() == report.chunks < first.chunks
    assert not any(h.chunk.doc_id == "INC-2026-031" for h in index.bm25.search("INC-2026-031"))


def test_front_matter_change_updates_chroma(index_dir: Path, embedder: FakeEmbedder) -> None:
    # Regression: changing only `service` used to keep the old chunks (and metadata) in Chroma.
    build_index(DOCS, embedder, index_dir)
    i = next(i for i, d in enumerate(DOCS) if d.doc_id == "payments-high-latency")
    moved = [*DOCS[:i], DOCS[i].model_copy(update={"service": "checkout"}), *DOCS[i + 1 :]]

    report = build_index(moved, embedder, index_dir)

    n = len([c for c in chunk_documents(DOCS) if c.doc_id == "payments-high-latency"])
    assert report.embedded == report.deleted == n
    index = open_with(index_dir, embedder)
    hits = index.store.search(embedder.embed_query("payments latency"), k=report.chunks)
    in_chroma = {h.chunk.service for h in hits if h.chunk.doc_id == "payments-high-latency"}
    in_bm25 = {c.service for c in index.bm25.chunks if c.doc_id == "payments-high-latency"}
    assert in_chroma == in_bm25 == {"checkout"}


def test_new_embedding_model_rebuilds_the_collection(index_dir: Path) -> None:
    build_index(DOCS, FakeEmbedder(dimensions=64), index_dir)
    other = FakeEmbedder(dimensions=32, model="other-model")

    report = build_index(DOCS, other, index_dir)

    assert report.rebuilt
    assert report.embedded == report.chunks
    assert read_manifest(index_dir).embedding_model == "other-model"
    assert open_with(index_dir, other).store.count() == report.chunks


def test_failed_build_leaves_no_manifest(index_dir: Path, embedder: FakeEmbedder) -> None:
    build_index(DOCS, embedder, index_dir)

    class Broken(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("API down")

    edited = DOCS[0].model_copy(update={"body": "## New\n\nA brand new section of text.\n"})
    with pytest.raises(RuntimeError, match="API down"):
        build_index([edited, *DOCS[1:]], Broken(dimensions=64), index_dir)

    assert not (index_dir / MANIFEST_FILE).exists()
    with pytest.raises(KnowledgeIndexError, match="run `make ingest`"):
        open_with(index_dir, embedder)
    # The next successful run repairs it.
    build_index(DOCS, embedder, index_dir)
    assert open_with(index_dir, embedder).store.count() > 0


def test_open_refuses_a_different_embedding_model(index_dir: Path, embedder: FakeEmbedder) -> None:
    build_index(DOCS, embedder, index_dir)
    with pytest.raises(KnowledgeIndexError, match="built with fake-embedding"):
        open_index(index_dir, "text-embedding-3-small", 1536)
    with pytest.raises(KnowledgeIndexError, match="64 dims"):
        open_index(index_dir, "fake-embedding", 128)


def test_open_refuses_a_different_collection(index_dir: Path, embedder: FakeEmbedder) -> None:
    build_index(DOCS, embedder, index_dir)
    with pytest.raises(KnowledgeIndexError, match="collection"):
        open_with(index_dir, embedder, collection="other")


def test_open_checks_files_and_counts(index_dir: Path, embedder: FakeEmbedder) -> None:
    with pytest.raises(KnowledgeIndexError, match=r"no manifest\.json"):
        open_with(index_dir, embedder)

    build_index(DOCS, embedder, index_dir)
    manifest_path = index_dir / MANIFEST_FILE
    good = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest_path.write_text(json.dumps({**good, "chunks": 1}), encoding="utf-8")
    with pytest.raises(KnowledgeIndexError, match="chunk counts differ"):
        open_with(index_dir, embedder)

    manifest_path.write_text(json.dumps({**good, "version": 99}), encoding="utf-8")
    with pytest.raises(KnowledgeIndexError, match="version 99"):
        open_with(index_dir, embedder)

    manifest_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(KnowledgeIndexError, match="invalid"):
        open_with(index_dir, embedder)

    manifest_path.write_text(json.dumps(good), encoding="utf-8")
    (index_dir / BM25_FILE).unlink()
    with pytest.raises(KnowledgeIndexError, match=r"no bm25\.json"):
        open_with(index_dir, embedder)


def test_data_hash_ignores_order_but_not_content() -> None:
    assert data_hash(DOCS) == data_hash(list(reversed(DOCS)))
    changed: list[Document] = [DOCS[0].model_copy(update={"title": "x"}), *DOCS[1:]]
    assert data_hash(changed) != data_hash(DOCS)
