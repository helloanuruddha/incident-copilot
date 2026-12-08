from pathlib import Path

import pytest

from app.retrieval.chunking import Chunk, chunk_documents
from app.retrieval.documents import DocType, load_documents
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.store import (
    ChromaStore,
    MetadataFilter,
    StoreError,
    VectorStore,
    to_chroma_where,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_chunk(
    chunk_id: str,
    content: str,
    service: str = "payments",
    doc_type: DocType = "runbook",
    tags: tuple[str, ...] = ("latency",),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        source=f"runbooks/{chunk_id}.md",
        title=f"Title {chunk_id}",
        section="Diagnosis",
        heading_path=f"Title {chunk_id} > Diagnosis",
        chunk_index=0,
        part=1,
        service=service,
        doc_type=doc_type,
        tags=tags,
        content=content,
        text=f"Title {chunk_id} > Diagnosis\n\n{content}",
    )


CHUNKS = [
    make_chunk("pool", "database connection pool exhausted timeouts", service="all"),
    make_chunk("payflow", "payflow provider timeouts payments latency"),
    make_chunk("jwks", "jwt signing key rotation unknown kid", service="auth"),
    make_chunk("smtp", "email smtp throttling queue backlog", service="notifications"),
    make_chunk("inc-pool", "pool size regression after deploy", doc_type="incident", tags=()),
]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimensions=128)


@pytest.fixture
def store(tmp_path: Path, embedder: FakeEmbedder) -> ChromaStore:
    store = ChromaStore.persistent(tmp_path / "chroma")
    store.upsert(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    return store


def test_search_returns_most_similar_first_with_cosine_scores(
    store: ChromaStore, embedder: FakeEmbedder
) -> None:
    hits = store.search(embedder.embed_query("connection pool exhausted"), k=3)

    assert hits[0].chunk.chunk_id == "pool"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(-1.0 <= h.score <= 1.0 + 1e-6 for h in hits)


def test_search_round_trips_the_whole_chunk(store: ChromaStore, embedder: FakeEmbedder) -> None:
    hit = store.search(embedder.embed_query("jwt signing key rotation"), k=1)[0]
    assert hit.chunk == CHUNKS[2]


def test_chunk_without_tags_round_trips(store: ChromaStore, embedder: FakeEmbedder) -> None:
    hit = store.search(embedder.embed_query("pool size regression after deploy"), k=1)[0]
    assert hit.chunk == CHUNKS[4]
    assert hit.chunk.tags == ()


def test_filter_by_service(store: ChromaStore, embedder: FakeEmbedder) -> None:
    query = embedder.embed_query("timeouts")
    hits = store.search(query, k=10, filters=MetadataFilter(services=("payments", "all")))
    assert {h.chunk.chunk_id for h in hits} == {"pool", "payflow", "inc-pool"}


def test_filter_by_service_and_type(store: ChromaStore, embedder: FakeEmbedder) -> None:
    query = embedder.embed_query("timeouts")
    filters = MetadataFilter(services=("payments",), doc_types=("incident",))
    hits = store.search(query, k=10, filters=filters)
    assert [h.chunk.chunk_id for h in hits] == ["inc-pool"]


def test_k_larger_than_store_returns_everything(store: ChromaStore, embedder: FakeEmbedder) -> None:
    assert len(store.search(embedder.embed_query("anything"), k=100)) == len(CHUNKS)


def test_empty_store_returns_no_hits(tmp_path: Path, embedder: FakeEmbedder) -> None:
    empty = ChromaStore.persistent(tmp_path / "empty")
    assert empty.search(embedder.embed_query("x"), k=5) == []


def test_upsert_replaces_existing_ids(store: ChromaStore, embedder: FakeEmbedder) -> None:
    updated = make_chunk("smtp", "email provider rate limited 421", service="notifications")
    store.upsert([updated], embedder.embed_documents([updated.text]))

    assert store.count() == len(CHUNKS)
    hit = store.search(embedder.embed_query("rate limited 421"), k=1)[0]
    assert hit.chunk.content == "email provider rate limited 421"


def test_delete_and_ids(store: ChromaStore) -> None:
    assert store.ids() == {c.chunk_id for c in CHUNKS}
    store.delete(["jwks", "does-not-exist"])
    store.delete([])
    assert store.ids() == {c.chunk_id for c in CHUNKS} - {"jwks"}


def test_data_persists_after_reopening(tmp_path: Path, embedder: FakeEmbedder) -> None:
    path = tmp_path / "chroma"
    first = ChromaStore.persistent(path)
    first.upsert(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    del first

    reopened = ChromaStore.persistent(path)
    assert reopened.count() == len(CHUNKS)


@pytest.mark.parametrize(
    ("chunks", "embeddings", "message"),
    [
        (CHUNKS[:2], [[1.0, 0.0]], "2 chunks but 1 embeddings"),
        ([CHUNKS[0], CHUNKS[0]], [[1.0, 0.0], [0.0, 1.0]], "duplicate chunk ids"),
        (CHUNKS[:2], [[1.0, 0.0], [1.0]], "different lengths"),
    ],
)
def test_upsert_rejects_bad_input(
    tmp_path: Path, chunks: list[Chunk], embeddings: list[list[float]], message: str
) -> None:
    with pytest.raises(StoreError, match=message):
        ChromaStore.persistent(tmp_path / "bad").upsert(chunks, embeddings)


def test_search_rejects_k_below_one(store: ChromaStore, embedder: FakeEmbedder) -> None:
    with pytest.raises(StoreError, match="k must be at least 1"):
        store.search(embedder.embed_query("x"), k=0)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (None, None),
        (MetadataFilter(), None),
        (MetadataFilter(services=("auth",)), {"service": {"$in": ["auth"]}}),
        (
            MetadataFilter(services=("auth", "all"), doc_types=("runbook",)),
            {"$and": [{"service": {"$in": ["auth", "all"]}}, {"doc_type": {"$in": ["runbook"]}}]},
        ),
    ],
)
def test_to_chroma_where(filters: MetadataFilter | None, expected: object) -> None:
    assert to_chroma_where(filters) == expected


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (MetadataFilter(), {"pool", "payflow", "jwks", "smtp", "inc-pool"}),
        (MetadataFilter(services=("payments", "all")), {"pool", "payflow", "inc-pool"}),
        (MetadataFilter(doc_types=("incident",)), {"inc-pool"}),
        (MetadataFilter(services=("auth",), doc_types=("incident",)), set()),
    ],
)
def test_filter_matches_agrees_with_chroma(
    store: ChromaStore, embedder: FakeEmbedder, filters: MetadataFilter, expected: set[str]
) -> None:
    in_python = {c.chunk_id for c in CHUNKS if filters.matches(c)}
    in_chroma = {h.chunk.chunk_id for h in store.search(embedder.embed_query("x"), 10, filters)}
    assert in_python == in_chroma == expected


def test_chroma_store_satisfies_protocol(tmp_path: Path) -> None:
    assert isinstance(ChromaStore.persistent(tmp_path / "p"), VectorStore)


def test_sample_data_end_to_end_with_fake_embedder(tmp_path: Path, embedder: FakeEmbedder) -> None:
    chunks = chunk_documents(load_documents(DATA_DIR))
    store = ChromaStore.persistent(tmp_path / "kb")
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))

    assert store.count() == len(chunks)
    hits = store.search(
        embedder.embed_query("PoolTimeoutError timed out waiting for connection pool max"),
        k=5,
        filters=MetadataFilter(services=("payments", "all")),
    )
    assert {h.chunk.service for h in hits} <= {"payments", "all"}
    assert any(
        h.chunk.doc_id in {"INC-2026-031", "database-connection-pool-exhaustion"} for h in hits
    )
