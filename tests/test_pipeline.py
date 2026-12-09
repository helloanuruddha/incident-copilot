from pathlib import Path

import pytest

from app.config import Settings
from app.llm import FakeLLM
from app.retrieval.bm25 import BM25Index
from app.retrieval.chunking import chunk_documents
from app.retrieval.documents import load_documents
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.pipeline import RetrievalConfig, RetrievalPipeline
from app.retrieval.rerank import LLMReranker, NoopReranker, RerankReply
from app.retrieval.store import ChromaStore, MetadataFilter

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHUNKS = chunk_documents(load_documents(DATA_DIR))


@pytest.fixture(scope="module")
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimensions=256)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory, embedder: FakeEmbedder) -> ChromaStore:
    store = ChromaStore.persistent(tmp_path_factory.mktemp("pipeline") / "chroma")
    store.upsert(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    return store


@pytest.fixture(scope="module")
def bm25() -> BM25Index:
    return BM25Index(CHUNKS)


def pipeline(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder, **config: object
) -> RetrievalPipeline:
    return RetrievalPipeline(
        store, bm25, embedder, NoopReranker(), RetrievalConfig.model_validate(config)
    )


def test_finds_the_right_documents(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    # Before reranking the promise is "the right documents are among the candidates"; putting
    # them on top is the reranker's job. (RRF favours chunks that several lists agree on, so a
    # chunk only BM25 finds can sit below ones both lists rank moderately.)
    result = pipeline(store, bm25, embedder).retrieve("PoolTimeoutError in payments")
    candidate_docs = {h.chunk.doc_id for h in result.candidates}
    assert {"INC-2026-031", "database-connection-pool-exhaustion"} <= candidate_docs


def test_searches_question_and_rewrites_with_one_embedding_call(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    calls = embedder.calls
    result = pipeline(store, bm25, embedder).retrieve(
        "payments slow", rewrites=["payments latency", "db pool timeouts"]
    )
    assert result.queries == ["payments slow", "payments latency", "db pool timeouts"]
    assert embedder.calls == calls + 1
    # One ranked list per (query, method): 3 queries x (dense + BM25).
    assert all(len(h.ranks) == 6 for h in result.candidates)


def test_bm25_can_be_switched_off(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    result = pipeline(store, bm25, embedder, use_bm25=False).retrieve("payments slow")
    assert all(len(h.ranks) == 1 for h in result.candidates)  # dense only


def test_limits(store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder) -> None:
    result = pipeline(store, bm25, embedder, fused_k=7, top_n=3).retrieve("payments latency")
    assert len(result.candidates) == 7
    assert len(result.hits) == 3


def test_filter_is_applied(store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder) -> None:
    only_auth = MetadataFilter(services=("auth", "all"))
    result = pipeline(store, bm25, embedder).retrieve("login errors", filters=only_auth)
    assert result.filters == only_auth and not result.filter_dropped
    assert result.candidates
    assert {h.chunk.service for h in result.candidates} <= {"auth", "all"}


def test_filter_with_too_few_hits_is_dropped(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    nothing = MetadataFilter(services=("billing",))  # no such service
    result = pipeline(store, bm25, embedder).retrieve("payments latency", filters=nothing)
    assert result.filter_dropped and result.filters is None
    assert result.filter_dropped_reason == "too_few_hits"
    assert result.candidates


def test_filters_can_be_switched_off(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    only_auth = MetadataFilter(services=("auth",))
    result = pipeline(store, bm25, embedder, use_filters=False).retrieve(
        "payments latency", filters=only_auth
    )
    assert result.filters is None and not result.filter_dropped
    assert any(h.chunk.service == "payments" for h in result.candidates)


def test_reranker_order_and_verdict_are_used(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    llm = FakeLLM([RerankReply(ranking=[2, 1], verdict="partial")])
    pipe = RetrievalPipeline(
        store, bm25, embedder, LLMReranker(llm), RetrievalConfig(fused_k=4, top_n=2)
    )
    result = pipe.retrieve("payments latency")
    assert [h.chunk.chunk_id for h in result.hits] == [
        result.candidates[1].chunk.chunk_id,
        result.candidates[0].chunk.chunk_id,
    ]
    assert result.verdict == "partial"


def reranking_pipeline(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder, llm: FakeLLM, **config: object
) -> RetrievalPipeline:
    return RetrievalPipeline(
        store, bm25, embedder, LLMReranker(llm), RetrievalConfig.model_validate(config)
    )


def rerank_reply(verdict: str) -> RerankReply:
    return RerankReply.model_validate({"ranking": [], "verdict": verdict})


ONLY_AUTH = MetadataFilter(services=("auth", "all"))


def test_irrelevant_with_filter_retries_once_without_it(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    # The plan guessed the wrong service: plenty of auth hits, none of them relevant.
    llm = FakeLLM([rerank_reply("irrelevant"), rerank_reply("relevant")])
    calls = embedder.calls
    result = reranking_pipeline(store, bm25, embedder, llm).retrieve(
        "payments latency", filters=ONLY_AUTH
    )

    assert [c.step for c in llm.calls] == ["rerank", "rerank"]
    assert result.verdict == "relevant"
    assert result.filters is None and result.filter_dropped
    assert result.filter_dropped_reason == "irrelevant"
    assert any(h.chunk.service == "payments" for h in result.candidates)
    assert embedder.calls == calls + 1  # the retry reuses the query embeddings


def test_still_irrelevant_after_the_retry(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    llm = FakeLLM([rerank_reply("irrelevant"), rerank_reply("irrelevant")])
    result = reranking_pipeline(store, bm25, embedder, llm).retrieve(
        "payments latency", filters=ONLY_AUTH
    )
    assert result.verdict == "irrelevant" and len(llm.calls) == 2  # no third attempt


@pytest.mark.parametrize(
    ("verdict", "filters", "config"),
    [
        ("relevant", ONLY_AUTH, {}),  # the filter worked
        ("partial", ONLY_AUTH, {}),  # something useful was found
        ("irrelevant", None, {}),  # nothing to drop
        ("irrelevant", ONLY_AUTH, {"retry_unfiltered": False}),  # switched off
    ],
)
def test_no_retry(
    store: ChromaStore,
    bm25: BM25Index,
    embedder: FakeEmbedder,
    verdict: str,
    filters: MetadataFilter | None,
    config: dict[str, object],
) -> None:
    llm = FakeLLM([rerank_reply(verdict)])
    result = reranking_pipeline(store, bm25, embedder, llm, **config).retrieve(
        "login errors", filters=filters
    )
    assert len(llm.calls) == 1
    assert result.filters == filters and not result.filter_dropped
    assert result.filter_dropped_reason is None


def test_no_second_drop_after_too_few_hits(
    store: ChromaStore, bm25: BM25Index, embedder: FakeEmbedder
) -> None:
    llm = FakeLLM([rerank_reply("irrelevant")])
    result = reranking_pipeline(store, bm25, embedder, llm).retrieve(
        "payments latency", filters=MetadataFilter(services=("billing",))
    )
    assert len(llm.calls) == 1  # the filter was already dropped before reranking
    assert result.filter_dropped_reason == "too_few_hits"


def test_config_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        retrieval_top_n=3,
        bm25_enabled=False,
        metadata_filter_enabled=False,
        retrieval_retry_unfiltered=False,
    )
    config = RetrievalConfig.from_settings(settings)
    assert (config.top_n, config.use_bm25, config.use_filters) == (3, False, False)
    assert config.retry_unfiltered is False
    assert config.dense_k == settings.retrieval_dense_k
