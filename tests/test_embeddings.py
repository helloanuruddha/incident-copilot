import math

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from app.config import Settings
from app.retrieval.embeddings import (
    Embedder,
    EmbeddingError,
    FakeEmbedder,
    LangChainEmbedder,
    openai_embedder,
)


class ShortEmbeddings(Embeddings):
    """Returns the wrong number of vectors / wrong sizes, to test the wrapper's checks."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 8 for _ in texts[:-1]]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 3


def test_langchain_embedder_delegates_and_keeps_order() -> None:
    inner = DeterministicFakeEmbedding(size=8)
    embedder = LangChainEmbedder(inner, model="fake", dimensions=8)

    vectors = embedder.embed_documents(["a", "b", "c"])

    assert vectors == inner.embed_documents(["a", "b", "c"])
    assert embedder.embed_query("a") == inner.embed_query("a")
    assert embedder.embed_documents([]) == []


def test_langchain_embedder_rejects_missing_vectors() -> None:
    embedder = LangChainEmbedder(ShortEmbeddings(), model="short", dimensions=8)
    with pytest.raises(EmbeddingError, match="asked for 2 embeddings, got 1"):
        embedder.embed_documents(["a", "b"])


def test_langchain_embedder_rejects_wrong_vector_size() -> None:
    embedder = LangChainEmbedder(ShortEmbeddings(), model="short", dimensions=8)
    with pytest.raises(EmbeddingError, match="expected 8 dimensions from short, got 3"):
        embedder.embed_query("hi")


def test_empty_text_is_rejected_before_calling_the_model() -> None:
    embedder = LangChainEmbedder(ShortEmbeddings(), model="short", dimensions=8)
    with pytest.raises(EmbeddingError, match="text 1 is empty"):
        embedder.embed_documents(["ok", "   "])


def settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"_env_file": None, "openai_api_key": SecretStr("sk-test")}
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_openai_embedder_is_configured_from_settings() -> None:
    embedder = openai_embedder(
        settings(embedding_batch_size=50, openai_max_retries=4, openai_timeout_seconds=12)
    )
    inner = embedder._embeddings

    assert embedder.model == "text-embedding-3-small"
    assert embedder.dimensions == 1536
    assert isinstance(inner, OpenAIEmbeddings)
    assert inner.model == "text-embedding-3-small"
    assert inner.dimensions is None
    assert inner.chunk_size == 50
    assert inner.max_retries == 4
    assert inner.request_timeout == 12
    assert inner.check_embedding_ctx_length is False  # no tiktoken download at runtime


def test_openai_embedder_uses_custom_dimensions() -> None:
    embedder = openai_embedder(
        settings(embedding_model="text-embedding-3-large", embedding_dimensions=256)
    )
    assert embedder.dimensions == 256
    assert isinstance(embedder._embeddings, OpenAIEmbeddings)
    assert embedder._embeddings.dimensions == 256


def test_openai_embedder_requires_api_key() -> None:
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY is not set"):
        openai_embedder(settings(openai_api_key=None))


def test_openai_embedder_needs_dimensions_for_unknown_model() -> None:
    with pytest.raises(EmbeddingError, match="unknown default dimensions"):
        openai_embedder(settings(embedding_model="some-new-model"))


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # vectors are unit length


def test_fake_embedder_is_deterministic_normalised_and_similarity_aware() -> None:
    embedder = FakeEmbedder(dimensions=128)
    pool = embedder.embed_query("database connection pool exhausted")
    pool_again = FakeEmbedder(dimensions=128).embed_query("database connection pool exhausted")
    similar = embedder.embed_query("connection pool timeout on the database")
    unrelated = embedder.embed_query("order confirmation email delayed")

    assert pool == pool_again
    assert len(pool) == 128
    assert math.isclose(sum(v * v for v in pool), 1.0)
    assert cosine(pool, similar) > cosine(pool, unrelated)


def test_embedders_satisfy_protocol() -> None:
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(openai_embedder(settings()), Embedder)
