"""Turn text into vectors.

`Embedder` is the interface the rest of the app uses. It adds `model` and `dimensions` to the
usual embed methods, because the index manifest records them and startup checks that queries
are embedded with the same model as the index.

- `LangChainEmbedder` wraps any LangChain `Embeddings` (in production: `OpenAIEmbeddings`,
  built by `openai_embedder`). LangChain handles batching, retries and timeouts.
- `FakeEmbedder` is deterministic and offline, for unit tests.

Embedding cost is not tracked: it is ~1000x cheaper than the chat calls (see PLAN.md).
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

# Default output size of OpenAI embedding models (used when `dimensions` is not set).
_OPENAI_DEFAULT_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class EmbeddingError(RuntimeError):
    """Embedding failed or returned something unexpected."""


@runtime_checkable
class Embedder(Protocol):
    @property
    def model(self) -> str:
        """Model name; stored with the index so query and index embeddings always match."""
        ...

    @property
    def dimensions(self) -> int:
        """Length of every vector this embedder returns."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many texts (e.g. chunks), in the same order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""
        ...


def _check_texts(texts: Sequence[str]) -> None:
    for i, text in enumerate(texts):
        if not text.strip():
            raise EmbeddingError(f"text {i} is empty; the embeddings API rejects empty input")


class LangChainEmbedder:
    """An `Embedder` on top of a LangChain `Embeddings`, with input and output checks."""

    def __init__(self, embeddings: Embeddings, model: str, dimensions: int) -> None:
        self._embeddings = embeddings
        self._model = model
        self._dimensions = dimensions

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        _check_texts(texts)
        if not texts:
            return []
        vectors = self._embeddings.embed_documents(list(texts))
        if len(vectors) != len(texts):
            raise EmbeddingError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        for vector in vectors:
            self._check_size(vector)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        _check_texts([text])
        return self._check_size(self._embeddings.embed_query(text))

    def _check_size(self, vector: list[float]) -> list[float]:
        if len(vector) != self._dimensions:
            raise EmbeddingError(
                f"expected {self._dimensions} dimensions from {self._model}, got {len(vector)}"
            )
        return vector


def embedding_dimensions(settings: Settings) -> int:
    """The vector size the configured model returns: EMBEDDING_DIMENSIONS or the model default."""
    if settings.embedding_dimensions is not None:
        return settings.embedding_dimensions
    model = settings.embedding_model
    if model not in _OPENAI_DEFAULT_DIMENSIONS:
        raise EmbeddingError(f"unknown default dimensions for {model!r}; set EMBEDDING_DIMENSIONS")
    return _OPENAI_DEFAULT_DIMENSIONS[model]


def openai_embedder(settings: Settings) -> LangChainEmbedder:
    """Build the production embedder (LangChain `OpenAIEmbeddings`) from settings."""
    if settings.openai_api_key is None:
        raise EmbeddingError("OPENAI_API_KEY is not set")
    model = settings.embedding_model
    dimensions = embedding_dimensions(settings)

    embeddings = OpenAIEmbeddings(
        model=model,
        openai_api_key=settings.openai_api_key,
        dimensions=settings.embedding_dimensions,
        chunk_size=settings.embedding_batch_size,  # texts per API request
        max_retries=settings.openai_max_retries,  # retries 429/5xx with backoff
        request_timeout=settings.openai_timeout_seconds,
        # Skip tiktoken length checks: tiktoken downloads its tokenizer files on first use
        # (slow, needs internet on Cloud Run cold starts), and our chunks are far below the
        # model's 8191-token limit.
        check_embedding_ctx_length=False,
    )
    return LangChainEmbedder(embeddings, model=model, dimensions=dimensions)


_WORD = re.compile(r"[a-z0-9_]+")


class FakeEmbedder:
    """Deterministic, offline embedder for tests ("hashed bag of words").

    Each word is hashed into one of `dimensions` buckets and the vector is L2-normalised, so
    texts that share words get a high cosine similarity. Good enough to test search ordering
    and filters without calling an API.
    """

    def __init__(self, dimensions: int = 256, model: str = "fake-embedding") -> None:
        self._dimensions = dimensions
        self._model = model
        self.calls = 0  # number of embed_* calls, so tests can check caching/batching

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        _check_texts(texts)
        self.calls += 1
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        _check_texts([text])
        self.calls += 1
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for word in _WORD.findall(text.lower()):
            bucket = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big")
            vector[bucket % self._dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:  # only punctuation: return a fixed unit vector
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]
