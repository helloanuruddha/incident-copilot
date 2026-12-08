"""Keyword search with BM25 (scoring by the `bm25s` library, tokenizing by us).

Why: vector search is good at meaning ("slow" ≈ "latency") but weak at exact strings that matter
in incidents: `PoolTimeoutError`, `INC-2026-031`, `DB_POOL_MAX`, SMTP code `421`. BM25 scores
chunks by how often the query's words appear in them, giving rare words more weight.

`bm25s` (method "lucene") computes, for each query term t found in chunk d:

    idf(t) * tf(t, d) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      (always > 0)

- tf: how often t occurs in chunk d; df: how many chunks contain t; N: number of chunks.
- k1 (default 1.5) limits how much repeating a word helps; b (default 0.75) controls how much
  long chunks are penalised.

What stays our own code: the tokenizer (built for identifiers like `PoolTimeoutError`), the
metadata filter (the same `MetadataFilter` used for Chroma) and saving the index. The index is
small (one entry per chunk), so `load` simply rebuilds it from the saved chunks.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path

import bm25s
from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.chunking import Chunk
from app.retrieval.store import Hit, MetadataFilter

# Words too common to help ranking. (A word string is easier to read than a 56-line list.)
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my no not of on or our so than that the their then there these they this to was we
    were what when where which who why will with you your""".split()  # noqa: SIM905
)

# A "word": letters/digits, optionally joined by . _ - (keeps `INC-2026-031`, `4.7.0`,
# `db_pool_max` together). CamelCase is split separately below.
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_PARTS = re.compile(r"[._-]")


def _stem(word: str) -> str:
    """Very light stemming: plural -> singular ("timeouts" -> "timeout").

    Deliberately minimal; vector search handles other word forms.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Split text into search terms.

    Compound tokens are kept whole AND split into parts, so both an exact match on
    `PoolTimeoutError` / `INC-2026-031` / `db_pool_max` and a match on a part ("pool",
    "timeout", "2026") work.
    """
    terms: list[str] = []
    for raw in _TOKEN.findall(text):
        parts = [p for p in _PARTS.split(raw) if p]
        sub_words = [w for part in parts for w in _CAMEL.findall(part)]
        candidates = [raw] if len(sub_words) <= 1 else [raw, *sub_words]
        for candidate in candidates:
            word = candidate.lower()
            if word in STOPWORDS:
                continue
            terms.append(_stem(word) if word.isalpha() else word)
    return terms


class BM25Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    k1: float = Field(default=1.5, ge=0)
    b: float = Field(default=0.75, ge=0, le=1)


class _IndexFile(BaseModel):
    """What `save` writes to disk."""

    config: BM25Config
    chunks: list[Chunk]


class BM25Index:
    """In-memory BM25 index over chunks."""

    def __init__(self, chunks: Sequence[Chunk], config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self._chunks = list(chunks)
        self._model: bm25s.BM25 | None = None
        if self._chunks:  # bm25s cannot index an empty corpus
            self._model = bm25s.BM25(k1=self.config.k1, b=self.config.b, method="lucene")
            self._model.index([tokenize(c.text) for c in self._chunks], show_progress=False)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def search(self, query: str, k: int = 5, filters: MetadataFilter | None = None) -> list[Hit]:
        """The `k` best-matching chunks, best first. Chunks with no matching term are left out."""
        if k < 1:
            raise ValueError("k must be at least 1")
        terms = list(dict.fromkeys(tokenize(query)))  # unique; unknown terms score 0
        if self._model is None or not terms:
            return []

        scores = self._model.get_scores(terms)
        scored = [
            (float(score), i)
            for i, score in enumerate(scores)
            if score > 0 and (filters is None or filters.matches(self._chunks[i]))
        ]
        # Highest score first; ties broken by original chunk order for stable results.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [Hit(chunk=self._chunks[i], score=score) for score, i in scored[:k]]

    def save(self, path: Path) -> None:
        """Save the chunks and settings as JSON; `load` rebuilds the index from them."""
        data = _IndexFile(config=self.config, chunks=self._chunks)
        path.write_text(data.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        data = _IndexFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
        return cls(data.chunks, data.config)
