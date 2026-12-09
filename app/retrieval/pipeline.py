"""Retrieval pipeline: steps ③-⑥ of the RAG design (see PLAN.md).

    queries = [question, *rewrites]                       (rewrites come from the query plan)
    ③ for each query: dense (Chroma) top k + BM25 top k, both with the plan's metadata filter
       too few hits with the filter? -> search again without it (the plan may have guessed wrong)
    ④ fuse all ranked lists with Reciprocal Rank Fusion -> top `fused_k` candidates
    ⑤ rerank (one LLM call) -> top `top_n`
    ⑥ verdict: relevant / partial / irrelevant (the answer step uses it)
       "irrelevant" with a filter? -> search, fuse and rerank once more without it (corrective
       retrieval): the plan's service can be wrong even when the filter finds plenty, e.g.
       "JWT key rotation" -> auth, while that incident is filed under checkout. Costs one extra
       rerank call, only in this case; the embeddings are reused.

Every step can be switched off (`RetrievalConfig`), so the evals can measure what each adds:
dense only -> + BM25 -> + filters -> + multi-query -> + rerank.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.llm import UsageTracker
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import Embedder
from app.retrieval.fusion import FusedHit, reciprocal_rank_fusion
from app.retrieval.rerank import Reranker, RerankResult, Verdict
from app.retrieval.store import Hit, MetadataFilter, VectorStore


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    dense_k: int = Field(default=20, ge=1)  # hits per query from vector search
    bm25_k: int = Field(default=20, ge=1)  # hits per query from BM25
    fused_k: int = Field(default=15, ge=1)  # candidates kept after fusion (sent to the reranker)
    top_n: int = Field(default=5, ge=1)  # final hits after reranking
    min_filtered_hits: int = Field(default=3, ge=0)  # fewer with the filter -> drop the filter
    use_bm25: bool = True
    use_filters: bool = True
    retry_unfiltered: bool = True  # verdict "irrelevant" with a filter -> retry without it

    @classmethod
    def from_settings(cls, settings: Settings) -> "RetrievalConfig":
        return cls(
            dense_k=settings.retrieval_dense_k,
            bm25_k=settings.retrieval_bm25_k,
            fused_k=settings.retrieval_fused_k,
            top_n=settings.retrieval_top_n,
            min_filtered_hits=settings.retrieval_min_filtered_hits,
            use_bm25=settings.bm25_enabled,
            use_filters=settings.metadata_filter_enabled,
            retry_unfiltered=settings.retrieval_retry_unfiltered,
        )


class RetrievalResult(BaseModel):
    """What was searched and what was found; enough to explain (and evaluate) a result."""

    queries: list[str]
    filters: MetadataFilter | None  # the filter actually used (None if dropped or off)
    filter_dropped: bool  # the plan's filter was removed (see filter_dropped_reason)
    # too_few_hits: the filtered search found < min_filtered_hits chunks
    # irrelevant: the reranker found nothing relevant with the filter (one extra rerank call)
    filter_dropped_reason: Literal["too_few_hits", "irrelevant"] | None = None
    candidates: list[FusedHit]  # after fusion, before reranking
    hits: list[FusedHit]  # final, best first
    verdict: Verdict | None  # None: not judged (no reranker)


class RetrievalPipeline:
    def __init__(
        self,
        store: VectorStore,
        bm25: BM25Index,
        embedder: Embedder,
        reranker: Reranker,
        config: RetrievalConfig | None = None,
    ) -> None:
        self._store = store
        self._bm25 = bm25
        self._embedder = embedder
        self._reranker = reranker
        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        question: str,
        rewrites: Sequence[str] = (),
        filters: MetadataFilter | None = None,
        usage: UsageTracker | None = None,
    ) -> RetrievalResult:
        queries = [question, *rewrites]
        vectors = self._embedder.embed_documents(queries)  # one API call for all queries

        filters = filters if self.config.use_filters else None
        lists = self._search(queries, vectors, filters)
        reason: Literal["too_few_hits", "irrelevant"] | None = None
        if filters is not None and _unique_chunks(lists) < self.config.min_filtered_hits:
            lists = self._search(queries, vectors, None)
            filters, reason = None, "too_few_hits"

        candidates, reranked = self._fuse_and_rerank(question, lists, usage)
        if (
            filters is not None
            and reranked.verdict == "irrelevant"
            and self.config.retry_unfiltered
        ):
            lists = self._search(queries, vectors, None)
            candidates, reranked = self._fuse_and_rerank(question, lists, usage)
            filters, reason = None, "irrelevant"

        return RetrievalResult(
            queries=queries,
            filters=filters,
            filter_dropped=reason is not None,
            filter_dropped_reason=reason,
            candidates=candidates,
            hits=reranked.hits,
            verdict=reranked.verdict,
        )

    def _fuse_and_rerank(
        self, question: str, lists: Sequence[Sequence[Hit]], usage: UsageTracker | None
    ) -> tuple[list[FusedHit], RerankResult]:
        candidates = reciprocal_rank_fusion(lists, limit=self.config.fused_k)
        return candidates, self._reranker.rerank(question, candidates, self.config.top_n, usage)

    def _search(
        self,
        queries: Sequence[str],
        vectors: Sequence[Sequence[float]],
        filters: MetadataFilter | None,
    ) -> list[list[Hit]]:
        """One ranked list per (query, method): 2 lists per query with BM25, else 1."""
        lists: list[list[Hit]] = []
        for query, vector in zip(queries, vectors, strict=True):
            lists.append(self._store.search(vector, self.config.dense_k, filters))
            if self.config.use_bm25:
                lists.append(self._bm25.search(query, self.config.bm25_k, filters))
        return lists


def _unique_chunks(lists: Sequence[Sequence[Hit]]) -> int:
    return len({hit.chunk.chunk_id for hits in lists for hit in hits})
