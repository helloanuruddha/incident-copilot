"""Reciprocal Rank Fusion (RRF): merge several ranked result lists into one.

We search with several queries (the question + rewrites) and two methods (vector + BM25), so we
get several ranked lists whose scores are not comparable (cosine similarity vs BM25). RRF only
uses each chunk's *rank* in each list:

    rrf_score(chunk) = Σ over lists where the chunk appears:  weight / (k + rank)

rank is 1-based; k (default 60, from the original paper) dampens the gap between rank 1 and
rank 2, so a chunk that shows up in many lists beats one that is first in just one list.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from app.retrieval.chunking import Chunk
from app.retrieval.store import Hit

DEFAULT_RRF_K = 60


class FusedHit(BaseModel):
    """A chunk after fusion. `ranks[i]` is its 1-based rank in input list i, or None."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    ranks: tuple[int | None, ...]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Hit]],
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Fuse ranked lists of hits (each best first) into one list, best first."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError(f"{len(result_lists)} result lists but {len(weights)} weights")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    ranks: dict[str, list[int | None]] = {}
    for list_index, (hits, weight) in enumerate(zip(result_lists, weights, strict=True)):
        rank = 0
        seen: set[str] = set()
        for hit in hits:
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:  # a list should not count the same chunk twice
                continue
            seen.add(chunk_id)
            rank += 1
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
            chunks.setdefault(chunk_id, hit.chunk)
            ranks.setdefault(chunk_id, [None] * len(result_lists))[list_index] = rank

    def best_rank(chunk_id: str) -> int:
        return min(r for r in ranks[chunk_id] if r is not None)

    # Highest score first; ties: best single rank, then chunk id (stable, deterministic).
    order = sorted(scores, key=lambda cid: (-scores[cid], best_rank(cid), cid))
    if limit is not None:
        order = order[:limit]
    return [
        FusedHit(chunk=chunks[cid], score=scores[cid], ranks=tuple(ranks[cid])) for cid in order
    ]
