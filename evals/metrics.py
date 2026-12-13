"""Retrieval metrics, measured on documents (not chunks).

Retrieval returns chunks, but an engineer is helped by finding the right *document* (several
chunks of one runbook are one find). So the hits are turned into a ranked list of documents
first: each document at the rank of its best chunk.

    ranked docs: [payments-high-latency, INC-2026-031, bad-deploy-rollback]
    relevant:    {INC-2026-031, database-connection-pool-exhaustion}

    hit@k     = 1 if any relevant doc is in the top k, else 0             -> 1
    recall@k  = share of the relevant docs found in the top k             -> 1/2
    RR        = 1 / rank of the first relevant doc (0 if none); MRR is    -> 1/2
                its mean over questions: is the right doc near the top?
"""

import math
from collections.abc import Collection, Sequence

from app.retrieval.fusion import FusedHit


def ranked_docs(hits: Sequence[FusedHit]) -> list[str]:
    """Document ids in order of their best-ranked chunk, without repeats."""
    return list(dict.fromkeys(hit.chunk.doc_id for hit in hits))


def hit_at_k(docs: Sequence[str], relevant: Collection[str], k: int) -> float:
    return 1.0 if any(doc in relevant for doc in docs[:k]) else 0.0


def recall_at_k(docs: Sequence[str], relevant: Collection[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall needs at least one relevant document")
    return len(set(docs[:k]) & set(relevant)) / len(set(relevant))


def reciprocal_rank(docs: Sequence[str], relevant: Collection[str]) -> float:
    for rank, doc in enumerate(docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (p50 = median, p95), enough for a few dozen values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
