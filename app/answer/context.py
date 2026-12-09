"""Small-to-big expansion: turn the reranked hits into the sources the answer is written from.

Chunks are small (good for precise search) but a single chunk often lacks context: the
"Diagnosis" section says what to check, the next section says what to do about it. So the
answer step sees more than the hits themselves:

    1. every hit chunk, best first
    2. then its neighbours in the same document (chunk_index ± 1, then ± 2, ... up to `window`),
       for the best hits first
    3. until the word budget is used up (the first hit is always included)

Chunks are grouped into ONE source per document, in the order of each document's best hit, and
put back in document order inside it (gaps marked "[...]"). Each source gets an id `S1`, `S2`,
... that the answer cites. Grouping by document also removes duplicates: two hits from the same
runbook become one source.

Neighbours come from the in-memory chunk list (the BM25 index holds every chunk), so expansion
needs no extra search calls.
"""

from collections.abc import Iterator, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.chunking import Chunk
from app.retrieval.documents import DocType
from app.retrieval.fusion import FusedHit


class ContextConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    window: int = Field(default=1, ge=0)  # neighbours on each side of a hit; 0 = hits only
    max_words: int = Field(default=1200, ge=1)  # budget for all sources together


class Source(BaseModel):
    """One document the answer may cite, with the parts of it the answer step was shown."""

    model_config = ConfigDict(frozen=True)

    id: str  # "S1", "S2", ... in order of relevance
    doc_id: str
    title: str
    doc_type: DocType
    service: str
    path: str  # e.g. "runbooks/payments-high-latency.md"
    rank: int  # 1-based rank of this document's best hit after reranking
    sections: list[str]  # headings of the included parts, in document order
    chunk_ids: list[str]  # all included chunks (hits and neighbours), in document order
    hit_chunk_ids: list[str]  # the included chunks that retrieval itself returned
    text: str = Field(exclude=True)  # what the LLM sees; not sent back to API clients


def _words(chunk: Chunk) -> int:
    return len(chunk.content.split())


def _candidates(
    hits: Sequence[FusedHit], doc_chunks: dict[str, dict[int, Chunk]], window: int
) -> Iterator[Chunk]:
    """Chunks in the order they should be added: hits, then nearest neighbours first."""
    for hit in hits:
        yield hit.chunk
    for distance in range(1, window + 1):
        for hit in hits:
            chunks = doc_chunks[hit.chunk.doc_id]
            for index in (hit.chunk.chunk_index - distance, hit.chunk.chunk_index + distance):
                if index in chunks:
                    yield chunks[index]


def _source_text(chunks: Sequence[Chunk]) -> str:
    """The included chunks of one document as markdown, with headings and "[...]" for gaps."""
    parts: list[str] = []
    previous: Chunk | None = None
    for chunk in chunks:
        if previous is not None and chunk.chunk_index != previous.chunk_index + 1:
            parts.append("[...]")
        if previous is None or chunk.section != previous.section or parts[-1] == "[...]":
            parts.append(f"## {chunk.section}")
        parts.append(chunk.content.strip())
        previous = chunk
    return "\n\n".join(parts)


def build_sources(
    hits: Sequence[FusedHit],
    all_chunks: Sequence[Chunk],
    config: ContextConfig | None = None,
) -> list[Source]:
    """Expand the hits (best first) into numbered sources within the word budget."""
    config = config or ContextConfig()
    doc_chunks: dict[str, dict[int, Chunk]] = {}
    for chunk in [*all_chunks, *(hit.chunk for hit in hits)]:
        doc_chunks.setdefault(chunk.doc_id, {})[chunk.chunk_index] = chunk

    selected: dict[str, dict[int, Chunk]] = {}  # doc_id -> {chunk_index: chunk}
    words = 0
    for chunk in _candidates(hits, doc_chunks, config.window):
        chosen = selected.get(chunk.doc_id, {})
        if chunk.chunk_index in chosen:
            continue
        if words > 0 and words + _words(chunk) > config.max_words:
            continue  # too big; a smaller chunk later in the order may still fit
        selected.setdefault(chunk.doc_id, {})[chunk.chunk_index] = chunk
        words += _words(chunk)

    hit_ids = {hit.chunk.chunk_id for hit in hits}
    best_rank: dict[str, int] = {}
    for rank, hit in enumerate(hits, start=1):
        best_rank.setdefault(hit.chunk.doc_id, rank)

    sources: list[Source] = []
    ordered = sorted(selected.items(), key=lambda item: best_rank[item[0]])
    for number, (doc_id, chosen) in enumerate(ordered, start=1):
        chunks = [chosen[i] for i in sorted(chosen)]
        first = chunks[0]
        sources.append(
            Source(
                id=f"S{number}",
                doc_id=doc_id,
                title=first.title,
                doc_type=first.doc_type,
                service=first.service,
                path=first.source,
                rank=best_rank[doc_id],
                sections=list(dict.fromkeys(c.section for c in chunks)),
                chunk_ids=[c.chunk_id for c in chunks],
                hit_chunk_ids=[c.chunk_id for c in chunks if c.chunk_id in hit_ids],
                text=_source_text(chunks),
            )
        )
    return sources
