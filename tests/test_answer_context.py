from pathlib import Path

from app.answer.context import ContextConfig, build_sources
from app.retrieval.chunking import Chunk, chunk_documents
from app.retrieval.documents import load_documents
from app.retrieval.fusion import FusedHit

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHUNKS = chunk_documents(load_documents(DATA_DIR))


def chunk(doc_id: str, index: int) -> Chunk:
    return next(c for c in CHUNKS if c.doc_id == doc_id and c.chunk_index == index)


def hits(*chunks: Chunk) -> list[FusedHit]:
    return [FusedHit(chunk=c, score=1.0, ranks=(i,)) for i, c in enumerate(chunks, start=1)]


def words(c: Chunk) -> int:
    return len(c.content.split())


def test_one_source_per_document_in_rank_order() -> None:
    found = hits(
        chunk("INC-2026-031", 2),
        chunk("payments-high-latency", 1),
        chunk("INC-2026-031", 4),  # same document as the best hit
    )
    sources = build_sources(found, CHUNKS, ContextConfig(window=0))

    assert [s.id for s in sources] == ["S1", "S2"]
    assert [s.doc_id for s in sources] == ["INC-2026-031", "payments-high-latency"]
    assert [s.rank for s in sources] == [1, 2]
    incident = sources[0]
    assert incident.chunk_ids == [chunk("INC-2026-031", i).chunk_id for i in (2, 4)]
    assert incident.hit_chunk_ids == incident.chunk_ids
    assert incident.path == "incidents/INC-2026-031-payments-latency-pool-size.md"
    assert incident.doc_type == "incident" and incident.service == "payments"


def test_window_adds_neighbours_in_document_order() -> None:
    best = chunk("INC-2026-031", 2)
    [source] = build_sources(hits(best), CHUNKS, ContextConfig(window=1))

    assert source.chunk_ids == [chunk("INC-2026-031", i).chunk_id for i in (1, 2, 3)]
    assert source.hit_chunk_ids == [best.chunk_id]
    assert source.sections == [chunk("INC-2026-031", i).section for i in (1, 2, 3)]


def test_source_text_has_headings_and_marks_gaps() -> None:
    first, last = chunk("INC-2026-031", 0), chunk("INC-2026-031", 4)
    [source] = build_sources(hits(first, last), CHUNKS, ContextConfig(window=0))

    assert source.text.startswith(f"## {first.section}\n\n{first.content.strip()}")
    assert f"[...]\n\n## {last.section}\n\n{last.content.strip()}" in source.text


def test_word_budget_keeps_hits_first_then_nearest_neighbours_of_the_best_hit() -> None:
    a, b = chunk("INC-2026-031", 2), chunk("payments-high-latency", 2)
    a_next = chunk("INC-2026-031", 3)
    budget = words(a) + words(b) + words(a_next)
    sources = build_sources(hits(a, b), CHUNKS, ContextConfig(window=1, max_words=budget))

    included = [cid for s in sources for cid in s.chunk_ids]
    assert a.chunk_id in included and b.chunk_id in included
    assert sum(words(c) for c in CHUNKS if c.chunk_id in included) <= budget
    # The best hit's neighbours are tried before the second hit's.
    assert len(included) > 2
    assert all(c.doc_id == a.doc_id for c in CHUNKS if c.chunk_id in set(included) - {b.chunk_id})


def test_the_best_hit_is_kept_even_when_it_is_over_budget() -> None:
    best = chunk("INC-2026-031", 2)
    sources = build_sources(
        hits(best, chunk("payments-high-latency", 1)), CHUNKS, ContextConfig(window=1, max_words=1)
    )
    assert [s.chunk_ids for s in sources] == [[best.chunk_id]]


def test_no_hits_no_sources() -> None:
    assert build_sources([], CHUNKS) == []


def test_source_text_is_not_serialised() -> None:
    [source] = build_sources(hits(chunk("INC-2026-031", 0)), CHUNKS)
    assert "text" not in source.model_dump()
