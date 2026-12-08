import math
from pathlib import Path

import pytest

from app.retrieval.bm25 import BM25Config, BM25Index, tokenize
from app.retrieval.chunking import Chunk, chunk_documents
from app.retrieval.documents import DocType, load_documents
from app.retrieval.store import MetadataFilter

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_chunk(
    chunk_id: str, text: str, service: str = "payments", doc_type: DocType = "runbook"
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        source=f"runbooks/{chunk_id}.md",
        title=chunk_id,
        section="S",
        heading_path=f"{chunk_id} > S",
        chunk_index=0,
        part=1,
        service=service,
        doc_type=doc_type,
        tags=(),
        content=text,
        text=text,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Why is the payments service slow?", ["payment", "service", "slow"]),
        ("PoolTimeoutError", ["pooltimeouterror", "pool", "timeout", "error"]),
        ("INC-2026-031", ["inc-2026-031", "inc", "2026", "031"]),
        ("DB_POOL_MAX", ["db_pool_max", "db", "pool", "max"]),
        ("smtp 421 4.7.0", ["smtp", "421", "4.7.0", "4", "7", "0"]),
        ("retries policies class status", ["retry", "policy", "class", "status"]),
        ("", []),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


CORPUS = [
    make_chunk("pool", "database connection pool exhausted PoolTimeoutError", service="all"),
    make_chunk("payflow", "payflow timeout payments latency high latency"),
    make_chunk("jwks", "jwt signing key rotation unknown kid", service="auth"),
    make_chunk("smtp", "mailrelay smtp 421 throttling", service="notifications"),
    make_chunk("inc", "INC-2026-031 pool size regression", doc_type="incident"),
]


def ids(hits: list) -> list[str]:  # type: ignore[type-arg]
    return [h.chunk.chunk_id for h in hits]


def test_exact_identifiers_are_found() -> None:
    index = BM25Index(CORPUS)
    assert ids(index.search("PoolTimeoutError", k=1)) == ["pool"]
    assert ids(index.search("INC-2026-031", k=1)) == ["inc"]
    assert ids(index.search("got a 421 from the mail server", k=1)) == ["smtp"]


def test_parts_of_compound_words_match() -> None:
    hits = BM25Index(CORPUS).search("timeout", k=5)
    assert set(ids(hits)) == {"pool", "payflow"}  # "timeout" is inside PoolTimeoutError


def test_rare_terms_outweigh_common_terms() -> None:
    index = BM25Index(CORPUS)
    # "pool" is in 2 chunks, "regression" only in 1: the chunk with the rare word wins.
    assert ids(index.search("pool regression", k=1)) == ["inc"]


def test_repeated_terms_help_but_saturate() -> None:
    index = BM25Index(
        [make_chunk("once", "latency spike seen"), make_chunk("many", "latency " * 20)]
    )
    hits = index.search("latency", k=2)
    assert ids(hits) == ["many", "once"]
    assert hits[0].score < 2.5 * hits[1].score  # 20x the occurrences, far less than 20x score


def test_scores_are_positive_and_sorted() -> None:
    hits = BM25Index(CORPUS).search("pool timeout latency", k=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_no_matching_terms_gives_no_hits() -> None:
    index = BM25Index(CORPUS)
    assert index.search("kubernetes", k=5) == []
    assert index.search("the of and", k=5) == []  # only stopwords


def test_filters_apply_before_ranking() -> None:
    index = BM25Index(CORPUS)
    hits = index.search("pool", k=5, filters=MetadataFilter(doc_types=("runbook",)))
    assert ids(hits) == ["pool"]
    hits = index.search("pool", k=5, filters=MetadataFilter(services=("payments",)))
    assert ids(hits) == ["inc"]


def test_k_limits_results_and_must_be_positive() -> None:
    index = BM25Index(CORPUS)
    assert len(index.search("pool timeout latency payments", k=2)) == 2
    with pytest.raises(ValueError, match="k must be at least 1"):
        index.search("pool", k=0)


def test_empty_index() -> None:
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("pool", k=5) == []


def test_b_zero_disables_length_penalty() -> None:
    chunks = [make_chunk("short", "latency"), make_chunk("long", "latency " + "filler " * 50)]
    no_penalty = BM25Index(chunks, BM25Config(b=0.0)).search("latency", k=2)
    assert math.isclose(no_penalty[0].score, no_penalty[1].score)
    with_penalty = BM25Index(chunks).search("latency", k=2)
    assert ids(with_penalty) == ["short", "long"]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    index = BM25Index(CORPUS, BM25Config(k1=1.2, b=0.5))
    path = tmp_path / "bm25.json"
    index.save(path)
    loaded = BM25Index.load(path)

    assert loaded.config == index.config
    assert loaded.chunks == index.chunks
    query = "pool timeout INC-2026-031"
    assert loaded.search(query, k=5) == index.search(query, k=5)


def test_sample_data_exact_terms() -> None:
    index = BM25Index(chunk_documents(load_documents(DATA_DIR)))

    top = index.search("PoolTimeoutError", k=3)
    assert top[0].chunk.doc_id in {"INC-2026-031", "database-connection-pool-exhaustion"}
    assert index.search("INC-2026-052", k=1)[0].chunk.doc_id == "INC-2026-052"
    smtp = index.search("421 4.7.0 Try again later", k=3)
    assert "INC-2026-052" in {h.chunk.doc_id for h in smtp}
    kid = index.search("unknown_kid token error", k=3)
    assert kid[0].chunk.service == "auth"
