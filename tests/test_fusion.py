import math

import pytest

from app.retrieval.chunking import Chunk
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.store import Hit


def chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        source=f"runbooks/{chunk_id}.md",
        title=chunk_id,
        section="S",
        heading_path=f"{chunk_id} > S",
        chunk_index=0,
        part=1,
        service="payments",
        doc_type="runbook",
        tags=(),
        content=chunk_id,
        text=chunk_id,
    )


def hits(*chunk_ids: str, scores: list[float] | None = None) -> list[Hit]:
    scores = scores or [1.0 - i * 0.1 for i in range(len(chunk_ids))]
    return [Hit(chunk=chunk(c), score=s) for c, s in zip(chunk_ids, scores, strict=True)]


def ids(fused: list) -> list[str]:  # type: ignore[type-arg]
    return [f.chunk.chunk_id for f in fused]


def test_scores_follow_the_rrf_formula() -> None:
    fused = reciprocal_rank_fusion([hits("a", "b"), hits("b", "c")], k=60)
    by_id = {f.chunk.chunk_id: f for f in fused}

    assert math.isclose(by_id["a"].score, 1 / 61)
    assert math.isclose(by_id["b"].score, 1 / 62 + 1 / 61)
    assert math.isclose(by_id["c"].score, 1 / 62)
    assert ids(fused) == ["b", "a", "c"]


def test_chunk_in_many_lists_beats_single_first_place() -> None:
    # "x" is first in one list only; "y" is second in three lists.
    lists = [hits("x", "y"), hits("z", "y"), hits("w", "y")]
    assert ids(reciprocal_rank_fusion(lists))[0] == "y"


def test_original_scores_are_ignored() -> None:
    # BM25 scores (big) and cosine scores (small) are not comparable; only ranks matter.
    bm25 = hits("a", "b", scores=[12.0, 11.0])
    dense = hits("b", "a", scores=[0.9, 0.2])
    fused = reciprocal_rank_fusion([bm25, dense])
    assert math.isclose(fused[0].score, fused[1].score)


def test_ranks_are_recorded_per_list() -> None:
    fused = reciprocal_rank_fusion([hits("a", "b"), hits("c", "a")])
    by_id = {f.chunk.chunk_id: f for f in fused}

    assert by_id["a"].ranks == (1, 2)
    assert by_id["b"].ranks == (2, None)
    assert by_id["c"].ranks == (None, 1)


def test_ties_are_broken_by_best_rank_then_id() -> None:
    fused = reciprocal_rank_fusion([hits("b", "a"), hits("a", "b")])
    assert ids(fused) == ["a", "b"]  # same score, same best rank -> by id


def test_weights_change_the_order() -> None:
    lists = [hits("dense"), hits("keyword")]
    assert ids(reciprocal_rank_fusion(lists, weights=[1.0, 2.0]))[0] == "keyword"
    assert ids(reciprocal_rank_fusion(lists, weights=[2.0, 1.0]))[0] == "dense"


def test_duplicates_inside_one_list_count_once() -> None:
    fused = reciprocal_rank_fusion([hits("a", "a", "b")])
    by_id = {f.chunk.chunk_id: f for f in fused}
    assert math.isclose(by_id["a"].score, 1 / 61)
    assert by_id["b"].ranks == (2,)


def test_limit_and_empty_input() -> None:
    assert len(reciprocal_rank_fusion([hits("a", "b", "c")], limit=2)) == 2
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k": 0}, "k must be at least 1"),
        ({"weights": [1.0]}, "2 result lists but 1 weights"),
        ({"limit": 0}, "limit must be at least 1"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        reciprocal_rank_fusion([hits("a"), hits("b")], **kwargs)  # type: ignore[arg-type]
