import pytest

from app.config import Settings
from app.llm import FakeLLM, UsageTracker
from app.retrieval.chunking import Chunk
from app.retrieval.fusion import FusedHit
from app.retrieval.rerank import (
    LLMReranker,
    NoopReranker,
    RerankReply,
    build_reranker,
    repair_ranking,
)


def hit(name: str, content: str = "some text") -> FusedHit:
    chunk = Chunk(
        chunk_id=name,
        doc_id=f"doc-{name}",
        source=f"runbooks/{name}.md",
        title=name,
        section="Diagnosis",
        heading_path=f"{name} > Diagnosis",
        chunk_index=0,
        part=1,
        service="payments",
        doc_type="runbook",
        tags=(),
        content=content,
        text=content,
    )
    return FusedHit(chunk=chunk, score=0.1, ranks=(1,))


CANDIDATES = [hit("a"), hit("b"), hit("c"), hit("d")]


def names(hits: list[FusedHit]) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


@pytest.mark.parametrize(
    ("ranking", "expected"),
    [
        ([3, 1, 4, 2], [2, 0, 3, 1]),  # clean ranking, 1-based -> 0-based
        ([3, 3, 1], [2, 0, 1, 3]),  # repeated id dropped, missing ones appended in order
        ([9, 0, -1, 2], [1, 0, 2, 3]),  # ids that do not exist are dropped
        ([], [0, 1, 2, 3]),  # nothing usable: keep the fused order
    ],
)
def test_repair_ranking(ranking: list[int], expected: list[int]) -> None:
    assert repair_ranking(ranking, 4) == expected


def test_llm_reranker_reorders_and_keeps_top_n() -> None:
    llm = FakeLLM([RerankReply(ranking=[3, 1, 4, 2], verdict="relevant")])
    tracker = UsageTracker()

    result = LLMReranker(llm).rerank("why slow?", CANDIDATES, top_n=2, usage=tracker)

    assert names(result.hits) == ["c", "a"]
    assert result.verdict == "relevant"
    assert [c.step for c in tracker.calls] == ["rerank"]


def test_llm_reranker_prompt_numbers_and_shortens_passages() -> None:
    llm = FakeLLM([RerankReply(ranking=[1, 2], verdict="partial")])
    long = hit("long", " ".join(f"w{i}" for i in range(50)))

    LLMReranker(llm, max_words=10).rerank("q?", [hit("a", "short text"), long], top_n=5)

    prompt = str(llm.calls[0].messages[1].content)
    assert "<question>\nq?\n</question>" in prompt
    assert "[1] (runbook, service: payments) a > Diagnosis\nshort text" in prompt
    assert "[2] (runbook, service: payments) long > Diagnosis\nw0 w1" in prompt
    assert "w9 ..." in prompt and "w10" not in prompt


def test_llm_reranker_with_no_candidates_makes_no_call() -> None:
    llm = FakeLLM([])
    result = LLMReranker(llm).rerank("q?", [], top_n=5)
    assert result.hits == [] and result.verdict == "irrelevant"
    assert llm.calls == []


def test_noop_reranker_keeps_order_and_gives_no_verdict() -> None:
    result = NoopReranker().rerank("q?", CANDIDATES, top_n=3)
    assert names(result.hits) == ["a", "b", "c"]
    assert result.verdict is None


def test_build_reranker_follows_settings() -> None:
    llm = FakeLLM([])
    assert isinstance(build_reranker(Settings(_env_file=None), llm), LLMReranker)
    off = Settings(_env_file=None, reranker_enabled=False)
    assert isinstance(build_reranker(off, llm), NoopReranker)
