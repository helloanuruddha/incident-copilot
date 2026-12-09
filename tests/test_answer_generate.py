import logging

import pytest

from app.answer import (
    AnswerDraft,
    EvidenceDraft,
    Source,
    check_answer,
    generate_answer,
)
from app.answer.generate import answer_messages
from app.llm import FakeLLM, LLMError, UsageTracker


def source(number: int, text: str = "Pool size was lowered to 10.") -> Source:
    return Source(
        id=f"S{number}",
        doc_id=f"doc-{number}",
        title=f"Doc {number}",
        doc_type="runbook",
        service="payments",
        path=f"runbooks/doc-{number}.md",
        rank=number,
        sections=["Diagnosis"],
        chunk_ids=[f"c{number}"],
        hit_chunk_ids=[f"c{number}"],
        text=text,
    )


SOURCES = [source(1), source(2)]


def draft(**changes: object) -> AnswerDraft:
    values: dict[str, object] = {
        "sources_cover_question": True,
        "likely_cause": "The DB connection pool is too small after the deploy [S1].",
        "confidence": "high",
        "evidence": [
            EvidenceDraft(claim="Pool size was lowered to 10.", sources=["S1"]),
            EvidenceDraft(claim="Latency rose right after the deploy.", sources=["S1", "S2"]),
        ],
        "next_steps": ["Check payments_db_pool_in_use [S2]", "Roll back the deploy"],
    }
    return AnswerDraft.model_validate({**values, **changes})


def test_valid_answer_is_kept_and_sources_come_from_retrieval() -> None:
    answer = check_answer(draft(), SOURCES, "relevant")

    assert answer.status == "answered"
    assert answer.likely_cause == "The DB connection pool is too small after the deploy [S1]."
    assert answer.confidence == "high"
    assert [e.sources for e in answer.evidence] == [["S1"], ["S1", "S2"]]
    assert answer.next_steps == ["Check payments_db_pool_in_use [S2]", "Roll back the deploy"]
    assert answer.sources == SOURCES
    assert answer.dropped_citations == []


def test_invalid_citations_are_dropped_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    bad = draft(
        evidence=[
            EvidenceDraft(claim="Real fact.", sources=["[S1]", "s2", "S1", "S7"]),
            EvidenceDraft(claim="Made-up fact.", sources=["S9"]),  # nothing valid left
        ]
    )
    with caplog.at_level(logging.WARNING):
        answer = check_answer(bad, SOURCES, "relevant")

    assert [(e.claim, e.sources) for e in answer.evidence] == [("Real fact.", ["S1", "S2"])]
    assert answer.dropped_citations == ["S7", "S9"]
    assert "S7, S9" in caplog.text


def test_inline_markers_keep_only_valid_ids() -> None:
    answer = check_answer(
        draft(
            likely_cause="Pool exhausted [S1, S8].",
            next_steps=["Roll back [S9]", "[S3]", "Check pool metrics [S2; S2]"],
        ),
        SOURCES,
        "relevant",
    )
    assert answer.likely_cause == "Pool exhausted [S1]."
    assert answer.next_steps == ["Roll back", "Check pool metrics [S2]"]  # empty step removed
    assert answer.dropped_citations == ["S8", "S9", "S3"]


def test_partial_verdict_caps_confidence_at_medium() -> None:
    assert check_answer(draft(confidence="high"), SOURCES, "partial").confidence == "medium"
    assert check_answer(draft(confidence="low"), SOURCES, "partial").confidence == "low"
    assert check_answer(draft(confidence="high"), SOURCES, None).confidence == "high"


def test_sources_that_do_not_cover_the_question_mean_not_enough_information() -> None:
    # e.g. "search service 500s": a checkout 5xx runbook matched, but it is about checkout.
    answer = check_answer(draft(sources_cover_question=False), SOURCES, "partial")
    assert answer.status == "not_enough_information"
    assert answer.likely_cause is None and answer.sources == []


def test_no_cited_evidence_means_low_confidence() -> None:
    answer = check_answer(draft(evidence=[]), SOURCES, "relevant")
    assert answer.confidence == "low"


def test_generate_makes_one_llm_call_with_the_sources() -> None:
    llm = FakeLLM([draft()])
    usage = UsageTracker()
    answer = generate_answer("why is payments slow?", SOURCES, llm, "relevant", usage)

    assert answer.status == "answered"
    [call] = llm.calls
    assert call.step == "answer" and call.schema is AnswerDraft
    prompt = str(call.messages[1].content)
    assert "<question>\nwhy is payments slow?\n</question>" in prompt
    assert "[S1] Doc 1 (runbook, service: payments)\nPool size was lowered to 10." in prompt
    assert [c.step for c in usage.calls] == ["answer"]


def test_no_sources_means_not_enough_information_without_llm_call() -> None:
    llm = FakeLLM([])
    answer = generate_answer("why is payments slow?", [], llm)
    assert answer.status == "not_enough_information"
    assert answer.message and answer.likely_cause is None
    assert llm.calls == []


def test_partial_verdict_is_mentioned_in_the_prompt() -> None:
    partial = str(answer_messages("q", SOURCES, "partial")[0].content)
    relevant = str(answer_messages("q", SOURCES, "relevant")[0].content)
    assert "only partly cover" in partial
    assert "only partly cover" not in relevant


def test_llm_errors_propagate() -> None:
    with pytest.raises(LLMError, match="answer"):
        generate_answer("q", SOURCES, FakeLLM([TimeoutError("slow")]))
