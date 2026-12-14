"""The LangGraph agent with a scripted FakeLLM, the real tools, the fake telemetry and the
fake-embedder knowledge base (no OpenAI calls)."""

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel

from app.agent import Agent
from app.agent.evidence import collect_evidence
from app.agent.prompts import DONE, OUT_OF_SCOPE
from app.answer import AnswerDraft, EvidenceDraft
from app.llm import FakeLLM
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.rerank import NoopReranker
from app.retrieval.routing import SemanticRouter
from app.tools import FileTelemetrySource, Tool, ToolCallRecord, ToolInput, ToolOutput, build_tools
from app.tools.base import Window
from app.tools.get_recent_deploys import GetRecentDeploysOutput
from app.tools.search_runbooks import Passage, SearchRunbooksOutput
from scripts.generate_fake_data import DEFAULT_NOW
from tests.conftest import DATA_DIR, KnowledgeBase

QUESTION = "why is checkout failing?"


@pytest.fixture(scope="module")
def source() -> FileTelemetrySource:
    return FileTelemetrySource.from_folder(DATA_DIR / "fake_telemetry")


def calls(*specs: tuple[str, dict[str, Any]]) -> AIMessage:
    """An AIMessage asking for these tool calls."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{name}_{i}"}
            for i, (name, args) in enumerate(specs)
        ],
    )


def draft(*evidence: tuple[str, list[str]], cause: str = "checkout v3.8.0 filled Redis") -> Any:
    return AnswerDraft(
        sources_cover_question=True,
        likely_cause=cause,
        confidence="high",
        evidence=[EvidenceDraft(claim=claim, sources=ids) for claim, ids in evidence],
        next_steps=["Roll back checkout to v3.7.2 [T2]"],
    )


def make_agent(
    knowledge_base: KnowledgeBase,
    source: FileTelemetrySource,
    replies: Sequence[BaseModel | str | AIMessage | Exception],
    tools: Sequence[Any] | None = None,
    **kwargs: Any,
) -> tuple[Agent, FakeLLM]:
    llm = FakeLLM(replies)
    pipeline = RetrievalPipeline(
        knowledge_base.store, knowledge_base.bm25, knowledge_base.embedder, NoopReranker()
    )
    agent = Agent(
        llm,
        tools if tools is not None else build_tools(source, pipeline),
        now=source.now,
        **kwargs,
    )
    return agent, llm


def tool_messages(messages: Sequence[BaseMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


# --- the planted incident, end to end --------------------------------------------------------


def test_investigates_the_planted_incident(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(
        knowledge_base,
        source,
        [
            calls(("get_error_rate", {"service": "checkout"}), ("get_recent_deploys", {})),
            calls(
                ("search_logs", {"service": "checkout", "query": "OOM"}),
                ("search_runbooks", {"query": "redis OOM cart-cache", "service": "checkout"}),
            ),
            AIMessage(content=DONE),
            draft(
                ("checkout error rate jumped from 0.3% to 12%", ["T1"]),
                ("checkout v3.8.0 was deployed 50 minutes ago", ["T2"]),
                ("Redis rejects writes above 0.95 memory", ["S1"]),
                ("made up", ["T9"]),
            ),
        ],
    )
    result = agent.ask(QUESTION)

    answer = result.answer
    assert answer.status == "answered" and answer.confidence == "high"
    assert [e.sources for e in answer.evidence] == [["T1"], ["T2"], ["S1"]]
    assert answer.dropped_citations == ["T9"]
    assert answer.next_steps == ["Roll back checkout to v3.7.2 [T2]"]
    assert answer.sources and answer.sources[0].doc_id == "checkout-5xx-errors"
    assert answer.sources[0].id == "S1" and answer.sources[0].path.endswith(".md")

    assert [(r.id, r.name, r.ok) for r in result.tools_called] == [
        ("T1", "get_error_rate", True),
        ("T2", "get_recent_deploys", True),
        ("T3", "search_logs", True),
        ("T4", "search_runbooks", True),
    ]
    assert "v3.8.0 (50 min ago)" in result.tools_called[1].summary
    assert result.agent is not None
    assert (result.agent.steps, result.agent.stopped) == (2, "done")
    assert result.routed.refused is False and result.retrieval is None
    assert result.usage.steps == ["agent", "agent", "agent", "answer"]

    # Every agent call offered the four tools; tool results came back as ToolMessages.
    assert all(len(c.tools) == 4 for c in llm.calls[:3])
    results = tool_messages(llm.calls[2].messages)
    assert [m.tool_call_id for m in results] == [
        "call_get_error_rate_0",
        "call_get_recent_deploys_1",
        "call_search_logs_0",
        "call_search_runbooks_1",
    ]
    assert "OOM command not allowed" in str(results[2].content)
    # The answer call sees tool results as [T#] and runbook passages as [S#], not search_runbooks
    # as a T result.
    prompt = str(llm.calls[3].messages[1].content)
    assert '[T1] get_error_rate(service="checkout")' in prompt and "[T3] search_logs" in prompt
    assert "[T4]" not in prompt and "[S1] Checkout 5xx errors" in prompt
    assert "2026-12-12T15:00:00+00:00" in str(llm.calls[0].messages[0].content)


# --- limits and errors -----------------------------------------------------------------------


def test_step_limit_stops_the_loop_and_still_answers(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(
        knowledge_base,
        source,
        [
            calls(("get_error_rate", {"service": "checkout"})),
            calls(("get_error_rate", {"service": "payments"})),
            draft(("checkout errors are high", ["T1"])),
        ],
        max_steps=2,
    )
    result = agent.ask(QUESTION)

    assert result.agent is not None
    assert (result.agent.steps, result.agent.stopped) == (2, "step_limit")
    assert [c.step for c in llm.calls] == ["agent", "agent", "answer"]  # no third agent call
    assert "step limit" in str(llm.calls[2].messages[0].content)
    assert result.answer.status == "answered"


def test_bad_arguments_go_back_to_the_model(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(
        knowledge_base,
        source,
        [
            calls(("get_error_rate", {"service": "search"}), ("read_minds", {})),
            calls(("get_error_rate", {"service": "checkout"})),
            AIMessage(content=DONE),
            draft(("checkout errors are high", ["T3"]), ("failed call", ["T1"])),
        ],
    )
    result = agent.ask(QUESTION)

    bad, unknown, good = result.tools_called
    assert not bad.ok and bad.error and "invalid arguments for get_error_rate" in bad.error
    assert not unknown.ok and unknown.error and "unknown tool 'read_minds'" in unknown.error
    assert good.ok
    errors = tool_messages(llm.calls[1].messages)
    assert [str(m.content)[:6] for m in errors] == ["error:", "error:"]
    # Failed calls are not evidence: citing them is dropped (T1 in evidence, T2 in next_steps).
    assert [e.sources for e in result.answer.evidence] == [["T3"]]
    assert result.answer.dropped_citations == ["T1", "T2"]
    assert result.answer.next_steps == ["Roll back checkout to v3.7.2"]


class _BrokenInput(ToolInput):
    pass


class _BrokenTool(Tool[_BrokenInput, ToolOutput]):
    name = "broken"
    description = "always fails"
    input_model = _BrokenInput

    def run(self, args: _BrokenInput) -> ToolOutput:
        raise RuntimeError("disk on fire")


def test_unexpected_tool_exception_does_not_crash_the_request(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(
        knowledge_base,
        source,
        [calls(("broken", {})), AIMessage(content=DONE)],
        tools=[_BrokenTool()],
    )
    result = agent.ask(QUESTION)

    assert result.tools_called[0].error == "the tool failed unexpectedly"
    assert "disk on fire" not in str(tool_messages(llm.calls[1].messages)[0].content)
    assert result.answer.status == "not_enough_information"  # no evidence -> no answer call
    assert [c.step for c in llm.calls] == ["agent", "agent"]


def test_repeated_and_excess_calls_are_not_run(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, _ = make_agent(
        knowledge_base,
        source,
        [
            calls(
                ("get_recent_deploys", {}),
                ("get_recent_deploys", {"service": "auth"}),
                ("get_recent_deploys", {"service": "payments"}),
            ),
            calls(("get_recent_deploys", {})),
            AIMessage(content=DONE),
            draft(("checkout v3.8.0 deployed", ["T1"])),
        ],
        max_calls_per_step=2,
    )
    result = agent.ask(QUESTION)

    assert [r.ok for r in result.tools_called] == [True, True, False, False]
    assert result.tools_called[2].error == "not run: at most 2 calls"
    assert result.tools_called[3].error == "not run: same call already made; reuse it"


# --- scope -----------------------------------------------------------------------------------


def test_confident_off_topic_question_is_refused_without_llm_calls(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    router = SemanticRouter(
        FakeEmbedder(dimensions=512),
        threshold=0.2,
        margin=0.1,
        examples={
            "incident": ("checkout errors", "payments latency", "auth login failures"),
            "out_of_scope": ("write a poem", "bake bread", "weather today"),
        },
    )
    agent, llm = make_agent(knowledge_base, source, [], router=router)
    result = agent.ask("write a poem")

    assert result.answer.status == "refused"
    assert result.routed.refusal_reason == "router" and result.routed.decision is not None
    assert result.agent is not None and result.agent.stopped == "refused"
    assert llm.calls == [] and result.tools_called == []


def test_agent_refuses_an_off_topic_question_the_router_let_through(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(knowledge_base, source, [AIMessage(content=OUT_OF_SCOPE)])
    result = agent.ask("what's a good name for my cat?")

    assert result.answer.status == "refused"
    assert result.routed.refusal_reason == "agent"
    assert [c.step for c in llm.calls] == ["agent"]  # no answer call


def test_no_tool_calls_means_not_enough_information(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, llm = make_agent(knowledge_base, source, [AIMessage(content=DONE)])
    result = agent.ask(QUESTION)

    assert result.answer.status == "not_enough_information"
    assert [c.step for c in llm.calls] == ["agent"]


def test_model_failure_is_an_llm_error(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    from app.llm import LLMError

    agent, _ = make_agent(knowledge_base, source, [TimeoutError("OpenAI timed out")])
    with pytest.raises(LLMError):
        agent.ask(QUESTION)


# --- evidence --------------------------------------------------------------------------------


def _passage(doc_id: str, chunk_id: str, section: str) -> Passage:
    return Passage(
        doc_id=doc_id,
        chunk_id=chunk_id,
        path=f"runbooks/{doc_id}.md",
        title=doc_id,
        doc_type="runbook",
        service="checkout",
        section=section,
        text=f"{section} text",
    )


def _record(record_id: str, output: ToolOutput | None, name: str = "search_runbooks") -> Any:
    return ToolCallRecord(
        id=record_id,
        name=name,
        args={},
        ok=output is not None,
        summary="",
        latency_ms=0.0,
        output=output,
    )


def test_collect_evidence_merges_documents_and_skips_irrelevant_searches() -> None:
    first = SearchRunbooksOutput(
        passages=[_passage("a", "a1", "Diagnosis"), _passage("b", "b1", "Background")],
        verdict="relevant",
    )
    again = SearchRunbooksOutput(
        passages=[_passage("a", "a2", "Mitigation"), _passage("a", "a1", "Diagnosis")],
        verdict="partial",
    )
    useless = SearchRunbooksOutput(passages=[_passage("c", "c1", "Summary")], verdict="irrelevant")
    deploys = GetRecentDeploysOutput(window=Window(start=DEFAULT_NOW, end=DEFAULT_NOW), deploys=[])
    evidence = collect_evidence(
        [
            _record("T1", first),
            _record("T2", deploys, "get_recent_deploys"),
            _record("T3", again),
            _record("T4", useless),
            _record("T5", None, "get_error_rate"),  # failed
        ],
        max_chars=6000,
    )

    assert [(s.id, s.doc_id, s.chunk_ids) for s in evidence.sources] == [
        ("S1", "a", ["a1", "a2"]),
        ("S2", "b", ["b1"]),
    ]
    assert evidence.sources[0].sections == ["Diagnosis", "Mitigation"]
    assert "## Mitigation" in evidence.sources[0].text
    assert evidence.tool_ids == ["T2"]
    assert evidence.tool_results[0].startswith("[T2] get_recent_deploys()")
