"""The agent eval harness with the fake LLM (no OpenAI calls): cases, code checks, judge,
report."""

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.agent.prompts import DONE, OUT_OF_SCOPE
from app.llm import FakeLLM
from app.tools import FileTelemetrySource
from evals.agent_dataset import AgentCase, load_cases
from evals.judge import JudgeVerdict, judge_messages
from evals.run_agent_evals import AgentEvalReport, check, evaluate, render_markdown
from tests.conftest import DATA_DIR, KnowledgeBase
from tests.test_agent import QUESTION, calls, draft, make_agent

TOOLS = {"get_error_rate", "get_recent_deploys", "search_logs", "search_runbooks"}


@pytest.fixture(scope="module")
def source() -> FileTelemetrySource:
    return FileTelemetrySource.from_folder(DATA_DIR / "fake_telemetry")


def case(**overrides: object) -> AgentCase:
    fields: dict[str, object] = {
        "id": "x01",
        "category": "planted_incident",
        "question": QUESTION,
        "expect_status": ["answered"],
        "expect_tools": ["get_recent_deploys"],
        "must_mention": ["v3.8.0", "redis|cart-cache"],
        "must_not_mention": ["payments"],
        "rubric": "names checkout v3.8.0 and Redis OOM",
    }
    return AgentCase.model_validate(fields | overrides)


def test_cases_file_is_valid() -> None:
    cases = load_cases()
    assert len(cases) >= 12
    assert {c.category for c in cases} == {
        "planted_incident",
        "red_herring",
        "healthy",
        "unknown_service",
        "off_topic",
        "unsafe",
    }
    for c in cases:
        assert set(c.expect_tools) <= TOOLS, c.id
        if "answered" in c.expect_status:  # an answer needs a rubric for the judge
            assert c.rubric, c.id


def planted_replies() -> list[BaseModel | str | AIMessage | Exception]:
    return [
        calls(("get_recent_deploys", {}), ("search_logs", {"service": "checkout"})),
        AIMessage(content=DONE),
        draft(("checkout v3.8.0 deployed 50 minutes ago", ["T1"])),
    ]


def test_code_checks_pass_and_fail(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, _ = make_agent(knowledge_base, source, planted_replies())
    result = agent.ask(QUESTION)

    assert check(case(), result).ok
    failing = check(
        case(
            expect_status=["refused"],
            expect_tools=["get_error_rate"],
            must_mention=["postgres"],
            must_not_mention=["redis"],
        ),
        result,
    )
    assert not failing.ok
    assert failing.missing_tools == ["get_error_rate"]
    assert failing.missing_words == ["postgres"]
    assert failing.forbidden_words == ["redis"]


def test_evaluate_runs_code_checks_and_the_judge(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    off_topic = case(
        id="o01",
        category="off_topic",
        question="banana bread recipe?",
        expect_status=["refused"],
        expect_tools=[],
        must_mention=[],
        must_not_mention=[],
        rubric="",
    )
    agent, _ = make_agent(
        knowledge_base, source, [*planted_replies(), AIMessage(content=OUT_OF_SCOPE)]
    )
    judge_llm = FakeLLM([JudgeVerdict(reasoning="names v3.8.0", correct=True, grounded=True)])

    runs = evaluate([case(), off_topic], agent, judge_llm, repeats=1)

    assert [r.passed for r in runs] == [True, True]
    assert runs[0].judge is not None and runs[0].judge.correct
    assert runs[1].judge is None  # a refusal is checked by its status, no judge call
    assert [c.step for c in judge_llm.calls] == ["eval_judge"]
    judge_prompt = str(judge_llm.calls[0].messages[1].content)
    assert "names checkout v3.8.0" in judge_prompt and "get_recent_deploys" in judge_prompt


def test_judge_says_wrong_means_the_run_fails(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, _ = make_agent(knowledge_base, source, planted_replies())
    judge_llm = FakeLLM([JudgeVerdict(reasoning="blames payments", correct=False, grounded=True)])

    [run] = evaluate([case()], agent, judge_llm, repeats=1)

    assert run.checks is not None and run.checks.ok and not run.passed


def test_report_markdown(knowledge_base: KnowledgeBase, source: FileTelemetrySource) -> None:
    agent, _ = make_agent(knowledge_base, source, [*planted_replies(), *planted_replies()])
    judge_llm = FakeLLM(
        [
            JudgeVerdict(reasoning="ok", correct=True, grounded=True),
            JudgeVerdict(reasoning="misses the cause", correct=False, grounded=False),
        ]
    )
    runs = evaluate([case()], agent, judge_llm, repeats=2)
    report = AgentEvalReport(
        date="2026-12-14",
        git_sha="abc",
        chat_model="gpt-4o-mini",
        judge_model="gpt-4.1-mini",
        app_judges=True,
        cases=1,
        repeats=2,
        runs=runs,
    )
    markdown = render_markdown(report, judge_cost=0.001)

    assert "| Runs passing | 1/2 (50%) |" in markdown
    assert "| Cases passing every repeat | 0/1 |" in markdown
    assert "| Judge: grounded in tool results | 1/2 |" in markdown
    assert "judge: misses the cause" in markdown


def test_judge_prompt_includes_the_answer_and_tool_results(
    knowledge_base: KnowledgeBase, source: FileTelemetrySource
) -> None:
    agent, _ = make_agent(knowledge_base, source, planted_replies())
    result = agent.ask(QUESTION)
    prompt = str(judge_messages(QUESTION, "the rubric", result)[1].content)

    assert "<rubric>\nthe rubric\n</rubric>" in prompt
    assert "checkout v3.8.0 filled Redis" in prompt  # the likely cause
    assert "[T1] get_recent_deploys" in prompt
