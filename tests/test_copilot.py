from app.answer import AnswerDraft, EvidenceDraft
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.query_plan import REFUSAL_MESSAGE, QueryPlan
from app.retrieval.rerank import RerankReply
from app.retrieval.routing import SemanticRouter
from tests.conftest import KnowledgeBase

QUESTION = "why is payments slow with PoolTimeoutError?"


def plan(in_scope: bool = True) -> QueryPlan:
    return QueryPlan(
        in_scope=in_scope,
        service="payments",
        doc_types=[],
        intent="diagnose",
        rewrites=["payments PoolTimeoutError connection pool", "payments db pool exhausted"],
    )


def rerank(verdict: str = "relevant") -> RerankReply:
    return RerankReply.model_validate({"ranking": [1, 2, 3], "verdict": verdict})


ANSWER = AnswerDraft(
    sources_cover_question=True,
    likely_cause="The payments DB pool is exhausted.",
    confidence="high",
    evidence=[EvidenceDraft(claim="Pool waits caused timeouts.", sources=["S1"])],
    next_steps=["Check payments_db_pool_in_use"],
)


def test_answers_with_three_llm_calls(knowledge_base: KnowledgeBase) -> None:
    copilot, llm = knowledge_base.copilot([plan(), rerank(), ANSWER])
    result = copilot.ask(QUESTION)

    answer = result.answer
    assert answer.status == "answered"
    assert answer.likely_cause == "The payments DB pool is exhausted."
    assert answer.sources and answer.sources[0].id == "S1"
    assert [c.step for c in llm.calls] == ["query_plan", "rerank", "answer"]
    assert result.usage.llm_calls == 3 and result.usage.steps == ["query_plan", "rerank", "answer"]
    assert result.retrieval is not None
    assert result.retrieval.queries[0] == QUESTION and len(result.retrieval.queries) == 3
    assert result.latency_ms >= 0
    # The answer prompt contains the sources built from the reranked hits.
    assert "[S1]" in str(llm.calls[2].messages[1].content)


def test_irrelevant_verdict_means_not_enough_information(knowledge_base: KnowledgeBase) -> None:
    # Irrelevant with the plan's filter -> one retry without it -> still irrelevant.
    copilot, llm = knowledge_base.copilot([plan(), rerank("irrelevant"), rerank("irrelevant")])
    result = copilot.ask(QUESTION)

    assert result.answer.status == "not_enough_information"
    assert result.answer.sources == []
    assert [c.step for c in llm.calls] == ["query_plan", "rerank", "rerank"]  # no answer call
    assert result.retrieval is not None
    assert result.retrieval.filter_dropped_reason == "irrelevant"


def test_partial_verdict_still_answers_with_capped_confidence(
    knowledge_base: KnowledgeBase,
) -> None:
    copilot, _ = knowledge_base.copilot([plan(), rerank("partial"), ANSWER])
    assert copilot.ask(QUESTION).answer.confidence == "medium"


def test_answer_step_can_still_say_not_enough_information(knowledge_base: KnowledgeBase) -> None:
    not_covered = ANSWER.model_copy(update={"sources_cover_question": False})
    copilot, llm = knowledge_base.copilot([plan(), rerank("partial"), not_covered])
    result = copilot.ask("the search service is returning 500s")

    assert result.answer.status == "not_enough_information"
    assert len(llm.calls) == 3


def test_refused_by_query_plan(knowledge_base: KnowledgeBase) -> None:
    copilot, llm = knowledge_base.copilot([plan(in_scope=False)])
    result = copilot.ask("what is the capital of France?")

    assert result.answer.status == "refused"
    assert result.answer.message == REFUSAL_MESSAGE
    assert result.retrieval is None
    assert len(llm.calls) == 1


def test_confident_out_of_scope_costs_no_llm_call(knowledge_base: KnowledgeBase) -> None:
    router = SemanticRouter(
        FakeEmbedder(dimensions=512),
        threshold=0.2,
        margin=0.1,
        examples={
            "incident": ("payments latency", "checkout errors", "login failures"),
            "out_of_scope": ("weather today", "write a poem", "bake bread"),
        },
    )
    copilot, llm = knowledge_base.copilot([], router=router)
    result = copilot.ask("weather today")

    assert result.answer.status == "refused"
    assert result.routed.refusal_reason == "router"
    assert llm.calls == [] and result.usage.llm_calls == 0
