import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.llm import FakeLLM
from app.retrieval.documents import load_documents
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.fusion import FusedHit
from app.retrieval.pipeline import RetrievalConfig
from app.retrieval.query_plan import RoutedQuery
from app.retrieval.rerank import RerankReply
from app.retrieval.routing import ROUTE_EXAMPLES, SemanticRouter
from evals.dataset import EvalQuestion, load_questions
from evals.metrics import (
    hit_at_k,
    mean,
    percentile,
    ranked_docs,
    recall_at_k,
    reciprocal_rank,
)
from evals.run_evals import (
    CONFIGS,
    EvalReport,
    evaluate_end_to_end,
    evaluate_retrieval,
    evaluate_router,
    render_markdown,
)
from tests.conftest import DATA_DIR, KnowledgeBase
from tests.test_copilot import ANSWER, plan

QUESTIONS = load_questions()

# --- metrics ---------------------------------------------------------------------------------


def test_ranked_docs_keeps_each_document_once_at_its_best_rank(
    knowledge_base: KnowledgeBase,
) -> None:
    def chunk_of(doc_id: str, index: int) -> FusedHit:
        chunk = next(
            c for c in knowledge_base.chunks if c.doc_id == doc_id and c.chunk_index == index
        )
        return FusedHit(chunk=chunk, score=1.0, ranks=(1,))

    hits = [chunk_of("INC-2026-031", 0), chunk_of("bad-deploy-rollback", 0)]
    hits.insert(1, chunk_of("INC-2026-031", 1))
    assert ranked_docs(hits) == ["INC-2026-031", "bad-deploy-rollback"]


def test_retrieval_metrics() -> None:
    docs = ["a", "b", "c"]
    assert hit_at_k(docs, {"b", "x"}, 5) == 1.0
    assert hit_at_k(docs, {"c"}, 2) == 0.0  # c is ranked 3rd
    assert recall_at_k(docs, {"b", "x"}, 5) == 0.5
    assert reciprocal_rank(docs, {"b", "c"}) == 0.5
    assert reciprocal_rank(docs, {"x"}) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(docs, set(), 5)


def test_mean_and_percentile() -> None:
    assert mean([]) == 0.0 and mean([1.0, 3.0]) == 2.0
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0
    assert percentile([], 95) == 0.0


# --- dataset ---------------------------------------------------------------------------------


def test_every_category_is_covered() -> None:
    categories = [q.category for q in QUESTIONS]
    assert categories.count("answer") >= 15
    assert categories.count("not_covered") >= 2 and categories.count("out_of_scope") >= 3


def test_relevant_docs_exist() -> None:
    doc_ids = {d.doc_id for d in load_documents(DATA_DIR)}
    for q in QUESTIONS:
        assert set(q.relevant_docs) <= doc_ids, q.id


def test_questions_are_not_router_examples() -> None:
    examples = {e.lower() for texts in ROUTE_EXAMPLES.values() for e in texts}
    assert not [q.id for q in QUESTIONS if q.question.lower() in examples]


def test_only_answer_questions_have_relevant_docs() -> None:
    with pytest.raises(ValidationError, match="relevant_docs"):
        EvalQuestion(id="x", category="answer", question="q", relevant_docs=[])
    with pytest.raises(ValidationError, match="relevant_docs"):
        EvalQuestion(id="x", category="out_of_scope", question="q", relevant_docs=["a"])


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = json.dumps({"id": "a", "category": "out_of_scope", "question": "q", "relevant_docs": []})
    path = tmp_path / "questions.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)


# --- runners (fake LLM + fake embedder) ------------------------------------------------------

ANSWERABLE = EvalQuestion(
    id="a1",
    category="answer",
    question="PoolTimeoutError in payments",
    relevant_docs=["database-connection-pool-exhaustion", "INC-2026-031"],
)
OUT_OF_SCOPE = EvalQuestion(
    id="o1", category="out_of_scope", question="weather today", relevant_docs=[]
)


def test_evaluate_router() -> None:
    router = SemanticRouter(
        FakeEmbedder(dimensions=512),
        threshold=0.2,
        margin=0.1,
        examples={
            "incident": ("payments latency", "PoolTimeoutError errors", "checkout errors"),
            "out_of_scope": ("weather today", "write a poem", "bake bread"),
        },
    )
    report = evaluate_router([ANSWERABLE, OUT_OF_SCOPE], router)
    assert (report.correct, report.wrong, report.unsure) == (2, 0, 0)


def test_evaluate_retrieval_runs_every_config(knowledge_base: KnowledgeBase) -> None:
    routed = RoutedQuery(
        question=ANSWERABLE.question,
        decision=None,
        plan=None,
        refused=False,
        rewrites=["payments database connection pool exhausted"],
    )
    relevant = RerankReply(ranking=[], verdict="relevant")
    llm = FakeLLM([relevant, relevant])  # the "+ rerank" and "+ filter retry" configs
    reports = evaluate_retrieval(
        [ANSWERABLE],
        {ANSWERABLE.id: routed},
        knowledge_base.store,
        knowledge_base.bm25,
        knowledge_base.embedder,
        llm,
        RetrievalConfig(),
    )

    assert [r.name for r in reports] == [c.name for c in CONFIGS]
    assert [c.step for c in llm.calls] == ["rerank", "rerank"]
    dense, with_bm25 = reports[0], reports[1]
    assert 0 <= dense.hit_at_5 <= 1 and 0 <= dense.mrr <= 1
    # BM25 matches the exact error name (the fake embedder is too crude to rely on).
    assert with_bm25.hit_at_5 == 1.0 and 0 < with_bm25.recall_at_5 <= 1 and with_bm25.mrr > 0
    assert dense.cost_usd == 0.0  # no LLM call
    assert reports[-1].cost_usd is None  # the fake model has no price
    assert len(dense.rows[0].docs) <= 5


def test_evaluate_end_to_end(knowledge_base: KnowledgeBase) -> None:
    copilot, _ = knowledge_base.copilot(
        [plan(), RerankReply(ranking=[], verdict="relevant"), ANSWER, TimeoutError("down")]
    )
    report = evaluate_end_to_end([ANSWERABLE, OUT_OF_SCOPE], copilot)

    answered, failed = report.rows
    assert answered.status == "answered" and answered.ok
    assert answered.citations == 1 and answered.dropped_citations == 0
    assert isinstance(answered.cites_relevant, bool)
    assert failed.status == "error" and not failed.ok  # the plan call raised
    assert report.status_accuracy == 0.5
    assert report.status_accuracy_by_category == {"answer": 1.0, "out_of_scope": 0.0}
    assert report.citation_validity == 1.0


def test_render_markdown(knowledge_base: KnowledgeBase) -> None:
    copilot, _ = knowledge_base.copilot([plan(in_scope=False)])
    router = evaluate_router([OUT_OF_SCOPE], SemanticRouter(FakeEmbedder(), 0.2, 0.1))
    report = EvalReport(
        date="2026-12-09",
        git_sha="abc123",
        chat_model="fake-chat",
        embedding_model="fake-embedding",
        questions={"out_of_scope": 1},
        router=router,
        retrieval=[],
        end_to_end=evaluate_end_to_end([OUT_OF_SCOPE], copilot),
    )
    markdown = render_markdown(report)
    assert "# Eval results 2026-12-09" in markdown
    assert "| Right outcome (answered / no answer / refused) | 100% |" in markdown
