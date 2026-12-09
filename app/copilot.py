"""The Phase 2 question-answering flow, steps ① to ⑧ of the RAG design (see PLAN.md):

    ① route + ② query plan      route_and_plan      refuse? -> "refused" (0 or 1 LLM call)
    ③-⑤ retrieve, fuse, rerank  RetrievalPipeline   (1 LLM call: rerank)
    ⑥ verdict "irrelevant"       -> "not_enough_information", no answer call
    ⑦ expand                     build_sources       (no LLM call)
    ⑧ generate                   generate_answer     (1 LLM call: answer)

At most 3 LLM calls per question; a question the router is sure is out of scope costs one
embedding call. `/ask` calls `Copilot.ask`; the evals will call it too. In Phase 3 the
LangGraph agent takes over this flow and adds tools (logs, metrics, deploys).
"""

import logging
import time
from collections.abc import Sequence

from pydantic import BaseModel

from app.answer import (
    Answer,
    ContextConfig,
    build_sources,
    generate_answer,
    not_enough_information,
)
from app.config import Settings
from app.llm import LLM, UsageSummary, UsageTracker, openai_llm
from app.retrieval.chunking import Chunk
from app.retrieval.embeddings import openai_embedder
from app.retrieval.index import KnowledgeIndex
from app.retrieval.pipeline import RetrievalConfig, RetrievalPipeline, RetrievalResult
from app.retrieval.query_plan import REFUSAL_MESSAGE, RoutedQuery, route_and_plan
from app.retrieval.rerank import build_reranker
from app.retrieval.routing import SemanticRouter

logger = logging.getLogger(__name__)


class AskResult(BaseModel):
    """The answer plus everything needed to explain (and evaluate) how it was made."""

    question: str
    answer: Answer
    routed: RoutedQuery
    retrieval: RetrievalResult | None  # None when the question was refused
    usage: UsageSummary
    latency_ms: float


class Copilot:
    def __init__(
        self,
        llm: LLM,
        pipeline: RetrievalPipeline,
        chunks: Sequence[Chunk],
        router: SemanticRouter | None = None,
        rewrites: int = 3,
        context: ContextConfig | None = None,
    ) -> None:
        self._llm = llm
        self._pipeline = pipeline
        self._chunks = list(chunks)  # every chunk in the index, for small-to-big expansion
        self._router = router
        self._rewrites = rewrites
        self._context = context or ContextConfig()

    def ask(self, question: str) -> AskResult:
        started = time.perf_counter()
        usage = UsageTracker()
        routed = route_and_plan(question, self._llm, self._router, self._rewrites, usage)

        retrieval: RetrievalResult | None = None
        if routed.refused:
            answer = Answer(status="refused", message=REFUSAL_MESSAGE)
        else:
            retrieval = self._pipeline.retrieve(question, routed.rewrites, routed.filters, usage)
            if not retrieval.hits or retrieval.verdict == "irrelevant":
                answer = not_enough_information()
            else:
                sources = build_sources(retrieval.hits, self._chunks, self._context)
                answer = generate_answer(question, sources, self._llm, retrieval.verdict, usage)

        result = AskResult(
            question=question,
            answer=answer,
            routed=routed,
            retrieval=retrieval,
            usage=usage.summary(),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        _log(result)
        return result


def _log(result: AskResult) -> None:
    cost = result.usage.cost_usd
    logger.info(
        "ask status=%s verdict=%s sources=%d llm_calls=%d latency_ms=%.1f cost_usd=%s",
        result.answer.status,
        result.retrieval.verdict if result.retrieval else None,
        len(result.answer.sources),
        result.usage.llm_calls,
        result.latency_ms,
        "unknown" if cost is None else f"{cost:.6f}",
        extra={"ask": {"status": result.answer.status, "latency_ms": result.latency_ms}},
    )


def build_copilot(settings: Settings, index: KnowledgeIndex) -> Copilot:
    """The production copilot: OpenAI chat + embeddings over the opened index."""
    embedder = openai_embedder(settings)
    llm = openai_llm(settings)
    router = (
        SemanticRouter(embedder, settings.router_threshold, settings.router_margin)
        if settings.router_enabled
        else None
    )
    pipeline = RetrievalPipeline(
        index.store,
        index.bm25,
        embedder,
        build_reranker(settings, llm),
        RetrievalConfig.from_settings(settings),
    )
    return Copilot(
        llm,
        pipeline,
        index.bm25.chunks,
        router=router,
        rewrites=settings.query_rewrites,
        context=ContextConfig(
            window=settings.answer_context_window, max_words=settings.answer_context_max_words
        ),
    )
