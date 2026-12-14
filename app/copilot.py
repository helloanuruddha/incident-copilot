"""The Phase 2 question-answering flow, steps ① to ⑧ of the RAG design (see PLAN.md):

    ① route + ② query plan      route_and_plan      refuse? -> "refused" (0 or 1 LLM call;
                                                    guardrails first: no call at all)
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
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from app.answer import (
    Answer,
    ContextConfig,
    build_sources,
    generate_answer,
    not_enough_information,
)
from app.config import Settings
from app.guardrails import GUARDRAIL_MESSAGE, GuardrailReport, redact_answer
from app.llm import LLM, UsageSummary, UsageTracker, openai_llm
from app.observability.tracing import ensure_trace
from app.retrieval.chunking import Chunk
from app.retrieval.embeddings import openai_embedder
from app.retrieval.index import KnowledgeIndex
from app.retrieval.pipeline import RetrievalConfig, RetrievalPipeline, RetrievalResult
from app.retrieval.query_plan import REFUSAL_MESSAGE, RoutedQuery, route_and_plan
from app.retrieval.rerank import build_reranker
from app.retrieval.routing import SemanticRouter
from app.tools.base import ToolCallRecord

logger = logging.getLogger(__name__)


StopReason = Literal["done", "step_limit", "refused"]


class AgentRunInfo(BaseModel):
    """How an agent run went (absent for the Phase 2 pipeline)."""

    steps: int  # rounds of tool calls
    stopped: StopReason  # done: the model stopped calling tools; step_limit: we stopped it


class AskResult(BaseModel):
    """The answer plus everything needed to explain (and evaluate) how it was made."""

    question: str
    trace_id: str  # the request's trace id: every log line of this question carries it
    answer: Answer
    routed: RoutedQuery
    retrieval: RetrievalResult | None  # Phase 2 pipeline only; None when refused or agent
    tools_called: list[ToolCallRecord] = Field(default_factory=list)  # agent only
    agent: AgentRunInfo | None = None  # agent only
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    usage: UsageSummary
    latency_ms: float


class Assistant(Protocol):
    """What `/ask` needs: the Phase 2 `Copilot` or the agent."""

    def ask(self, question: str) -> AskResult: ...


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
        with ensure_trace() as trace_id:
            return self._ask(question, trace_id)

    def _ask(self, question: str, trace_id: str) -> AskResult:
        started = time.perf_counter()
        usage = UsageTracker()
        routed = route_and_plan(question, self._llm, self._router, self._rewrites, usage)

        retrieval: RetrievalResult | None = None
        if routed.refused:
            message = GUARDRAIL_MESSAGE if routed.refusal_reason == "guardrail" else REFUSAL_MESSAGE
            answer = Answer(status="refused", message=message)
        else:
            retrieval = self._pipeline.retrieve(question, routed.rewrites, routed.filters, usage)
            if not retrieval.hits or retrieval.verdict == "irrelevant":
                answer = not_enough_information()
            else:
                sources = build_sources(retrieval.hits, self._chunks, self._context)
                answer = generate_answer(question, sources, self._llm, retrieval.verdict, usage)
        answer, redactions = redact_answer(answer)

        result = AskResult(
            question=question,
            trace_id=trace_id,
            answer=answer,
            routed=routed,
            retrieval=retrieval,
            guardrails=GuardrailReport(redactions=redactions),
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
        extra={"event": "ask", "ask": ask_log_fields(result, mode="pipeline")},
    )


@dataclass(frozen=True)
class Parts:
    """The production building blocks shared by the Phase 2 copilot and the agent."""

    llm: LLM
    router: SemanticRouter | None
    pipeline: RetrievalPipeline


def ask_log_fields(result: AskResult, mode: Literal["pipeline", "agent"]) -> dict[str, object]:
    """The structured summary of one question for the JSON logs (latency and cost per request)."""
    return {
        "mode": mode,
        "status": result.answer.status,
        "refused_by": result.routed.refusal_reason,
        "redactions": result.guardrails.redactions,
        "confidence": result.answer.confidence,
        "steps": result.agent.steps if result.agent else None,
        "stopped": result.agent.stopped if result.agent else None,
        "tools": [r.name for r in result.tools_called],
        "llm_calls": result.usage.llm_calls,
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "cost_usd": result.usage.cost_usd,
        "latency_ms": result.latency_ms,
    }


def build_parts(settings: Settings, index: KnowledgeIndex) -> Parts:
    """OpenAI chat + embeddings, the semantic router and the retrieval pipeline."""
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
    return Parts(llm=llm, router=router, pipeline=pipeline)


def build_copilot(settings: Settings, index: KnowledgeIndex) -> Copilot:
    """The production Phase 2 copilot: OpenAI chat + embeddings over the opened index."""
    parts = build_parts(settings, index)
    return Copilot(
        parts.llm,
        parts.pipeline,
        index.bm25.chunks,
        router=parts.router,
        rewrites=settings.query_rewrites,
        context=ContextConfig(
            window=settings.answer_context_window, max_words=settings.answer_context_max_words
        ),
    )
