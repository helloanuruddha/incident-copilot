"""`POST /ask`: question in, cited answer out (plus how it was found, cost and latency)."""

import logging
from typing import Annotated, Any, Literal

import openai
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints

from app.answer import Answer
from app.copilot import AgentRunInfo, AskResult, Assistant
from app.guardrails import GuardrailReport, clean_question
from app.llm import LLMError, UsageSummary
from app.retrieval.embeddings import EmbeddingError
from app.retrieval.query_plan import RefusedBy
from app.retrieval.rerank import Verdict
from app.retrieval.routing import Route
from app.retrieval.store import MetadataFilter

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000

router = APIRouter()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Cleaned first (invisible and control characters removed), then the length is checked.
    question: Annotated[
        str,
        BeforeValidator(clean_question),
        StringConstraints(strip_whitespace=True, min_length=3, max_length=MAX_QUESTION_CHARS),
    ]


class RoutingInfo(BaseModel):
    route: Route | None  # semantic router's decision; None = unsure (or router off)
    scores: dict[Route, float] | None
    refused_by: RefusedBy | None


class RetrievalInfo(BaseModel):
    queries: list[str]  # the question + rewrites that were searched
    filters: MetadataFilter | None
    filter_dropped: bool
    filter_dropped_reason: Literal["too_few_hits", "irrelevant"] | None
    verdict: Verdict | None


class ToolCallInfo(BaseModel):
    id: str  # "T1", ...: evidence cites tool results by this id
    name: str
    args: dict[str, Any]
    ok: bool
    error: str | None
    summary: str
    latency_ms: float


class AskResponse(Answer):
    question: str
    trace_id: str  # search the logs for this id to see every model and tool call
    routing: RoutingInfo
    retrieval: RetrievalInfo | None  # Phase 2 pipeline only; None when refused or agent
    tools_called: list[ToolCallInfo]  # agent only; empty for the Phase 2 pipeline
    agent: AgentRunInfo | None  # agent only: rounds of tool calls, why it stopped
    guardrails: GuardrailReport  # LLM judge verdicts (when on) and redactions
    usage: UsageSummary
    latency_ms: float

    @classmethod
    def from_result(cls, result: AskResult) -> "AskResponse":
        decision = result.routed.decision
        retrieval = result.retrieval
        return cls(
            **result.answer.model_dump(exclude={"sources"}),
            sources=result.answer.sources,
            question=result.question,
            trace_id=result.trace_id,
            routing=RoutingInfo(
                route=decision.route if decision else None,
                scores=decision.scores if decision else None,
                refused_by=result.routed.refusal_reason,
            ),
            retrieval=RetrievalInfo(
                queries=retrieval.queries,
                filters=retrieval.filters,
                filter_dropped=retrieval.filter_dropped,
                filter_dropped_reason=retrieval.filter_dropped_reason,
                verdict=retrieval.verdict,
            )
            if retrieval
            else None,
            tools_called=[
                ToolCallInfo.model_validate(r.model_dump(exclude={"output"}))
                for r in result.tools_called
            ],
            agent=result.agent,
            guardrails=result.guardrails,
            usage=result.usage,
            latency_ms=result.latency_ms,
        )


def get_copilot(request: Request) -> Assistant:
    copilot: Assistant | None = request.app.state.copilot
    if copilot is None:
        raise HTTPException(
            status_code=503,
            detail="Not ready: the index or the OpenAI key is missing (see the startup logs).",
        )
    return copilot


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, copilot: Annotated[Assistant, Depends(get_copilot)]) -> AskResponse:
    # A sync endpoint: FastAPI runs it in a thread pool, so slow model calls do not block others.
    try:
        result = copilot.ask(body.question)
    except (LLMError, EmbeddingError, openai.OpenAIError) as exc:
        logger.exception("ask failed")
        raise HTTPException(
            status_code=502, detail="The language model service failed; please try again."
        ) from exc
    return AskResponse.from_result(result)
