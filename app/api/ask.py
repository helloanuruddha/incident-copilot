"""`POST /ask`: question in, cited answer out (plus how it was found, cost and latency)."""

import logging
from typing import Annotated, Literal

import openai
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.answer import Answer
from app.copilot import AskResult, Copilot
from app.llm import LLMError, UsageSummary
from app.retrieval.embeddings import EmbeddingError
from app.retrieval.rerank import Verdict
from app.retrieval.routing import Route
from app.retrieval.store import MetadataFilter

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000

router = APIRouter()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=MAX_QUESTION_CHARS)
    ]


class RoutingInfo(BaseModel):
    route: Route | None  # semantic router's decision; None = unsure (or router off)
    scores: dict[Route, float] | None
    refused_by: Literal["router", "query_plan"] | None


class RetrievalInfo(BaseModel):
    queries: list[str]  # the question + rewrites that were searched
    filters: MetadataFilter | None
    filter_dropped: bool
    filter_dropped_reason: Literal["too_few_hits", "irrelevant"] | None
    verdict: Verdict | None


class AskResponse(Answer):
    question: str
    routing: RoutingInfo
    retrieval: RetrievalInfo | None  # None when the question was refused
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
            usage=result.usage,
            latency_ms=result.latency_ms,
        )


def get_copilot(request: Request) -> Copilot:
    copilot: Copilot | None = request.app.state.copilot
    if copilot is None:
        raise HTTPException(
            status_code=503,
            detail="Not ready: the index or the OpenAI key is missing (see the startup logs).",
        )
    return copilot


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, copilot: Annotated[Copilot, Depends(get_copilot)]) -> AskResponse:
    # A sync endpoint: FastAPI runs it in a thread pool, so slow model calls do not block others.
    try:
        result = copilot.ask(body.question)
    except (LLMError, EmbeddingError, openai.OpenAIError) as exc:
        logger.exception("ask failed")
        raise HTTPException(
            status_code=502, detail="The language model service failed; please try again."
        ) from exc
    return AskResponse.from_result(result)
