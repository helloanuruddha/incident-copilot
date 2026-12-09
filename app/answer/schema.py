"""The answer returned to the engineer, and the LLM reply it is built from.

The LLM fills `AnswerDraft` (strict structured output). Our code turns it into `Answer`:
citations are checked against the real sources, `sources` comes from retrieval (never from the
LLM), and the confidence is capped when the evidence is weak.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.answer.context import Source

Confidence = Literal["high", "medium", "low"]
AnswerStatus = Literal["answered", "not_enough_information", "refused"]


class EvidenceDraft(BaseModel):
    claim: str = Field(description="One fact from the sources that supports the likely cause.")
    sources: list[str] = Field(description="Ids of the sources that state it, e.g. ['S1'].")


class AnswerDraft(BaseModel):
    """The LLM's structured reply. Field order matters: the model decides coverage first."""

    sources_cover_question: bool = Field(
        description="Is at least one source about the service or system the question names?"
    )
    likely_cause: str = Field(description="The most likely cause, in 1-2 sentences.")
    confidence: Confidence = Field(description="How well the sources support the likely cause.")
    evidence: list[EvidenceDraft] = Field(description="Facts from the sources, each cited.")
    next_steps: list[str] = Field(description="Concrete steps to diagnose or mitigate, in order.")


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim: str
    sources: list[str]  # valid source ids only, e.g. ["S1", "S3"]


class Answer(BaseModel):
    status: AnswerStatus
    message: str | None = None  # why there is no answer (refused / not enough information)
    likely_cause: str | None = None
    confidence: Confidence | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    dropped_citations: list[str] = Field(default_factory=list)  # ids the LLM made up
