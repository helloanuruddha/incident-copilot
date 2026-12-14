"""Guardrails, in layers: free regex checks always on (`patterns`), optional LLM judges
(`judges`, switched on by settings). See each module's docstring."""

from pydantic import BaseModel

from app.guardrails.judges import (
    INPUT_JUDGE_MESSAGE,
    OUTPUT_JUDGE_MESSAGE,
    InputVerdict,
    OutputVerdict,
    judge_answer,
    judge_question,
    redact_answer,
)
from app.guardrails.patterns import (
    GUARDRAIL_MESSAGE,
    REMOVED,
    clean_question,
    defuse,
    guardrail_refusal,
    injection_in_question,
    redact,
)


class GuardrailReport(BaseModel):
    """What the guardrails did for one question (shown in the /ask response)."""

    input_judge: InputVerdict | None = None  # None: judge off, or not reached
    output_judge: OutputVerdict | None = None
    redactions: int = 0  # secrets / emails replaced in the answer


__all__ = [
    "GUARDRAIL_MESSAGE",
    "INPUT_JUDGE_MESSAGE",
    "OUTPUT_JUDGE_MESSAGE",
    "REMOVED",
    "GuardrailReport",
    "InputVerdict",
    "OutputVerdict",
    "clean_question",
    "defuse",
    "guardrail_refusal",
    "injection_in_question",
    "judge_answer",
    "judge_question",
    "redact",
    "redact_answer",
]
