"""Record tokens, latency and cost of every chat model call.

`UsageCallback` is a LangChain callback attached to each call. LangChain calls it when the model
starts and ends (or fails); it turns that into an `LLMCall` record, logs it and adds it to a
`UsageTracker`. One tracker per question gives the totals that `/ask` will report.

Latency covers the whole call, including retries done inside the OpenAI client.
"""

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import BaseModel

from app.llm.pricing import cost_usd

logger = logging.getLogger("app.llm")


class LLMCall(BaseModel):
    """One chat model call."""

    step: str  # which pipeline step made the call, e.g. "query_plan", "rerank", "answer"
    model: str
    input_tokens: int = 0
    cached_tokens: int = 0  # part of input_tokens served from OpenAI's prompt cache (cheaper)
    output_tokens: int = 0
    latency_ms: float
    cost_usd: float | None  # None: the model is not in the price table
    error: str | None = None  # exception type if the call failed


class UsageTracker:
    """Collects the calls made while answering one question."""

    def __init__(self) -> None:
        self.calls: list[LLMCall] = []

    def add(self, call: LLMCall) -> None:
        self.calls.append(call)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float | None:
        """Total cost, or None if any call's cost is unknown (a partial sum would mislead)."""
        costs = [c.cost_usd for c in self.calls]
        if any(cost is None for cost in costs):
            return None
        return sum(c for c in costs if c is not None)

    def summary(self) -> "UsageSummary":
        return UsageSummary(
            llm_calls=len(self.calls),
            steps=[c.step for c in self.calls],
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
        )


class UsageSummary(BaseModel):
    """Totals for one question (chat calls only; embedding cost is not tracked)."""

    llm_calls: int
    steps: list[str]  # which steps called the model, in order
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None: some model is not in the price table


def _usage_from(response: LLMResult) -> tuple[str | None, int, int, int]:
    """(model, input tokens, cached tokens, output tokens) from a chat model result."""
    generation = response.generations[0][0] if response.generations else None
    if not isinstance(generation, ChatGeneration) or not isinstance(generation.message, AIMessage):
        return None, 0, 0, 0
    message = generation.message
    model = message.response_metadata.get("model_name")
    usage = message.usage_metadata
    if usage is None:
        return model, 0, 0, 0
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0) or 0
    return model, usage["input_tokens"], cached, usage["output_tokens"]


class UsageCallback(BaseCallbackHandler):
    """Times one call, reads its token usage and records it (log + tracker)."""

    def __init__(self, step: str, model: str, tracker: UsageTracker | None = None) -> None:
        self.step = step
        self.model = model  # the configured name; replaced by the API's answer when available
        self.tracker = tracker
        self._started: dict[UUID, float] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        model, input_tokens, cached, output_tokens = _usage_from(response)
        model = model or self.model
        self._record(
            run_id,
            model=model,
            input_tokens=input_tokens,
            cached_tokens=cached,
            output_tokens=output_tokens,
            cost_usd=cost_usd(model, input_tokens, output_tokens, cached),
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # A failed call reports no usage, so it is recorded as 0. (A request that timed out on
        # our side may still have been processed, and billed, by OpenAI; we cannot see that.)
        self._record(run_id, model=self.model, cost_usd=0.0, error=type(error).__name__)

    def _record(self, run_id: UUID, **fields: Any) -> None:
        started = self._started.pop(run_id, time.perf_counter())
        call = LLMCall(
            step=self.step, latency_ms=round((time.perf_counter() - started) * 1000, 1), **fields
        )
        if self.tracker is not None:
            self.tracker.add(call)
        cost = "unknown" if call.cost_usd is None else f"{call.cost_usd:.6f}"
        log = logger.warning if call.error or call.cost_usd is None else logger.info
        log(
            "llm_call step=%s model=%s in=%d cached=%d out=%d latency_ms=%.1f cost_usd=%s%s",
            call.step,
            call.model,
            call.input_tokens,
            call.cached_tokens,
            call.output_tokens,
            call.latency_ms,
            cost,
            f" error={call.error}" if call.error else "",
            extra={"llm_call": call.model_dump()},  # structured fields for JSON logging later
        )
