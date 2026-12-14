"""`FakeLLM`: a scripted `LLM` for unit tests (no network, no cost).

    llm = FakeLLM([QueryPlan(...), "final text"])
    plan = llm.structured(QueryPlan, messages, step="query_plan")   # -> the QueryPlan above
    llm.calls[0].step == "query_plan"                              # what was asked, in order

Replies are returned in order. An `AIMessage` reply answers a `with_tools` call (put the tool
calls the model "wants" in its `tool_calls`). A reply that is an exception is raised as
`LLMError`, to test error handling. Each call is also added to the `UsageTracker` (0 tokens,
cost 0).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from app.llm.client import LLMError, T
from app.llm.usage import LLMCall, UsageTracker


@dataclass(frozen=True)
class FakeCall:
    step: str
    messages: list[BaseMessage]
    schema: type[BaseModel] | None  # None for text and tool calls
    tools: list[str] = field(default_factory=list)  # tool names offered (with_tools calls)


class FakeLLM:
    def __init__(
        self,
        replies: Sequence[BaseModel | str | AIMessage | Exception],
        model: str = "fake-chat",
    ) -> None:
        self._replies = list(replies)
        self._model = model
        self.calls: list[FakeCall] = []

    @property
    def model(self) -> str:
        return self._model

    def structured(
        self,
        schema: type[T],
        messages: Sequence[BaseMessage],
        *,
        step: str,
        usage: UsageTracker | None = None,
    ) -> T:
        reply = self._next(step, messages, schema, usage)
        if not isinstance(reply, schema):
            raise AssertionError(f"{step}: scripted reply is {type(reply).__name__}, not {schema}")
        return reply

    def text(
        self, messages: Sequence[BaseMessage], *, step: str, usage: UsageTracker | None = None
    ) -> str:
        reply = self._next(step, messages, None, usage)
        if not isinstance(reply, str):
            raise AssertionError(f"{step}: scripted reply is {type(reply).__name__}, not str")
        return reply

    def with_tools(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[Mapping[str, Any]],
        *,
        step: str,
        usage: UsageTracker | None = None,
    ) -> AIMessage:
        names = [t["function"]["name"] for t in tools]
        reply = self._next(step, messages, None, usage, names)
        if not isinstance(reply, AIMessage):
            raise AssertionError(f"{step}: scripted reply is {type(reply).__name__}, not AIMessage")
        return reply

    def _next(
        self,
        step: str,
        messages: Sequence[BaseMessage],
        schema: type[BaseModel] | None,
        usage: UsageTracker | None,
        tools: Sequence[str] = (),
    ) -> BaseModel | str | AIMessage:
        self.calls.append(
            FakeCall(step=step, messages=list(messages), schema=schema, tools=list(tools))
        )
        if not self._replies:
            raise AssertionError(f"{step}: FakeLLM has no scripted reply left")
        reply = self._replies.pop(0)
        error = type(reply).__name__ if isinstance(reply, Exception) else None
        if usage is not None:
            usage.add(
                LLMCall(step=step, model=self._model, latency_ms=0.0, cost_usd=0.0, error=error)
            )
        if isinstance(reply, Exception):
            raise LLMError(step, str(reply)) from reply
        return reply
