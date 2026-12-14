"""The one place where chat models are called.

Pipeline steps (router, query plan, rerank, answer) depend on the small `LLM` interface, not on
LangChain or OpenAI directly:

    plan = llm.structured(QueryPlan, messages, step="query_plan", usage=tracker)
    reply = llm.with_tools(messages, tool_schemas, step="agent", usage=tracker)  # AIMessage

- `OpenAILLM` (built by `openai_llm`) is the real one: LangChain `ChatOpenAI` with timeouts and
  retries from settings, and a `UsageCallback` on every call (tokens, latency, cost).
- `FakeLLM` (app/llm/fake.py) returns canned replies, so unit tests never call OpenAI.

Retries: the OpenAI client retries connection errors, timeouts, 408/409/429 and 5xx with
exponential backoff (and honours `Retry-After`); other errors (e.g. 400 bad request, 401 bad key)
fail at once. Whatever still fails is raised as `LLMError`, so callers handle one error type.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, TypeVar

import httpx
import openai
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm.usage import UsageCallback, UsageTracker
from app.observability.tracing import current_trace_id

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A chat model call failed (after retries) or returned something unusable."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(f"{step}: {message}")
        self.step = step


class LLM(Protocol):
    @property
    def model(self) -> str: ...

    def structured(
        self,
        schema: type[T],
        messages: Sequence[BaseMessage],
        *,
        step: str,
        usage: UsageTracker | None = None,
    ) -> T:
        """Ask for a reply that fills `schema` (OpenAI strict structured output)."""
        ...

    def text(
        self, messages: Sequence[BaseMessage], *, step: str, usage: UsageTracker | None = None
    ) -> str:
        """Ask for a plain text reply."""
        ...

    def with_tools(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[Mapping[str, Any]],
        *,
        step: str,
        usage: UsageTracker | None = None,
    ) -> AIMessage:
        """Let the model call tools (OpenAI function schemas). The reply's `tool_calls` lists
        the calls it wants; none means it is done. Our code runs the tools, never the model."""
        ...


class OpenAILLM:
    """`LLM` on top of a LangChain chat model (in production: `ChatOpenAI`)."""

    def __init__(self, chat_model: BaseChatModel, model: str) -> None:
        self._chat_model = chat_model
        self._model = model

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
        # json_schema + strict: OpenAI constrains the output to the schema, so it always parses.
        runnable = self._chat_model.with_structured_output(
            schema, method="json_schema", strict=True
        )
        result = self._invoke(runnable, messages, step, usage)
        if not isinstance(result, schema):  # e.g. the model refused to answer
            raise LLMError(step, f"expected {schema.__name__}, got {type(result).__name__}")
        return result

    def text(
        self, messages: Sequence[BaseMessage], *, step: str, usage: UsageTracker | None = None
    ) -> str:
        result = self._invoke(self._chat_model, messages, step, usage)
        content = getattr(result, "content", None)
        if not isinstance(content, str):
            raise LLMError(step, "reply has no text content")
        return content

    def with_tools(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[Mapping[str, Any]],
        *,
        step: str,
        usage: UsageTracker | None = None,
    ) -> AIMessage:
        runnable = self._chat_model.bind_tools([dict(t) for t in tools])
        result = self._invoke(runnable, messages, step, usage)
        if not isinstance(result, AIMessage):
            raise LLMError(step, f"expected AIMessage, got {type(result).__name__}")
        return result

    def _invoke(
        self, runnable: Any, messages: Sequence[BaseMessage], step: str, usage: UsageTracker | None
    ) -> Any:
        config = RunnableConfig(
            callbacks=[UsageCallback(step, self._model, usage)],
            run_name=step,  # shows up as the step name in LangSmith traces
            metadata={"trace_id": current_trace_id()},  # find a request's runs in LangSmith
        )
        try:
            return runnable.invoke(list(messages), config=config)
        # ModelError covers LangChain's own errors, e.g. a refusal of structured output.
        except (
            openai.OpenAIError,
            ModelError,
            httpx.HTTPError,
            ValidationError,
            ValueError,
        ) as exc:
            raise LLMError(step, f"{type(exc).__name__}: {exc}") from exc


def openai_llm(settings: Settings, http_client: httpx.Client | None = None) -> OpenAILLM:
    """Build the production LLM from settings. `http_client` lets tests fake the API."""
    if settings.openai_api_key is None:
        raise LLMError("setup", "OPENAI_API_KEY is not set")
    chat_model = ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        temperature=settings.chat_temperature,
        timeout=settings.openai_timeout_seconds,  # per attempt
        max_retries=settings.openai_max_retries,
        use_responses_api=False,  # Chat Completions: one well-known request/usage format
        http_client=http_client,
    )
    return OpenAILLM(chat_model, settings.chat_model)
