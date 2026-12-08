"""OpenAILLM against a fake OpenAI API (httpx.MockTransport): real ChatOpenAI code, no network."""

import json
import logging
from collections.abc import Callable
from typing import Literal

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.config import Settings
from app.llm import LLMError, UsageTracker, openai_llm
from app.llm.client import OpenAILLM


class Plan(BaseModel):
    service: Literal["payments", "checkout", "auth", "notifications", "all"]
    rewrites: list[str]


MESSAGES = [SystemMessage("You plan searches."), HumanMessage("why is payments slow?")]


def completion(
    content: str | None,
    model: str = "gpt-4o-mini-2024-07-18",
    prompt_tokens: int = 1000,
    cached: int = 400,
    completion_tokens: int = 200,
    refusal: str | None = None,
) -> dict[str, object]:
    """A Chat Completions response body, shaped like OpenAI's."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "refusal": refusal},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


class FakeAPI:
    """Answers each request with the next scripted response; remembers the requests."""

    def __init__(self, *responses: httpx.Response | Callable[[httpx.Request], httpx.Response]):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        return response(request) if callable(response) else response

    def body(self, i: int = 0) -> dict[str, object]:
        result: dict[str, object] = json.loads(self.requests[i].content)
        return result


def make_llm(api: FakeAPI, **overrides: object) -> OpenAILLM:
    values: dict[str, object] = {"openai_api_key": "sk-test", "openai_max_retries": 0}
    settings = Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]
    return openai_llm(settings, http_client=httpx.Client(transport=httpx.MockTransport(api)))


def ok(body: dict[str, object], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(200, json=body, headers=headers)


def test_structured_reply_is_parsed_and_usage_recorded() -> None:
    plan = {"service": "payments", "rewrites": ["payments latency", "db pool timeouts"]}
    api = FakeAPI(ok(completion(json.dumps(plan))))
    tracker = UsageTracker()

    result = make_llm(api).structured(Plan, MESSAGES, step="query_plan", usage=tracker)

    assert result == Plan.model_validate(plan)
    # The request asks for strict JSON-schema output with the configured model and temperature.
    body = api.body()
    assert api.requests[0].url.path.endswith("/chat/completions")
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == 0.0
    response_format = body["response_format"]
    assert isinstance(response_format, dict)
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True

    [call] = tracker.calls
    assert call.step == "query_plan"
    assert call.model == "gpt-4o-mini-2024-07-18"  # the snapshot the API reports
    assert (call.input_tokens, call.cached_tokens, call.output_tokens) == (1000, 400, 200)
    # (600 * 0.15 + 400 * 0.075 + 200 * 0.60) / 1M
    assert call.cost_usd == pytest.approx(0.00024)
    assert call.error is None
    assert call.latency_ms >= 0


def test_text_reply() -> None:
    api = FakeAPI(ok(completion("Check the connection pool.")))
    tracker = UsageTracker()
    assert make_llm(api).text(MESSAGES, step="answer", usage=tracker) == (
        "Check the connection pool."
    )
    assert tracker.calls[0].step == "answer"


def test_rate_limit_is_retried() -> None:
    api = FakeAPI(
        httpx.Response(
            429, json={"error": {"message": "slow down"}}, headers={"retry-after-ms": "1"}
        ),
        ok(completion("ok")),
    )
    tracker = UsageTracker()

    assert make_llm(api, openai_max_retries=2).text(MESSAGES, step="s", usage=tracker) == "ok"
    assert len(api.requests) == 2
    assert len(tracker.calls) == 1  # retries happen inside one call
    assert tracker.calls[0].error is None


def test_bad_request_is_not_retried() -> None:
    api = FakeAPI(httpx.Response(400, json={"error": {"message": "bad"}}), ok(completion("x")))
    with pytest.raises(LLMError, match=r"rerank: .*Error code: 400"):
        make_llm(api, openai_max_retries=2).text(MESSAGES, step="rerank")
    assert len(api.requests) == 1


def test_timeout_becomes_llm_error_and_is_recorded() -> None:
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    tracker = UsageTracker()
    with pytest.raises(LLMError, match=r"answer: .*Timeout") as info:
        make_llm(FakeAPI(hang)).text(MESSAGES, step="answer", usage=tracker)

    assert info.value.step == "answer"
    [call] = tracker.calls
    assert call.error is not None and "Timeout" in call.error
    assert call.cost_usd == 0.0


def test_refusal_becomes_llm_error() -> None:
    api = FakeAPI(ok(completion(None, refusal="I can't help with that.")))
    with pytest.raises(LLMError, match=r"query_plan: .*can't help"):
        make_llm(api).structured(Plan, MESSAGES, step="query_plan")


def test_unknown_model_logs_cost_unknown(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeAPI(ok(completion("hi", model="brand-new-model")))
    tracker = UsageTracker()

    with caplog.at_level(logging.INFO, logger="app.llm"):
        make_llm(api, chat_model="brand-new-model").text(MESSAGES, step="s", usage=tracker)

    assert tracker.calls[0].cost_usd is None
    assert tracker.cost_usd is None
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "cost_usd=unknown" in record.getMessage()


def test_temperature_none_is_not_sent() -> None:
    api = FakeAPI(ok(completion("hi")))
    make_llm(api, chat_temperature=None).text(MESSAGES, step="s")
    assert "temperature" not in api.body()


def test_missing_api_key() -> None:
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        openai_llm(Settings(_env_file=None, openai_api_key=None))
