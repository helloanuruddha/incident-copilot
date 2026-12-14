import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.main import create_app
from app.observability import (
    configure_langsmith,
    configure_logging,
    current_trace_id,
    ensure_trace,
    trace,
    trace_id_from_headers,
)
from app.observability.logs import JsonFormatter, TraceIdFilter
from app.tools import FileTelemetrySource
from tests.conftest import DATA_DIR, KnowledgeBase
from tests.test_agent import calls, draft, make_agent

# --- trace ids -------------------------------------------------------------------------------


def test_trace_id_comes_from_cloud_run_then_request_id_then_new() -> None:
    cloud = {"x-cloud-trace-context": "105445aa7843bc8bf206b12000100000/1;o=1"}
    assert trace_id_from_headers(cloud) == "105445aa7843bc8bf206b12000100000"
    assert trace_id_from_headers({"x-request-id": "req-12345678"}) == "req-12345678"
    new = trace_id_from_headers({})
    assert len(new) == 32 and new != trace_id_from_headers({})


@pytest.mark.parametrize("bad", ["short", "has spaces in it", "x" * 65, 'a"}\n{"injected": 1'])
def test_untrusted_header_values_are_replaced(bad: str) -> None:
    assert trace_id_from_headers({"x-request-id": bad}) != bad


def test_trace_sets_and_restores_the_id() -> None:
    assert current_trace_id() is None
    with trace("outer-id-0001") as outer:
        assert current_trace_id() == outer == "outer-id-0001"
        with ensure_trace() as same:
            assert same == outer  # kept, not replaced
        with trace() as inner:
            assert current_trace_id() == inner != outer
        assert current_trace_id() == outer
    assert current_trace_id() is None
    with ensure_trace() as started:
        assert current_trace_id() == started


# --- log formatting --------------------------------------------------------------------------


def test_json_formatter_has_severity_trace_id_and_extra_fields() -> None:
    record = logging.LogRecord("app.llm", logging.WARNING, __file__, 1, "cost %s", ("1",), None)
    record.event = "llm_call"
    record.llm_call = {"step": "agent", "cost_usd": 0.001}
    with trace("trace-id-1234"):
        TraceIdFilter().filter(record)
        line = json.loads(JsonFormatter().format(record))

    assert line["severity"] == "WARNING" and line["logger"] == "app.llm"
    assert line["message"] == "cost 1" and line["trace_id"] == "trace-id-1234"
    assert line["event"] == "llm_call" and line["llm_call"]["cost_usd"] == 0.001
    assert "args" not in line and "levelno" not in line  # standard attributes stay out


def test_configure_logging_replaces_its_handler() -> None:
    app_logger = logging.getLogger("app")
    before = list(app_logger.handlers)
    try:
        configure_logging("INFO", "json")
        configure_logging("INFO", "text")
        ours = [h for h in app_logger.handlers if getattr(h, "_incident_copilot", False)]
        assert len(ours) == 1
    finally:
        app_logger.handlers = before


def test_langsmith_is_off_unless_enabled_with_a_key() -> None:
    environ: dict[str, str] = {}  # never the real environment: tests must not reach LangSmith
    off = Settings(_env_file=None, langsmith_tracing=True)  # no key
    assert not configure_langsmith(off, environ) and environ == {}

    on = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="ls-test")
    assert configure_langsmith(on, environ)
    assert environ == {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "ls-test",
        "LANGSMITH_PROJECT": "incident-copilot",
    }


# --- end to end: one request, one trace id on every line ------------------------------------


@pytest.fixture
def json_logs() -> Iterator[io.StringIO]:
    """Capture `app.*` logs as JSON lines, like on Cloud Run."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(TraceIdFilter())
    handler.setFormatter(JsonFormatter())
    app_logger = logging.getLogger("app")
    level = app_logger.level
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    yield stream
    app_logger.removeHandler(handler)
    app_logger.setLevel(level)


def test_every_log_line_of_a_request_has_its_trace_id(
    tmp_path: Path, knowledge_base: KnowledgeBase, json_logs: io.StringIO
) -> None:
    source = FileTelemetrySource.from_folder(DATA_DIR / "fake_telemetry")
    agent, _ = make_agent(
        knowledge_base,
        source,
        [
            calls(("get_recent_deploys", {"service": "checkout"})),
            AIMessage(content="DONE"),
            draft(("checkout v3.8.0 was deployed 50 minutes ago", ["T1"])),
        ],
    )
    settings = Settings(_env_file=None, environment="test", chroma_dir=tmp_path / "none")
    header = {"X-Cloud-Trace-Context": "abcdef0123456789abcdef0123456789/42;o=1"}
    with TestClient(create_app(settings, copilot=agent)) as client:
        response = client.post(
            "/ask", json={"question": "why is checkout failing?"}, headers=header
        )

    trace_id = "abcdef0123456789abcdef0123456789"
    assert response.headers["X-Trace-Id"] == trace_id
    assert response.json()["trace_id"] == trace_id

    lines = [json.loads(line) for line in json_logs.getvalue().splitlines()]
    by_event = {line.get("event"): line for line in lines}
    assert {"tool_call", "ask", "request"} <= set(by_event)
    request_lines = [line for line in lines if line["trace_id"] == trace_id]
    assert {line.get("event") for line in request_lines} >= {"tool_call", "ask", "request"}

    ask = by_event["ask"]["ask"]
    assert ask["mode"] == "agent" and ask["status"] == "answered"
    assert ask["tools"] == ["get_recent_deploys"] and ask["llm_calls"] == 3
    assert ask["cost_usd"] == 0.0 and ask["latency_ms"] >= 0
    assert by_event["tool_call"]["tool_call"]["name"] == "get_recent_deploys"
    assert by_event["request"]["http"] == {
        "method": "POST",
        "path": "/ask",
        "status": 200,
        "latency_ms": by_event["request"]["http"]["latency_ms"],
    }


def test_ask_outside_a_request_starts_its_own_trace(
    knowledge_base: KnowledgeBase,
) -> None:
    source = FileTelemetrySource.from_folder(DATA_DIR / "fake_telemetry")
    agent, _ = make_agent(knowledge_base, source, [AIMessage(content="DONE")])
    first = agent.ask("why is checkout failing?").trace_id
    agent2, _ = make_agent(knowledge_base, source, [AIMessage(content="DONE")])
    assert len(first) == 32 and agent2.ask("why is checkout failing?").trace_id != first
