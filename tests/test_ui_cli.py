"""The web page at `/` and the terminal client (`cli.py`)."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

import cli
from app.main import INDEX_HTML
from app.tools import FileTelemetrySource
from tests.conftest import DATA_DIR, KnowledgeBase
from tests.test_agent import calls, draft, make_agent
from tests.test_ask_api import client_for


def agent_response(tmp_path: Path, knowledge_base: KnowledgeBase) -> dict[str, Any]:
    """A real `/ask` body from the agent with a fake LLM."""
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
    with client_for(tmp_path, agent) as client:
        body: dict[str, Any] = client.post(
            "/ask", json={"question": "why is checkout failing?"}
        ).json()
    return body


# --- web page ---


def test_home_serves_the_page(tmp_path: Path) -> None:
    with client_for(tmp_path, None) as client:
        response = client.get("/")
        schema = client.get("/openapi.json").json()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>Incident Copilot</title>" in response.text
    assert "/" not in schema["paths"]  # the page is not part of the API docs


def test_page_is_self_contained_and_never_renders_html_from_answers() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    # No CDN scripts, fonts or styles: the page works offline and sends nothing elsewhere.
    assert not re.search(r"""(src|href)=["']https?://""", html)
    # Answers are model output: they must go in as text, never as markup.
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html
    assert 'fetch("/ask"' in html


# --- CLI ---


def test_cli_formats_an_agent_answer(tmp_path: Path, knowledge_base: KnowledgeBase) -> None:
    text = cli.format_answer(agent_response(tmp_path, knowledge_base))

    assert text.startswith("ANSWER (")
    assert "checkout v3.8.0 was deployed 50 minutes ago [T1]" in text
    assert "[T1] get_recent_deploys(service=checkout) -> checkout v3.8.0 (50 min ago)" in text
    assert "trace " in text and " LLM calls" in text


def test_cli_formats_a_refusal() -> None:
    body = {
        "status": "refused",
        "message": "I can only help with incidents.",
        "routing": {"refused_by": "router"},
        "usage": {"cost_usd": 0.0, "llm_calls": 0},
        "latency_ms": 12.0,
        "trace_id": "abc",
    }
    text = cli.format_answer(body)

    assert text.startswith("REFUSED by router\n  I can only help with incidents.")
    assert "EVIDENCE" not in text


def test_cli_main_prints_json_or_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_ask(url: str, question: str, timeout: float) -> dict[str, Any]:
        seen.update(url=url, question=question)
        return {"status": "refused"}

    monkeypatch.setattr(cli, "ask", fake_ask)
    assert cli.main(["--url", "http://x", "--json", "is", "auth", "ok?"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "refused"}
    assert seen == {"url": "http://x", "question": "is auth ok?"}

    def failing_ask(url: str, question: str, timeout: float) -> dict[str, Any]:
        raise RuntimeError("HTTP 503: Not ready")

    monkeypatch.setattr(cli, "ask", failing_ask)
    assert cli.main(["hello there"]) == 1
    assert "error: HTTP 503: Not ready" in capsys.readouterr().err


def test_cli_reads_fastapi_error_details() -> None:
    assert cli._detail(b'{"detail": "Not ready"}') == "Not ready"
    assert cli._detail(b'{"detail": [{"msg": "String should have at least 3 characters"}]}') == (
        "String should have at least 3 characters"
    )
    assert cli._detail(b"<html>bad gateway</html>") == "<html>bad gateway</html>"
