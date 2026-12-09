from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.copilot import Copilot
from app.main import create_app
from tests.conftest import KnowledgeBase
from tests.test_copilot import ANSWER, QUESTION, plan, rerank


def client_for(tmp_path: Path, copilot: Copilot | None) -> TestClient:
    settings = Settings(
        _env_file=None,
        environment="test",
        chroma_dir=tmp_path / "no-index",
        embedding_model="fake-embedding",
        embedding_dimensions=256,
    )
    return TestClient(create_app(settings, copilot=copilot))


def test_ask_returns_a_cited_answer(tmp_path: Path, knowledge_base: KnowledgeBase) -> None:
    copilot, _ = knowledge_base.copilot([plan(), rerank(), ANSWER])
    with client_for(tmp_path, copilot) as client:
        response = client.post("/ask", json={"question": f"  {QUESTION}  "})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["question"] == QUESTION  # whitespace stripped
    assert body["likely_cause"] == "The payments DB pool is exhausted."
    assert body["evidence"] == [{"claim": "Pool waits caused timeouts.", "sources": ["S1"]}]
    source = body["sources"][0]
    assert source["id"] == "S1" and source["path"].endswith(".md")
    assert "text" not in source  # the prompt text stays on the server
    assert body["retrieval"]["verdict"] == "relevant"
    assert body["retrieval"]["filters"] == {"services": ["payments", "all"], "doc_types": None}
    assert body["routing"] == {"route": None, "scores": None, "refused_by": None}
    assert body["usage"]["llm_calls"] == 3
    assert body["latency_ms"] >= 0


def test_refusal_has_no_retrieval(tmp_path: Path, knowledge_base: KnowledgeBase) -> None:
    copilot, _ = knowledge_base.copilot([plan(in_scope=False)])
    with client_for(tmp_path, copilot) as client:
        body = client.post("/ask", json={"question": "tell me a joke"}).json()

    assert body["status"] == "refused"
    assert body["retrieval"] is None
    assert body["routing"]["refused_by"] == "query_plan"
    assert body["sources"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "why is payments slow?", "debug": True},  # unknown field
    ],
)
def test_invalid_input_is_rejected(
    tmp_path: Path, knowledge_base: KnowledgeBase, payload: dict[str, object]
) -> None:
    copilot, llm = knowledge_base.copilot([])
    with client_for(tmp_path, copilot) as client:
        assert client.post("/ask", json=payload).status_code == 422
    assert llm.calls == []


def test_not_ready_without_index(tmp_path: Path) -> None:
    with client_for(tmp_path, None) as client:  # no index -> no copilot
        response = client.post("/ask", json={"question": "why is payments slow?"})
    assert response.status_code == 503


def test_model_failure_is_a_502(tmp_path: Path, knowledge_base: KnowledgeBase) -> None:
    copilot, _ = knowledge_base.copilot([TimeoutError("OpenAI timed out")])
    with client_for(tmp_path, copilot) as client:
        response = client.post("/ask", json={"question": "why is payments slow?"})

    assert response.status_code == 502
    assert "OpenAI" not in response.text  # internal details stay in the logs
