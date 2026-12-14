from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.config import Settings, get_settings
from app.copilot import Copilot
from app.main import create_app, load_index
from app.retrieval.documents import load_documents
from app.retrieval.embeddings import EmbeddingError, FakeEmbedder
from app.retrieval.index import KnowledgeIndexError, build_index

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "app_version": "abc123",
        "chroma_dir": tmp_path / "index",
        "embedding_model": "fake-embedding",
        "embedding_dimensions": 64,
        "telemetry_dir": DATA_DIR / "fake_telemetry",
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


def client_for(settings: Settings) -> TestClient:
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_health_without_index(tmp_path: Path) -> None:
    with client_for(make_settings(tmp_path)) as client:  # `with` runs the startup code
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": "incident-copilot",
        "environment": "test",
        "version": "abc123",
        "index": "missing",
    }


@pytest.mark.parametrize(("agent_enabled", "expected"), [(True, Agent), (False, Copilot)])
def test_startup_opens_the_index_and_builds_the_assistant(
    tmp_path: Path, agent_enabled: bool, expected: type
) -> None:
    # A dummy key: building the OpenAI clients makes no network call.
    settings = make_settings(
        tmp_path, require_index=True, openai_api_key="sk-test", agent_enabled=agent_enabled
    )
    build_index(load_documents(DATA_DIR), FakeEmbedder(dimensions=64), settings.chroma_dir)

    with client_for(settings) as client:
        assert client.get("/health").json()["index"] == "ready"
        assert client.app.state.index.store.count() > 0  # type: ignore[attr-defined]
        assert isinstance(client.app.state.copilot, expected)  # type: ignore[attr-defined]


def test_without_openai_key_ask_is_disabled_locally(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    build_index(load_documents(DATA_DIR), FakeEmbedder(dimensions=64), settings.chroma_dir)

    with client_for(settings) as client:
        assert client.get("/health").json()["index"] == "ready"
        assert client.post("/ask", json={"question": "why is payments slow?"}).status_code == 503


def test_without_openai_key_startup_fails_where_the_index_is_required(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, require_index=True)
    build_index(load_documents(DATA_DIR), FakeEmbedder(dimensions=64), settings.chroma_dir)

    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"), client_for(settings):
        pass


def test_startup_fails_without_index_when_required(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeIndexError, match="no index"):
        load_index(make_settings(tmp_path, require_index=True))


def test_startup_fails_when_index_model_does_not_match(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, embedding_model="text-embedding-3-small")
    settings_dims = make_settings(tmp_path, embedding_dimensions=None)
    build_index(load_documents(DATA_DIR), FakeEmbedder(dimensions=64), settings.chroma_dir)

    with pytest.raises(KnowledgeIndexError, match="built with fake-embedding"):
        load_index(settings)
    with pytest.raises(EmbeddingError, match="unknown default dimensions"):
        load_index(settings_dims)
