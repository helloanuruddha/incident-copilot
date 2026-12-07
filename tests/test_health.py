from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


def test_health_returns_ok_and_settings() -> None:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        environment="test", app_version="abc123"
    )
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": "incident-copilot",
        "environment": "test",
        "version": "abc123",
    }
