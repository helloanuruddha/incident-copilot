import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "cloud")
    monkeypatch.setenv("APP_VERSION", "deadbeef")

    settings = Settings(_env_file=None)

    assert settings.environment == "cloud"
    assert settings.app_version == "deadbeef"


def test_settings_reject_unknown_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "staging")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
