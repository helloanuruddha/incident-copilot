"""Application settings, loaded from environment variables (and `.env` locally)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "incident-copilot"
    environment: Literal["local", "test", "cloud"] = "local"
    log_level: str = "INFO"
    # Set at deploy time (e.g. the git SHA) so /health shows what is running.
    app_version: str = "dev"


@lru_cache
def get_settings() -> Settings:
    return Settings()
