"""FastAPI application entrypoint."""

from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from app.config import Settings, get_settings


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
    version: str


def create_app() -> FastAPI:
    app = FastAPI(title="Incident Copilot", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            environment=settings.environment,
            version=settings.app_version,
        )

    return app


app = create_app()
