"""Tracing and logging: one trace id per request on every log line; JSON logs on Cloud Run."""

import logging
import os
from collections.abc import MutableMapping

from app.config import Settings
from app.observability.logs import configure_logging
from app.observability.tracing import (
    current_trace_id,
    ensure_trace,
    trace,
    trace_id_from_headers,
)

logger = logging.getLogger(__name__)


def configure_langsmith(settings: Settings, environ: MutableMapping[str, str] = os.environ) -> bool:
    """Optional LangSmith tracing of every LangChain/LangGraph run.

    LangChain reads LANGSMITH_* from the process environment, while our settings may come from
    .env, so they are copied there. Off unless LANGSMITH_TRACING=true and a key is set.
    """
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return False
    environ["LANGSMITH_TRACING"] = "true"
    environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    logger.info("LangSmith tracing on (project %s)", settings.langsmith_project)
    return True


__all__ = [
    "configure_langsmith",
    "configure_logging",
    "current_trace_id",
    "ensure_trace",
    "trace",
    "trace_id_from_headers",
]
