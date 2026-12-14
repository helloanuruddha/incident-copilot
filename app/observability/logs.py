"""Log setup: JSON lines on Cloud Run (Cloud Logging parses them), readable text locally.

Every line carries the request's trace id. Structured fields passed with `extra=` (e.g.
`extra={"llm_call": {...}}`) become JSON fields, so in Cloud Logging you can filter with

    jsonPayload.trace_id="4bf92f35..."               every line of one request
    jsonPayload.llm_call.cost_usd > 0.001            expensive model calls
    jsonPayload.event="ask"                          one summary line per question

A JSON line looks like:

    {"severity": "INFO", "time": "...", "logger": "app.llm", "message": "llm_call step=agent ...",
     "trace_id": "4bf92f35...", "llm_call": {"step": "agent", "latency_ms": 812.4, ...}}

`severity` is the field name Cloud Logging uses for the level.
"""

import json
import logging
from datetime import UTC, datetime
from typing import Any, Literal

from app.observability.tracing import current_trace_id

LogFormat = Literal["text", "json"]

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class TraceIdFilter(logging.Filter):
    """Adds `trace_id` to every record (for both formats)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = current_trace_id() or "-"
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "severity": record.levelname,
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", None) or current_trace_id(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(trace_id).8s]: %(message)s"


def configure_logging(level: str, fmt: LogFormat = "text") -> None:
    """Send our `app.*` logs to stdout (-> Cloud Logging on Cloud Run).

    Our own handler on the `app` logger (not the root logger), so uvicorn's and pytest's log
    setup is left alone. Calling it again replaces the handler instead of adding a second one.
    """
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    for handler in list(app_logger.handlers):
        if getattr(handler, "_incident_copilot", False):
            app_logger.removeHandler(handler)
    handler = logging.StreamHandler()
    handler._incident_copilot = True  # type: ignore[attr-defined]
    handler.addFilter(TraceIdFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter(TEXT_FORMAT))
    app_logger.addHandler(handler)
