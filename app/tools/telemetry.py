"""Fake telemetry: the logs, metrics and deploys the agent's tools read.

The data lives in data/fake_telemetry/. It is made by scripts/generate_fake_data.py and committed,
so tests, evals, CI and the Docker image never run the generator. Everything in it is fictional.

    meta.json      the dataset's "now" (tools treat it as the current time), window start, seed
    logs.jsonl     one LogEvent per line, oldest first
    metrics.jsonl  one MetricPoint per service per minute, oldest first
    deploys.json   every Deploy of the last two days, oldest first

The data is static (it ships inside the image), so its "now" is fixed: the demo gives the same
answer on any day. A live source (Cloud Logging) can come later behind the same tool interface.
"""

from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from app.retrieval.query_plan import Service

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
FieldValue = str | int | float | bool

META_FILE = "meta.json"
LOGS_FILE = "logs.jsonl"
METRICS_FILE = "metrics.jsonl"
DEPLOYS_FILE = "deploys.json"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LogEvent(_Frozen):
    ts: AwareDatetime
    service: Service
    level: LogLevel
    message: str
    trace_id: str
    # Structured fields, e.g. status, latency_ms, upstream, error_type (as the runbooks name them).
    fields: dict[str, FieldValue] = Field(default_factory=dict)


class MetricPoint(_Frozen):
    """One service's metrics for one minute."""

    ts: AwareDatetime  # start of the minute
    service: Service
    rps: float = Field(ge=0)  # requests per second
    error_rate: float = Field(ge=0, le=1)  # share of requests answered with 5xx
    p99_latency_ms: float = Field(ge=0)
    # Service-specific metrics, e.g. cart_cache_memory_used_ratio, payments_db_pool_in_use.
    extra: dict[str, float] = Field(default_factory=dict)


class Deploy(_Frozen):
    id: str
    ts: AwareDatetime
    service: Service
    version: str
    previous_version: str
    author: str
    description: str


class TelemetryMeta(_Frozen):
    now: AwareDatetime  # the dataset's "current time"
    start: AwareDatetime  # first log line / metric minute
    seed: int


class Telemetry(_Frozen):
    meta: TelemetryMeta
    logs: list[LogEvent]
    metrics: list[MetricPoint]
    deploys: list[Deploy]


_DEPLOYS = TypeAdapter(list[Deploy])


def write_telemetry(telemetry: Telemetry, folder: Path) -> None:
    """Write the four files (LF line endings on every OS: the repo enforces LF)."""
    folder.mkdir(parents=True, exist_ok=True)

    def write(name: str, text: str) -> None:
        (folder / name).write_text(text, encoding="utf-8", newline="\n")

    def jsonl(items: list[LogEvent] | list[MetricPoint]) -> str:
        return "".join(item.model_dump_json() + "\n" for item in items)

    write(META_FILE, telemetry.meta.model_dump_json(indent=2) + "\n")
    write(LOGS_FILE, jsonl(telemetry.logs))
    write(METRICS_FILE, jsonl(telemetry.metrics))
    deploys = ",\n".join("  " + d.model_dump_json() for d in telemetry.deploys)
    write(DEPLOYS_FILE, f"[\n{deploys}\n]\n")


def load_telemetry(folder: Path) -> Telemetry:
    def lines(name: str) -> list[str]:
        text = (folder / name).read_text(encoding="utf-8")
        return [line for line in text.splitlines() if line.strip()]

    return Telemetry(
        meta=TelemetryMeta.model_validate_json((folder / META_FILE).read_text(encoding="utf-8")),
        logs=[LogEvent.model_validate_json(line) for line in lines(LOGS_FILE)],
        metrics=[MetricPoint.model_validate_json(line) for line in lines(METRICS_FILE)],
        deploys=_DEPLOYS.validate_json((folder / DEPLOYS_FILE).read_text(encoding="utf-8")),
    )
