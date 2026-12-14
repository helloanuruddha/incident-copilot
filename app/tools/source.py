"""Where the tools read telemetry from, behind one interface (like `VectorStore` for search).

`FileTelemetrySource` reads the committed fake data (data/fake_telemetry/). A live source
(Cloud Logging) can be added later without changing the tools (PLAN.md, Phase 3 stretch).
"""

from datetime import datetime
from pathlib import Path
from typing import Protocol

from app.retrieval.query_plan import Service
from app.tools.telemetry import Deploy, LogEvent, MetricPoint, Telemetry, load_telemetry


class TelemetrySource(Protocol):
    def now(self) -> datetime:
        """The current time as the data sees it (fixed for the fake data)."""
        ...

    def logs(
        self, start: datetime, end: datetime, service: Service | None = None
    ) -> list[LogEvent]:
        """Log events with start <= ts < end, oldest first."""
        ...

    def metrics(self, service: Service, start: datetime, end: datetime) -> list[MetricPoint]:
        """One point per minute with start <= ts < end, oldest first."""
        ...

    def deploys(
        self, start: datetime, end: datetime, service: Service | None = None
    ) -> list[Deploy]:
        """Deploys with start <= ts <= end, oldest first."""
        ...


class FileTelemetrySource:
    """All of the fake telemetry in memory (~1.6k log lines, ~1.4k metric points)."""

    def __init__(self, telemetry: Telemetry) -> None:
        self._data = telemetry

    @classmethod
    def from_folder(cls, folder: Path) -> "FileTelemetrySource":
        return cls(load_telemetry(folder))

    def now(self) -> datetime:
        return self._data.meta.now

    def logs(
        self, start: datetime, end: datetime, service: Service | None = None
    ) -> list[LogEvent]:
        return [
            e
            for e in self._data.logs
            if start <= e.ts < end and (service is None or e.service == service)
        ]

    def metrics(self, service: Service, start: datetime, end: datetime) -> list[MetricPoint]:
        return [m for m in self._data.metrics if m.service == service and start <= m.ts < end]

    def deploys(
        self, start: datetime, end: datetime, service: Service | None = None
    ) -> list[Deploy]:
        return [
            d
            for d in self._data.deploys
            if start <= d.ts <= end and (service is None or d.service == service)
        ]
