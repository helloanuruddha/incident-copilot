"""search_logs: find log events by service, level and text, grouped so the model reads less.

Hundreds of identical error lines would waste tokens, so the output has two parts:
`groups` (one row per distinct message, with count and first/last time) and the few most recent
matching events in full.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import AwareDatetime, Field

from app.retrieval.query_plan import Service
from app.tools.base import Tool, ToolInput, ToolOutput, Window
from app.tools.source import TelemetrySource
from app.tools.telemetry import FieldValue, LogEvent, LogLevel

MinLevel = Literal["INFO", "WARNING", "ERROR"]
_LEVEL_ORDER: dict[LogLevel, int] = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}
MAX_GROUPS = 10


class SearchLogsInput(ToolInput):
    service: Service | None = Field(default=None, description="Only this service; omit for all.")
    min_level: MinLevel = Field(
        default="WARNING", description="Lowest level to include (INFO includes everything)."
    )
    query: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Case-insensitive text to find in the message or the fields, e.g. 'OOM', "
            "'PoolTimeoutError' or 'upstream=cart-cache'. Omit to match every event."
        ),
    )
    since_minutes: int = Field(default=60, ge=1, le=360, description="Look back this far.")
    limit: int = Field(default=10, ge=1, le=50, description="Most recent events to return.")


class LogGroup(ToolOutput):
    service: Service
    level: LogLevel
    message: str
    count: int
    first_ts: AwareDatetime
    last_ts: AwareDatetime
    example_fields: dict[str, FieldValue]  # fields of the most recent event in the group


class SearchLogsOutput(ToolOutput):
    window: Window
    matches: int
    groups: list[LogGroup]  # most frequent first, at most MAX_GROUPS
    latest: list[LogEvent]  # newest first, at most `limit`

    def summary(self) -> str:
        top = "; ".join(f"{g.count}x {g.level} {g.service}: {g.message}" for g in self.groups[:3])
        return f"{self.matches} matching events" + (f" ({top})" if top else "")


def _matches_text(event: LogEvent, needle: str) -> bool:
    fields = " ".join(f"{key}={value}" for key, value in event.fields.items())
    return needle in f"{event.message} {fields}".lower()


def group_events(events: Sequence[LogEvent]) -> list[LogGroup]:
    """One group per (service, level, message); `events` oldest first."""
    groups: dict[tuple[str, str, str], list[LogEvent]] = {}
    for event in events:
        groups.setdefault((event.service, event.level, event.message), []).append(event)
    rows = [
        LogGroup(
            service=items[0].service,
            level=items[0].level,
            message=items[0].message,
            count=len(items),
            first_ts=items[0].ts,
            last_ts=items[-1].ts,
            example_fields=items[-1].fields,
        )
        for items in groups.values()
    ]
    # Most frequent first; ties: most severe, then most recent.
    rows.sort(key=lambda g: (-g.count, -_LEVEL_ORDER[g.level], -g.last_ts.timestamp()))
    return rows[:MAX_GROUPS]


class SearchLogsTool(Tool[SearchLogsInput, SearchLogsOutput]):
    name = "search_logs"
    description = (
        "Search recent service logs. Filter by service, minimum level (default WARNING) and "
        "text (error names, messages or field=value such as 'upstream=cart-cache'). Returns "
        "matching events grouped by message (count, first and last time) plus the latest few."
    )
    input_model = SearchLogsInput

    def __init__(self, source: TelemetrySource) -> None:
        self._source = source

    def run(self, args: SearchLogsInput) -> SearchLogsOutput:
        window = Window.last(self._source.now(), args.since_minutes)
        min_level = _LEVEL_ORDER[args.min_level]
        needle = args.query.strip().lower() if args.query else ""
        events = [
            e
            for e in self._source.logs(window.start, window.end, args.service)
            if _LEVEL_ORDER[e.level] >= min_level and (not needle or _matches_text(e, needle))
        ]
        return SearchLogsOutput(
            window=window,
            matches=len(events),
            groups=group_events(events),
            latest=events[::-1][: args.limit],
        )
