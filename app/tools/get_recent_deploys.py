"""get_recent_deploys: what was released recently, newest first, with how long ago."""

from pydantic import AwareDatetime, Field

from app.retrieval.query_plan import Service
from app.tools.base import Tool, ToolInput, ToolOutput, Window
from app.tools.source import TelemetrySource


class GetRecentDeploysInput(ToolInput):
    service: Service | None = Field(default=None, description="Only this service; omit for all.")
    since_minutes: int = Field(
        default=120, ge=1, le=2880, description="Look back this far (max two days)."
    )


class DeployInfo(ToolOutput):
    id: str
    ts: AwareDatetime
    minutes_ago: int
    service: Service
    version: str
    previous_version: str  # what a rollback would go back to
    author: str
    description: str


class GetRecentDeploysOutput(ToolOutput):
    window: Window
    deploys: list[DeployInfo]  # newest first

    def summary(self) -> str:
        if not self.deploys:
            return "no deploys"
        return "; ".join(f"{d.service} {d.version} ({d.minutes_ago} min ago)" for d in self.deploys)


class GetRecentDeploysTool(Tool[GetRecentDeploysInput, GetRecentDeploysOutput]):
    name = "get_recent_deploys"
    description = (
        "Deploys in a recent time range (default the last 2 hours), newest first, for one "
        "service or all: version, previous version, author, description and minutes ago. Use "
        "it to check whether a problem started right after a release."
    )
    input_model = GetRecentDeploysInput

    def __init__(self, source: TelemetrySource) -> None:
        self._source = source

    def run(self, args: GetRecentDeploysInput) -> GetRecentDeploysOutput:
        now = self._source.now()
        window = Window.last(now, args.since_minutes)
        deploys = self._source.deploys(window.start, window.end, args.service)
        return GetRecentDeploysOutput(
            window=window,
            deploys=[
                DeployInfo(
                    id=d.id,
                    ts=d.ts,
                    minutes_ago=int((now - d.ts).total_seconds() // 60),
                    service=d.service,
                    version=d.version,
                    previous_version=d.previous_version,
                    author=d.author,
                    description=d.description,
                )
                for d in reversed(deploys)
            ],
        )
