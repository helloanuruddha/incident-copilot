"""The agent's tools: read-only access to logs, metrics, deploys and the knowledge base."""

from typing import Any

from app.retrieval.pipeline import RetrievalPipeline
from app.tools.base import Tool, ToolCallRecord, ToolError, ToolInput, ToolOutput
from app.tools.get_error_rate import GetErrorRateTool
from app.tools.get_recent_deploys import GetRecentDeploysTool
from app.tools.search_logs import SearchLogsTool
from app.tools.search_runbooks import SearchRunbooksTool
from app.tools.source import FileTelemetrySource, TelemetrySource

AnyTool = Tool[Any, Any]


def build_tools(source: TelemetrySource, pipeline: RetrievalPipeline) -> list[AnyTool]:
    """Every tool the agent may call, with unique names."""
    tools: list[AnyTool] = [
        SearchLogsTool(source),
        GetErrorRateTool(source),
        GetRecentDeploysTool(source),
        SearchRunbooksTool(pipeline),
    ]
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate tool names: {names}")
    return tools


__all__ = [
    "AnyTool",
    "FileTelemetrySource",
    "TelemetrySource",
    "Tool",
    "ToolCallRecord",
    "ToolError",
    "ToolInput",
    "ToolOutput",
    "build_tools",
]
