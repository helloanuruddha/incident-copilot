"""The LangGraph incident agent: tool calls over logs, metrics, deploys and runbooks."""

from app.agent.graph import Agent
from app.config import Settings
from app.copilot import build_parts
from app.llm import openai_llm
from app.retrieval.index import KnowledgeIndex
from app.tools import FileTelemetrySource, build_tools


def build_agent(settings: Settings, index: KnowledgeIndex) -> Agent:
    """The production agent: OpenAI, the knowledge index and the fake telemetry files."""
    parts = build_parts(settings, index)
    source = FileTelemetrySource.from_folder(settings.telemetry_dir)
    return Agent(
        parts.llm,
        build_tools(source, parts.pipeline),
        now=source.now,
        router=parts.router,
        max_steps=settings.agent_max_steps,
        max_calls_per_step=settings.agent_max_tool_calls_per_step,
        tool_output_chars=settings.agent_tool_output_chars,
        input_judge=settings.input_judge_enabled,
        output_judge=settings.output_judge_enabled,
        judge_llm=openai_llm(
            settings.model_copy(update={"chat_model": settings.guardrail_judge_model})
        ),
    )


__all__ = ["Agent", "build_agent"]
