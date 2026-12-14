"""What every agent tool looks like: a name, a description, a typed input and a typed output.

The tools are plain Python (no LangChain here), so they are easy to unit test. The agent
(app/agent/) turns each one into a LangChain tool, using `input_model`'s JSON schema for the
arguments the model may send.

Tools only READ data. They never execute commands or change anything (see PLAN.md, Safety).
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, ClassVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError


class ToolError(Exception):
    """A tool call the agent can fix (bad arguments, unknown service): the message is shown to
    the model so it can try again."""


class ToolInput(BaseModel):
    """Base for tool inputs: unknown arguments are an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    def summary(self) -> str:
        """One line for people (the response's tools_called, logs); the model gets the JSON."""
        return ""


class Window(ToolOutput):
    """The time range a tool looked at (UTC)."""

    start: AwareDatetime
    end: AwareDatetime

    @classmethod
    def last(cls, now: datetime, minutes: int) -> "Window":
        return cls(start=now - timedelta(minutes=minutes), end=now)


class ToolCallRecord(BaseModel):
    """One tool call made while answering a question (returned as `tools_called`)."""

    id: str  # "T1", "T2", ...: the answer cites tool results by this id
    name: str
    args: dict[str, Any]
    ok: bool
    error: str | None = None  # what the model was told when the call failed
    summary: str
    latency_ms: float
    output: ToolOutput | None = Field(default=None, exclude=True)  # full result, for our code


class Tool[InputT: ToolInput, OutputT: ToolOutput](ABC):
    name: ClassVar[str]
    description: ClassVar[str]  # shown to the model: when to use the tool and what it returns
    input_model: type[InputT]

    @abstractmethod
    def run(self, args: InputT) -> OutputT: ...

    def invoke(self, raw_args: Mapping[str, Any]) -> OutputT:
        """Validate the model's raw arguments, then run. Bad arguments raise ToolError."""
        try:
            args = self.input_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ToolError(f"invalid arguments for {self.name}: {problems}") from exc
        return self.run(args)
