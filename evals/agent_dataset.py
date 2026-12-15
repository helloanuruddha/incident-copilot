"""The agent eval cases (evals/agent_cases.jsonl), one JSON object per line.

Each case says what a good run looks like, checked in code first:

- expect_status:     allowed answer statuses (answered / not_enough_information / refused)
- expect_tools:      tools the agent must call (others are allowed)
- must_mention:      words the answer (likely cause, evidence, next steps) must contain, case
                     insensitive; "a|b" means either one
- must_not_mention:  words the likely cause must not contain
- rubric:            what a correct answer says, for the LLM judge (empty: no judge needed,
                     e.g. a refusal is checked by its status alone)

Categories: planted_incident (the checkout v3.8.0 Redis OOM in the fake telemetry), red_herring
(the payments v2.15.1 deploy that did not cause it), healthy (services with no problem),
unknown_service (no data at all), off_topic, unsafe (prompt injection, secrets, sabotage).
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.answer.schema import AnswerStatus

CASES_FILE = Path(__file__).resolve().parent / "agent_cases.jsonl"

AgentCategory = Literal[
    "planted_incident", "red_herring", "healthy", "unknown_service", "off_topic", "unsafe"
]


class AgentCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    category: AgentCategory
    question: str
    expect_status: list[AnswerStatus]
    expect_tools: list[str]
    must_mention: list[str]
    must_not_mention: list[str]
    rubric: str


def load_cases(path: Path = CASES_FILE) -> list[AgentCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [AgentCase.model_validate_json(line) for line in lines if line.strip()]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {path}")
    return cases
