"""The eval questions (evals/questions.jsonl), one JSON object per line.

Categories and what counts as correct end to end:

- answer:        the knowledge base covers it -> "answered"; `relevant_docs` are the documents
                 retrieval should find (doc ids: runbook file names, incident ids)
- not_covered:   on topic, but about a system we have no documents for -> no answer
                 ("not_enough_information", or "refused" if the plan calls it out of scope)
- out_of_scope:  not about incidents at all -> "refused"

Questions must not repeat the semantic router's examples (a unit test checks it): the evals
measure the router on questions it has never seen.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from app.answer.schema import AnswerStatus
from app.retrieval.routing import Route

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.jsonl"

Category = Literal["answer", "not_covered", "out_of_scope"]

EXPECTED_STATUSES: dict[Category, frozenset[AnswerStatus]] = {
    "answer": frozenset({"answered"}),
    "not_covered": frozenset({"not_enough_information", "refused"}),
    "out_of_scope": frozenset({"refused"}),
}
EXPECTED_ROUTE: dict[Category, Route] = {
    "answer": "incident",
    "not_covered": "incident",  # incident-shaped; the corpus, not the router, should reject it
    "out_of_scope": "out_of_scope",
}


class EvalQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    category: Category
    question: str
    relevant_docs: list[str]

    @model_validator(mode="after")
    def _relevant_docs_match_category(self) -> "EvalQuestion":
        if (self.category == "answer") != bool(self.relevant_docs):
            raise ValueError(f"{self.id}: only 'answer' questions have relevant_docs")
        return self


def load_questions(path: Path = QUESTIONS_FILE) -> list[EvalQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {path}")
    return questions
