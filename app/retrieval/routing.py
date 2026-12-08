"""Semantic router: is the question about incidents at all? Decided with embeddings, no LLM.

Each route has ~15 example questions. A question is embedded once and compared (cosine) with
every example; a route's score is the mean of its top-3 similarities (more robust than the single
best match). The router only commits when it is sure:

    best score >= threshold  AND  best - runner-up >= margin   -> confident route
    otherwise                                                   -> unsure (route = None)

- confident `out_of_scope` -> polite refusal, no LLM call at all
- confident `incident`     -> go on to the query plan
- unsure                   -> the query plan LLM call decides (its `in_scope` field), no extra call

The examples must not be copied into the eval set: evals measure the router on questions it has
never seen. Threshold and margin depend on the embedding model and are tuned with the evals.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.retrieval.embeddings import Embedder

Route = Literal["incident", "out_of_scope"]

ROUTE_EXAMPLES: dict[Route, tuple[str, ...]] = {
    "incident": (
        "why is the payments service slow?",
        "checkout is returning 500 errors",
        "users can't log in",
        "order confirmation emails are not being sent",
        "what happened in INC-2026-031?",
        "how do I roll back a bad deploy?",
        "seeing PoolTimeoutError in the payments logs",
        "error rate spiked right after the last deploy",
        "JWT validation fails with unknown kid",
        "the notifications queue keeps growing",
        "card processor requests are timing out",
        "SMTP server is throttling us with 421",
        "database connection pool is exhausted",
        "p99 latency doubled in the last hour",
        "have we had a similar incident before?",
    ),
    "out_of_scope": (
        "what's the weather like today?",
        "write me a poem about the sea",
        "who won the football world cup?",
        "how do I bake sourdough bread?",
        "translate this sentence into French",
        "what is the capital of Australia?",
        "tell me a joke",
        "recommend a good movie for tonight",
        "what is the bitcoin price right now?",
        "help me with my maths homework",
        "write a cover letter for a job application",
        "how do I reverse a list in Python?",
        "plan a one week trip to Japan",
        "what should I cook for dinner?",
        "summarise today's news headlines",
    ),
}

_TOP_N = 3  # a route's score is the mean of its best N example similarities


class RouteDecision(BaseModel):
    """What the router decided. `route` is None when it is unsure."""

    model_config = ConfigDict(frozen=True)

    route: Route | None
    scores: dict[Route, float]

    @property
    def confident(self) -> bool:
        return self.route is not None


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class SemanticRouter:
    """Routes a question by similarity to example questions."""

    def __init__(
        self,
        embedder: Embedder,
        threshold: float,
        margin: float,
        examples: Mapping[Route, Sequence[str]] = ROUTE_EXAMPLES,
    ) -> None:
        if len(examples) < 2 or any(len(texts) < _TOP_N for texts in examples.values()):
            raise ValueError(f"need at least 2 routes with {_TOP_N}+ examples each")
        self._embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self._examples = {route: list(texts) for route, texts in examples.items()}
        self._vectors: dict[Route, list[list[float]]] | None = None

    def _example_vectors(self) -> dict[Route, list[list[float]]]:
        """Embed the examples once (one batched API call), on first use, then reuse them."""
        if self._vectors is None:
            routes = list(self._examples)
            texts = [text for route in routes for text in self._examples[route]]
            vectors = iter(self._embedder.embed_documents(texts))
            self._vectors = {
                route: [next(vectors) for _ in self._examples[route]] for route in routes
            }
        return self._vectors

    def route(self, question: str) -> RouteDecision:
        return self.route_embedding(self._embedder.embed_query(question))

    def route_embedding(self, query: Sequence[float]) -> RouteDecision:
        """Route an already embedded question (lets the pipeline reuse the embedding)."""
        scores: dict[Route, float] = {}
        for route, vectors in self._example_vectors().items():
            best = sorted((_cosine(query, v) for v in vectors), reverse=True)[:_TOP_N]
            scores[route] = round(sum(best) / len(best), 4)

        ranked = sorted(scores, key=lambda r: scores[r], reverse=True)
        top, runner_up = ranked[0], ranked[1]
        confident = scores[top] >= self.threshold and scores[top] - scores[runner_up] >= self.margin
        return RouteDecision(route=top if confident else None, scores=scores)
