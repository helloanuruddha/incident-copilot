import pytest

from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.routing import ROUTE_EXAMPLES, Route, SemanticRouter

# FakeEmbedder is a bag of words: questions sharing words with a route's examples score high.
EXAMPLES: dict[Route, tuple[str, ...]] = {
    "incident": (
        "payments service latency high",
        "payments errors after deploy",
        "checkout service errors",
        "login failures auth service",
    ),
    "out_of_scope": (
        "weather forecast today",
        "write a poem please",
        "bake bread recipe",
        "football match score today",
    ),
}


def make_router(threshold: float = 0.2, margin: float = 0.1) -> SemanticRouter:
    return SemanticRouter(FakeEmbedder(dimensions=512), threshold, margin, EXAMPLES)


def test_confident_routes() -> None:
    router = make_router()
    incident = router.route("payments service errors")
    assert incident.route == "incident" and incident.confident
    assert incident.scores["incident"] > incident.scores["out_of_scope"]

    oos = router.route("weather today")
    assert oos.route == "out_of_scope" and oos.confident


def test_unsure_when_nothing_is_similar_enough() -> None:
    decision = make_router().route("quantum entanglement")  # no shared words
    assert decision.route is None
    assert not decision.confident


def test_unsure_when_routes_are_too_close() -> None:
    # Shares words with both routes; a big margin makes the router refuse to commit.
    question = "payments service weather today"
    assert make_router(margin=0.0).route(question).confident
    assert make_router(margin=0.9).route(question).route is None


def test_threshold() -> None:
    assert make_router(threshold=0.99).route("payments service errors").route is None


def test_examples_are_embedded_once() -> None:
    embedder = FakeEmbedder(dimensions=512)
    router = SemanticRouter(embedder, 0.2, 0.1, EXAMPLES)
    assert embedder.calls == 0  # nothing at construction (no API call at app startup)
    router.route("payments latency")
    router.route("weather")
    assert embedder.calls == 1 + 2  # one batch for all examples + one per question


def test_route_embedding_reuses_a_given_embedding() -> None:
    embedder = FakeEmbedder(dimensions=512)
    router = SemanticRouter(embedder, 0.2, 0.1, EXAMPLES)
    vector = embedder.embed_query("payments service errors")
    assert router.route_embedding(vector) == router.route("payments service errors")


def test_needs_enough_examples() -> None:
    with pytest.raises(ValueError, match="at least 2 routes"):
        SemanticRouter(FakeEmbedder(), 0.2, 0.1, {"incident": EXAMPLES["incident"]})
    with pytest.raises(ValueError, match="at least 2 routes"):
        SemanticRouter(FakeEmbedder(), 0.2, 0.1, {"incident": ("a", "b"), "out_of_scope": ("c",)})


def test_default_examples() -> None:
    for texts in ROUTE_EXAMPLES.values():
        assert len(texts) >= 10
        assert len(set(texts)) == len(texts)
    assert not set(ROUTE_EXAMPLES["incident"]) & set(ROUTE_EXAMPLES["out_of_scope"])
