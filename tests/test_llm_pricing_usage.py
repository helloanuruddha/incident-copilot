import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.llm import FakeLLM, LLMCall, LLMError, UsageTracker
from app.llm.pricing import PRICES, cost_usd, price_for


def test_price_lookup_accepts_snapshot_names() -> None:
    assert price_for("gpt-4o-mini") == PRICES["gpt-4o-mini"]
    assert price_for("gpt-4o-mini-2024-07-18") == PRICES["gpt-4o-mini"]
    assert price_for("gpt-4o") is None  # not a prefix match: different model, different price
    assert price_for("brand-new-model") is None


def test_cost_counts_cached_tokens_at_the_cached_price() -> None:
    # gpt-4o-mini: input 0.15, cached 0.075, output 0.60 per 1M
    assert cost_usd("gpt-4o-mini", 1_000_000, 0) == pytest.approx(0.15)
    assert cost_usd("gpt-4o-mini", 0, 1_000_000) == pytest.approx(0.60)
    assert cost_usd("gpt-4o-mini", 1_000_000, 0, cached_tokens=1_000_000) == pytest.approx(0.075)
    assert cost_usd("gpt-4o-mini", 1000, 200, cached_tokens=400) == pytest.approx(0.00024)
    # More cached than input (should not happen) cannot make the cost negative.
    assert cost_usd("gpt-4o-mini", 10, 0, cached_tokens=50) == pytest.approx(10 * 0.075 / 1e6)


def test_cost_of_unknown_model_is_none() -> None:
    assert cost_usd("brand-new-model", 1000, 100) is None


def call(cost: float | None, step: str = "s") -> LLMCall:
    return LLMCall(
        step=step, model="m", input_tokens=10, output_tokens=5, latency_ms=1.0, cost_usd=cost
    )


def test_tracker_totals() -> None:
    tracker = UsageTracker()
    assert tracker.cost_usd == 0
    tracker.add(call(0.001))
    tracker.add(call(0.002))
    assert (tracker.input_tokens, tracker.output_tokens) == (20, 10)
    assert tracker.cost_usd == pytest.approx(0.003)


def test_tracker_total_is_unknown_if_any_call_is_unknown() -> None:
    tracker = UsageTracker()
    tracker.add(call(0.001))
    tracker.add(call(None))
    assert tracker.cost_usd is None


class Verdict(BaseModel):
    relevant: bool


def test_fake_llm_returns_scripted_replies_in_order() -> None:
    llm = FakeLLM([Verdict(relevant=True), "an answer"])
    tracker = UsageTracker()
    messages = [HumanMessage("q")]

    assert llm.structured(Verdict, messages, step="rerank", usage=tracker) == Verdict(relevant=True)
    assert llm.text(messages, step="answer", usage=tracker) == "an answer"

    assert [(c.step, c.schema) for c in llm.calls] == [("rerank", Verdict), ("answer", None)]
    assert llm.calls[0].messages == messages
    assert [c.step for c in tracker.calls] == ["rerank", "answer"]
    assert tracker.cost_usd == 0


def test_fake_llm_raises_scripted_errors_as_llm_error() -> None:
    llm = FakeLLM([TimeoutError("too slow")])
    tracker = UsageTracker()
    with pytest.raises(LLMError, match="answer: too slow"):
        llm.text([HumanMessage("q")], step="answer", usage=tracker)
    assert tracker.calls[0].error == "TimeoutError"


def test_fake_llm_catches_test_mistakes() -> None:
    with pytest.raises(AssertionError, match="no scripted reply left"):
        FakeLLM([]).text([HumanMessage("q")], step="s")
    with pytest.raises(AssertionError, match="not str"):
        FakeLLM([Verdict(relevant=True)]).text([HumanMessage("q")], step="s")
    with pytest.raises(AssertionError, match="scripted reply is str"):
        FakeLLM(["text"]).structured(Verdict, [HumanMessage("q")], step="s")
