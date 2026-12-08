"""Chat model prices and cost per call.

Prices are USD per 1M tokens, standard tier, copied from https://developers.openai.com/api/docs/pricing
on 2026-12-08. Prices change: update this table (and the date) when they do. A model that is not
listed gets cost `None` ("unknown") in the logs, never a guess.

OpenAI counts cached prompt tokens inside the input tokens, so:

    cost = (input - cached) * input_price + cached * cached_price + output * output_price
"""

import re

from pydantic import BaseModel, ConfigDict, Field

PRICES_CHECKED_ON = "2026-12-08"


class ModelPrice(BaseModel):
    """USD per 1M tokens."""

    model_config = ConfigDict(frozen=True)

    input: float = Field(ge=0)
    cached_input: float = Field(ge=0)
    output: float = Field(ge=0)


PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(input=0.15, cached_input=0.075, output=0.60),
    "gpt-4.1-mini": ModelPrice(input=0.40, cached_input=0.10, output=1.60),
    "gpt-5-mini": ModelPrice(input=0.25, cached_input=0.025, output=2.00),
    "gpt-5-nano": ModelPrice(input=0.05, cached_input=0.005, output=0.40),
}

# The API answers with a dated snapshot name, e.g. "gpt-4o-mini-2024-07-18".
_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def price_for(model: str) -> ModelPrice | None:
    """The price of `model` (dated snapshot names included), or None if not in the table."""
    return PRICES.get(_SNAPSHOT_SUFFIX.sub("", model))


def cost_usd(
    model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0
) -> float | None:
    """Cost of one call in USD, or None if the model's price is unknown."""
    price = price_for(model)
    if price is None:
        return None
    cached = min(cached_tokens, input_tokens)
    return (
        (input_tokens - cached) * price.input
        + cached * price.cached_input
        + output_tokens * price.output
    ) / 1_000_000
