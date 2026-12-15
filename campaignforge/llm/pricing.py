"""Per-model prices. Prices are DATA that changes over time, so they live in one table."""
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from campaignforge.llm.types import Usage


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_per_million: float = Field(ge=0)   # USD per 1,000,000 prompt tokens
    output_per_million: float = Field(ge=0)  # USD per 1,000,000 completion tokens
    source: str


# Keyed by (provider, model). Add a row for every model you use.
PRICES: dict[tuple[str, str], ModelPrice] = {
    ("gemini", "gemini-3.5-flash-lite"): ModelPrice(
        input_per_million=0.30,
        output_per_million=2.50,
        source=(
            "eesel.ai blog, July 2026, which cites Google's pricing page. UNVERIFIED: "
            "confirm at https://ai.google.dev/gemini-api/docs/pricing"
        ),
    ),
    ("anthropic", "claude-sonnet-5-5"): ModelPrice(
        input_per_million=2.00,
        output_per_million=10.00,
        source=(
            "platform.claude.com/docs/en/models/sonnet-5-5/overview, checked 2026-12-15. "
            "Cache writes/reads are billed differently; this table prices them as input."
        ),
    ),
}


def estimate_cost(
    provider: str,
    model: str,
    usage: Usage,
    prices: Mapping[tuple[str, str], ModelPrice] | None = None,
) -> float | None:
    """Equivalent paid cost in USD, or None if we have no price for this model.
    (On a free tier you are not actually charged; this is what it would cost.)"""
    table = PRICES if prices is None else prices
    price = table.get((provider, model))
    if price is None:
        return None
    return (
        usage.prompt_tokens / 1_000_000 * price.input_per_million
        + usage.completion_tokens / 1_000_000 * price.output_per_million
    )