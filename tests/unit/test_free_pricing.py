"""A rate is free only when nothing it bills has a price."""

from decimal import Decimal

from gateway.core.metered_pricing import calculate_token_cost
from gateway.models.pricing import ModelPricing
from gateway.services.pricing_service import is_free_pricing


def test_a_zero_text_rate_with_a_positive_cache_rate_is_not_free() -> None:
    rate = ModelPricing(
        model_key="openai:cached",
        input_price_per_million=Decimal(0),
        output_price_per_million=Decimal(0),
        cache_read_price_per_million=Decimal(10),
    )

    cost = calculate_token_cost(
        rate, input_tokens=0, output_tokens=0, cache_tokens_included=False, cache_read_tokens=1_000_000
    )

    assert cost > 0
    assert not is_free_pricing(rate)


def test_a_zero_text_rate_with_a_positive_tier_rate_is_not_free() -> None:
    rate = ModelPricing(
        model_key="openai:tiered",
        input_price_per_million=Decimal(0),
        output_price_per_million=Decimal(0),
        pricing_tiers=[{"min_input_tokens": 1_000, "input_price_per_million": 5}],
    )

    cost = calculate_token_cost(rate, input_tokens=2_000, output_tokens=0, cache_tokens_included=False)

    assert cost > 0
    assert not is_free_pricing(rate)


def test_a_zero_text_rate_with_a_priced_image_output_is_not_free() -> None:
    rate = ModelPricing(
        model_key="openai:imager",
        input_price_per_million=Decimal(0),
        output_price_per_million=Decimal(0),
        rates={"text": {"input": {"price": 0}, "output": {"price": 0}}, "image": {"output": {"price": 30}}},
    )

    assert not is_free_pricing(rate)


def test_a_zero_text_rate_with_a_priced_override_is_not_free() -> None:
    rate = ModelPricing(
        model_key="openai:long-context",
        input_price_per_million=Decimal(0),
        output_price_per_million=Decimal(0),
        rates={
            "text": {
                "input": {"price": 0, "overrides": [{"when": {"context": {"gte": 150}}, "price": 4}]},
                "output": {"price": 0},
            }
        },
    )

    assert not is_free_pricing(rate)


def test_a_rate_with_every_price_zero_is_free() -> None:
    rate = ModelPricing(
        model_key="openai:free",
        input_price_per_million=Decimal(0),
        output_price_per_million=Decimal(0),
        cache_read_price_per_million=Decimal(0),
        pricing_tiers=[{"min_input_tokens": 1_000, "input_price_per_million": 0}],
        rates={"text": {"input": {"price": 0}, "output": {"price": 0}}},
    )

    assert is_free_pricing(rate)
