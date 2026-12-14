"""Unit tests for the cost of a request, as ``calculate_metered_cost`` totals it.

These pin the cache-token pricing model, which follows the models.dev dataset
this project already uses: the input/prompt token count is the grand total that
*includes* cache reads and writes, and each physical token is charged once.

Providers report cache tokens two ways, distinguished by
``GatewayUsage.cache_tokens_in_prompt``:

* OpenAI / Gemini: ``cache_read_tokens`` is already a subset of ``prompt_tokens``
  (``cache_tokens_in_prompt=True``). The cached portion is discounted, re-priced
  at the cache-read rate instead of the full input rate.
* Anthropic: ``cache_read_tokens`` / ``cache_write_tokens`` are separate from
  ``prompt_tokens`` (``cache_tokens_in_prompt=False``), so they are folded into
  the total and billed additively.

When a cache rate is not configured, those tokens stay in the uncached-input
bucket and are billed at the full input rate rather than dropped.

Every expectation is exact ``Decimal`` arithmetic, because the cost path is
(mozilla-ai/otari#661): ``_usd`` spells a meter charge the way the core computes
it, and the settled total is that sum rounded half-up to the micro-dollar.
"""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from any_llm.types.completion import CompletionUsage
from pydantic import ValidationError

from gateway.core.metered_pricing import COST_QUANTUM, calculate_metered_cost, calculate_token_cost
from gateway.core.settings.pricing import PricingConfig, PricingTierConfig
from gateway.core.usage import GatewayUsage
from gateway.models.pricing import ModelPricing
from gateway.services.pricing_service import default_model_pricing


def _usd(tokens: int, rate_per_million: str) -> Decimal:
    """One meter's exact charge: tokens at a USD-per-million rate."""
    return Decimal(tokens) * Decimal(rate_per_million) / Decimal(1_000_000)


def _compute_cost(pricing: ModelPricing, usage: CompletionUsage) -> Decimal:
    """The settled total, without the meters and breakdown that come with it."""
    cost, _, _ = calculate_metered_cost(pricing, usage)
    return cost


def _pricing(**overrides: float | None) -> ModelPricing:
    defaults: dict[str, Any] = {
        "model_key": "openai:gpt-4",
        "input_price_per_million": 30.0,
        "output_price_per_million": 60.0,
        "cache_read_price_per_million": None,
        "cache_write_price_per_million": None,
    }
    defaults.update(overrides)
    return ModelPricing(**defaults)


# ---------------------------------------------------------------------------
# No cache pricing configured: behaves as before
# ---------------------------------------------------------------------------


def test_no_cache_pricing_uses_plain_rates() -> None:
    """Without cache rates, cost is prompt + completion only (unchanged)."""
    pricing = _pricing()
    usage = GatewayUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    cost = _compute_cost(pricing, usage)
    expected = _usd(1000, "30.0") + _usd(500, "60.0")
    assert cost == expected


def test_no_cache_pricing_with_openai_cache_tokens_billed_at_input_rate() -> None:
    """OpenAI cache reads with no cache rate stay inside prompt_tokens and are
    billed at the full input rate (no discount, no double count)."""
    pricing = _pricing()
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=0,
    )
    cost = _compute_cost(pricing, usage)
    expected = _usd(1000, "30.0") + _usd(500, "60.0")
    assert cost == expected


def test_no_cache_pricing_anthropic_cache_tokens_billed_at_input_rate() -> None:
    """Anthropic cache reads/writes with no cache rate are folded into the total
    and billed at the input rate (real input tokens, never free)."""
    pricing = _pricing()
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=100,
        cache_tokens_in_prompt=False,
    )
    cost = _compute_cost(pricing, usage)
    # total input = 1000 + 400 + 100 = 1500, all at the input rate
    expected = _usd(1500, "30.0") + _usd(500, "60.0")
    assert cost == expected


# ---------------------------------------------------------------------------
# OpenAI / Gemini: cache_read is a subset of prompt_tokens (discounted)
# ---------------------------------------------------------------------------


def test_openai_cache_read_discounted_not_double_counted() -> None:
    """Cached tokens are re-priced at the cache-read rate, not the input rate."""
    pricing = _pricing(cache_read_price_per_million=5.0)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=0,
    )
    cost = _compute_cost(pricing, usage)
    # 600 non-cached at full input rate + 400 cached at discount rate
    expected = _usd(600, "30.0") + _usd(500, "60.0") + _usd(400, "5.0")
    assert cost == expected


def test_openai_cache_read_zero_tokens_no_discount() -> None:
    """When cache_read_tokens is 0, no discount is applied even if rate is set."""
    pricing = _pricing(cache_read_price_per_million=5.0)
    usage = GatewayUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    cost = _compute_cost(pricing, usage)
    expected = _usd(1000, "30.0") + _usd(500, "60.0")
    assert cost == expected


def test_openai_cache_read_with_cache_write_price_ignored() -> None:
    """cache_write_price is irrelevant when cache_write_tokens is 0."""
    pricing = _pricing(cache_read_price_per_million=5.0, cache_write_price_per_million=15.0)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=0,
    )
    cost = _compute_cost(pricing, usage)
    # Same as test_openai_cache_read_discounted_not_double_counted; cache_write_price unused
    expected = _usd(600, "30.0") + _usd(500, "60.0") + _usd(400, "5.0")
    assert cost == expected


# ---------------------------------------------------------------------------
# Anthropic: cache_read / cache_write are separate from prompt_tokens (additive)
# ---------------------------------------------------------------------------


def test_anthropic_cache_read_and_write_additive() -> None:
    """Anthropic cache tokens are billed as extra charges on top of prompt."""
    pricing = _pricing(cache_read_price_per_million=0.75, cache_write_price_per_million=3.0)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=100,
        cache_tokens_in_prompt=False,
    )
    cost = _compute_cost(pricing, usage)
    expected = (
        _usd(1000, "30.0")  # uncached prompt input
        + _usd(500, "60.0")  # completion
        + _usd(400, "0.75")  # cache read
        + _usd(100, "3.0")  # cache write
    )
    assert cost == expected


def test_anthropic_cache_read_only_is_positive_and_additive() -> None:
    """Regression: a warm-cache Anthropic turn (cache read hit, no new write) is
    the common multi-turn case. cache_write is 0, but the charge must still be
    additive and strictly positive, never the negative cost the old
    ``cache_write > 0`` heuristic produced by discounting cache reads against a
    prompt that never included them."""
    pricing = _pricing(cache_read_price_per_million=0.30)
    usage = GatewayUsage(
        prompt_tokens=100,
        completion_tokens=200,
        total_tokens=10300,
        cache_read_tokens=10000,
        cache_write_tokens=0,
        cache_tokens_in_prompt=False,
    )
    cost = _compute_cost(pricing, usage)
    expected = (
        _usd(100, "30.0")  # uncached prompt input
        + _usd(200, "60.0")  # completion
        + _usd(10000, "0.30")  # cache read (additive, discounted rate)
    )
    assert cost == expected
    assert cost > 0


def test_anthropic_cache_write_without_read_rate_falls_back_to_input() -> None:
    """cache_write billed at its rate; cache_read with no rate falls back to the
    input rate (folded into the uncached total, not dropped)."""
    pricing = _pricing(cache_write_price_per_million=3.0)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=100,
        cache_tokens_in_prompt=False,
    )
    cost = _compute_cost(pricing, usage)
    # total input = 1500; cache_write (100) priced at its rate, pulled out of the
    # uncached bucket; cache_read (400) has no rate so stays at the input rate.
    expected = _usd(1400, "30.0") + _usd(500, "60.0") + _usd(100, "3.0")
    assert cost == expected


def test_anthropic_cache_read_without_write_rate_falls_back_to_input() -> None:
    """cache_read billed at its rate; cache_write with no rate falls back to the
    input rate."""
    pricing = _pricing(cache_read_price_per_million=0.75)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        cache_read_tokens=400,
        cache_write_tokens=100,
        cache_tokens_in_prompt=False,
    )
    cost = _compute_cost(pricing, usage)
    # total input = 1500; cache_read (400) priced at its rate; cache_write (100)
    # has no rate so stays at the input rate.
    expected = _usd(1100, "30.0") + _usd(500, "60.0") + _usd(400, "0.75")
    assert cost == expected


def test_malformed_cache_counts_lose_their_discount_never_go_negative() -> None:
    """A broken OpenAI-shape payload where cached tokens exceed prompt_tokens must
    not drive the uncached remainder negative (which would credit the budget).

    The reconciled core drops the cache attribution entirely rather than clamping
    each bucket, so the whole prompt bills at the input rate: a payload that
    contradicts itself loses the discount it cannot substantiate. It over-charges
    against the cache rate and never under-charges, and cost stays >= 0."""
    pricing = _pricing(cache_read_price_per_million=5.0, cache_write_price_per_million=15.0)
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        cache_read_tokens=5000,  # nonsense: larger than prompt_tokens
        cache_write_tokens=5000,
        cache_tokens_in_prompt=True,  # OpenAI shape: cache is supposed to be a subset
    )
    cost = _compute_cost(pricing, usage)
    # No cache attribution survives, so all 1000 prompt tokens bill as fresh input.
    expected = _usd(1000, "30.0")
    assert cost == expected
    assert cost >= 0


def test_convention_flag_drives_discount_vs_additive() -> None:
    """The same token counts price differently by convention: OpenAI discounts
    the cached subset of the prompt, Anthropic adds the cache on top."""
    pricing = _pricing(cache_read_price_per_million=5.0)
    kwargs: dict[str, Any] = dict(
        prompt_tokens=1000, completion_tokens=0, total_tokens=1400, cache_read_tokens=400, cache_write_tokens=0
    )
    openai_cost = _compute_cost(pricing, GatewayUsage(**kwargs, cache_tokens_in_prompt=True))
    anthropic_cost = _compute_cost(pricing, GatewayUsage(**kwargs, cache_tokens_in_prompt=False))
    # OpenAI: 600 input + 400 cache-read. Anthropic: 1000 input + 400 cache-read.
    assert openai_cost == _usd(600, "30.0") + _usd(400, "5.0")
    assert anthropic_cost == _usd(1000, "30.0") + _usd(400, "5.0")
    assert anthropic_cost > openai_cost


def test_context_pricing_tier_is_a_whole_request_cliff() -> None:
    pricing = _pricing(cache_read_price_per_million=5.0)
    pricing.pricing_tiers = [
        {
            "min_input_tokens": 200_000,
            "input_price_per_million": 60.0,
            "output_price_per_million": 120.0,
            "cache_read_price_per_million": 10.0,
        }
    ]
    usage = GatewayUsage(
        prompt_tokens=250_000,
        completion_tokens=1_000,
        total_tokens=251_000,
        cache_read_tokens=100_000,
    )

    cost = _compute_cost(pricing, usage)

    assert cost == _usd(150_000, "60.0") + _usd(1_000, "120.0") + _usd(100_000, "10.0")


def test_anthropic_1h_cache_write_bills_at_twice_the_input_rate() -> None:
    """Haiku 5.5's catalog rates: $0.10/M input, $0.125/M for a 5m write. Anthropic bills a 1h write at 2x input."""
    pricing = _pricing(input_price_per_million=0.10, output_price_per_million=0.50, cache_write_price_per_million=0.125)
    pricing.model_key = "anthropic:claude-haiku-5-5"
    usage = GatewayUsage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=4_000,
        cache_write_tokens=4_000,
        cache_write_1h_tokens=4_000,
        cache_tokens_in_prompt=False,
    )

    cost = _compute_cost(pricing, usage)

    assert cost == _usd(4_000, "0.20")


def test_a_1h_cache_write_on_a_model_that_is_not_claude_bills_at_the_cache_write_rate() -> None:
    pricing = _pricing(cache_write_price_per_million=3.75)
    usage = GatewayUsage(
        prompt_tokens=1_000,
        completion_tokens=0,
        total_tokens=1_100,
        cache_write_tokens=300,
        cache_write_1h_tokens=100,
        cache_tokens_in_prompt=False,
    )

    cost = _compute_cost(pricing, usage)

    assert cost == _usd(1_000, "30.0") + _usd(300, "3.75")


def test_anthropic_1h_cache_write_follows_a_free_cache_write_rate() -> None:
    pricing = _pricing(cache_write_price_per_million=0)
    pricing.model_key = "anthropic:claude-haiku-5-5"
    usage = GatewayUsage(
        prompt_tokens=1_000,
        completion_tokens=0,
        total_tokens=1_100,
        cache_write_tokens=100,
        cache_write_1h_tokens=100,
        cache_tokens_in_prompt=False,
    )

    assert _compute_cost(pricing, usage) == _usd(1_000, "30.0")


# ---------------------------------------------------------------------------
# Plain CompletionUsage (OpenAI-style fallback via prompt_tokens_details)
# ---------------------------------------------------------------------------


def test_plain_completion_usage_uses_fallback_cache_read() -> None:
    """A plain CompletionUsage with prompt_tokens_details.cached_tokens is
    treated as OpenAI-style (subset of prompt, discounted)."""
    from any_llm.types.completion import PromptTokensDetails

    pricing = _pricing(cache_read_price_per_million=5.0)
    usage = CompletionUsage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=400),
    )
    cost = _compute_cost(pricing, usage)
    expected = _usd(600, "30.0") + _usd(500, "60.0") + _usd(400, "5.0")
    assert cost == expected


# ---------------------------------------------------------------------------
# PricingConfig schema: cache fields are optional and default to None
# ---------------------------------------------------------------------------


def test_pricing_config_cache_fields_default_to_none() -> None:
    config = PricingConfig(input_price_per_million=30.0, output_price_per_million=60.0)
    assert config.cache_read_price_per_million is None
    assert config.cache_write_price_per_million is None


def test_pricing_config_accepts_cache_rates() -> None:
    config = PricingConfig(
        input_price_per_million=30.0,
        output_price_per_million=60.0,
        cache_read_price_per_million=5.0,
        cache_write_price_per_million=15.0,
    )
    assert config.cache_read_price_per_million == 5.0
    assert config.cache_write_price_per_million == 15.0


def test_pricing_config_rejects_negative_cache_rate() -> None:
    with pytest.raises(ValidationError):
        PricingConfig(
            input_price_per_million=30.0,
            output_price_per_million=60.0,
            cache_read_price_per_million=-1.0,
        )


def test_pricing_config_rejects_tier_without_rate_override() -> None:
    with pytest.raises(ValidationError, match="pricing tier must override at least one price field"):
        PricingConfig(
            input_price_per_million=1,
            output_price_per_million=2,
            pricing_tiers=[PricingTierConfig(min_input_tokens=200_000)],
        )


_RATE_COLUMNS = (
    "input_price_per_million",
    "output_price_per_million",
    "cache_read_price_per_million",
    "cache_write_price_per_million",
)
_CATALOG_MODELS = (
    ("openai", "gpt-4o"),
    ("openai", "gpt-4o-mini"),
    ("openai", "text-embedding-3-small"),
    ("anthropic", "claude-sonnet-4-5"),
    ("google", "gemini-2.5-pro"),
    ("deepseek", "deepseek-v4-flash"),
    ("mistral", "mistral-large-latest"),
)
_USAGE_SHAPES = (
    {"input_tokens": 1_000, "output_tokens": 500, "cache_tokens_included": True},
    {
        "input_tokens": 250_000,
        "output_tokens": 3_137,
        "cache_read_tokens": 199_999,
        "cache_tokens_included": True,
    },
    {
        "input_tokens": 7_919,
        "output_tokens": 1_013,
        "cache_read_tokens": 40_009,
        "cache_write_tokens": 5_003,
        "cache_write_1h_tokens": 1_009,
        "cache_tokens_included": False,
    },
)


def _catalog_rates() -> list[tuple[str, dict[str, Any]]]:
    as_of = datetime.now(UTC)
    stored: list[tuple[str, dict[str, Any]]] = []
    for provider, model in _CATALOG_MODELS:
        pricing = default_model_pricing(provider, model, as_of)
        assert pricing is not None, f"{provider}:{model} is no longer in the models.dev catalog"
        rates = {field: getattr(pricing, field) for field in _RATE_COLUMNS}
        stored.append(
            (
                f"{provider}:{model}",
                {
                    **{field: (None if value is None else float(value)) for field, value in rates.items()},
                    "pricing_tiers": pricing.pricing_tiers or [],
                },
            )
        )
    return stored


def _float_era_cost(rates: dict[str, Any], tiers: list[dict[str, Any]], **usage: Any) -> float:
    included = usage["cache_tokens_included"]
    prompt = usage["input_tokens"]
    completion = usage["output_tokens"]
    cache_read = usage.get("cache_read_tokens", 0)
    cache_write = usage.get("cache_write_tokens", 0)
    if included:
        cache_read = min(cache_read, prompt)
        cache_write = min(cache_write, prompt - cache_read)
        total_input = prompt
    else:
        total_input = prompt + cache_read + cache_write

    effective = dict(rates)
    applicable = [tier for tier in tiers if int(tier.get("min_input_tokens", 0)) <= total_input]
    if applicable:
        winner = max(applicable, key=lambda tier: int(tier["min_input_tokens"]))
        for field in _RATE_COLUMNS:
            if winner.get(field) is not None:
                effective[field] = float(winner[field])

    read_rate = effective["cache_read_price_per_million"]
    write_rate = effective["cache_write_price_per_million"]

    fresh = total_input
    cost = 0.0
    if read_rate is not None:
        fresh -= cache_read
        cost += cache_read * read_rate / 1_000_000
    if write_rate is not None:
        fresh -= cache_write
        cost += cache_write * write_rate / 1_000_000
    cost += fresh * effective["input_price_per_million"] / 1_000_000
    cost += completion * effective["output_price_per_million"] / 1_000_000
    return float(cost)


@pytest.mark.parametrize("usage", _USAGE_SHAPES, ids=("plain", "cached_inclusive", "cached_additive"))
def test_stored_rates_reprice_to_the_same_amount(usage: dict[str, Any]) -> None:
    """Every catalog rate prices a request within half a micro-dollar of the float-era calculation."""
    tolerance = COST_QUANTUM / 2

    for model_key, stored in _catalog_rates():
        rates = {field: stored[field] for field in _RATE_COLUMNS}
        tiers = stored["pricing_tiers"]
        pricing = type(
            "StoredPricing",
            (),
            {
                **{field: (None if value is None else Decimal(str(value))) for field, value in rates.items()},
                "pricing_tiers": tiers,
            },
        )

        repriced = calculate_token_cost(pricing, **usage)
        before = Decimal(str(_float_era_cost(rates, tiers, **usage)))

        assert abs(repriced - before) <= tolerance, f"{model_key} repriced {before} as {repriced}"
