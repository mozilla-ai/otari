"""The models.dev price index: parsing, matching order, tiers and as_of generations."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from gateway.services.pricing import (
    ModelsDevPriceIndex,
    PriceGeneration,
    PriceTimeline,
    parse_rate,
    resolve_as_of,
    select_generation,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "models_dev_mini.json"


@pytest.fixture(scope="module")
def raw() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text())
    return data


@pytest.fixture(scope="module")
def index(raw: dict[str, Any]) -> ModelsDevPriceIndex:
    return ModelsDevPriceIndex.from_document(raw)


def test_parses_rates_metadata_and_reference(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("anthropic", "claude-sonnet-4-5")
    assert price is not None
    assert (price.input, price.output, price.cache_read, price.cache_write) == (
        Decimal("3"),
        Decimal("15"),
        Decimal("0.3"),
        Decimal("3.75"),
    )
    assert price.context_window == 200000
    assert price.model_name == "Claude Sonnet 4.5"
    assert price.provider_name == "Anthropic"
    assert price.provider_doc == "https://docs.anthropic.com/en/docs/about-claude/models"
    assert price.reference == "models.dev:anthropic/claude-sonnet-4-5"
    assert price.pricing_tiers() == []


def test_rates_are_exact_decimals(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("amazon-bedrock", "us.anthropic.claude-sonnet-4-20250514-v1:0")
    assert price is not None
    assert price.input == Decimal("3.3")
    assert price.cache_write == Decimal("4.125")


def test_missing_output_stays_none(raw: dict[str, Any]) -> None:
    raw = json.loads(json.dumps(raw))
    del raw["openai"]["models"]["gpt-4.1"]["cost"]["output"]
    price = ModelsDevPriceIndex.from_document(raw).resolve("openai", "gpt-4.1")
    assert price is not None
    assert price.input == Decimal("2")
    assert price.output is None


def test_model_without_cost_resolves_unpriced(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("openai", "gpt-image-1")
    assert price is not None
    assert not price.priced
    assert price.input is None
    assert price.context_window is None


def test_deprecated_status_still_prices(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("openai", "gpt-4")
    assert price is not None
    assert price.input == Decimal("30")


def test_context_tiers_map_to_pricing_tiers_sorted(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("deepinfra", "Qwen/Qwen3.7-Max")
    assert price is not None
    assert price.pricing_tiers() == [
        {
            "min_input_tokens": 32000,
            "input_price_per_million": 5.0,
            "output_price_per_million": 15.0,
            "cache_read_price_per_million": 1.0,
        },
        {
            "min_input_tokens": 128000,
            "input_price_per_million": 6.25,
            "output_price_per_million": 18.5,
            "cache_read_price_per_million": 1.25,
        },
    ]


def test_non_context_tier_types_are_ignored_and_over_200k_ignored_beside_context_tiers(
    index: ModelsDevPriceIndex, raw: dict[str, Any]
) -> None:
    price = index.resolve("anthropic", "claude-haiku-5-5")
    assert price is not None
    assert [t["min_input_tokens"] for t in price.pricing_tiers()] == [100000]
    assert price.pricing_tiers()[0]["cache_write_price_per_million"] == 0.625

    raw = json.loads(json.dumps(raw))
    raw["google"]["models"]["gemini-2.5-pro"]["cost"]["tiers"] = [
        {"tier": {"type": "context", "size": 100000}, "input": 9}
    ]
    both = ModelsDevPriceIndex.from_document(raw).resolve("google", "gemini-2.5-pro")
    assert both is not None
    assert [t["min_input_tokens"] for t in both.pricing_tiers()] == [100000]


def test_context_over_200k_alone_is_one_tier(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("google", "gemini-2.5-pro")
    assert price is not None
    assert price.pricing_tiers() == [
        {
            "min_input_tokens": 200000,
            "input_price_per_million": 2.5,
            "output_price_per_million": 15.0,
            "cache_read_price_per_million": 0.25,
        }
    ]


def test_provider_scoped_exact_wins_over_other_providers(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("togetherai", "meta-llama/Llama-3.3-70B-Instruct")
    assert price is not None
    assert price.provider_id == "togetherai"
    assert price.input == Decimal("0.88")


def test_provider_alias_maps_to_models_dev_id(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("together", "meta-llama/Llama-3.3-70B-Instruct")
    assert price is not None
    assert price.provider_id == "togetherai"


def test_implementation_behind_instance_is_scoped_before_fallback(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("aws-prod", "anthropic.claude-sonnet-4-20250514-v1:0", implementation="bedrock")
    assert price is not None
    assert price.provider_id == "amazon-bedrock"
    assert price.input == Decimal("3")


def test_implementation_beats_unambiguous_agnostic_match(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("my-bedrock", "anthropic.claude-sonnet-4-20250514-v1:0", implementation="bedrock")
    assert price is not None
    assert price.provider_id == "amazon-bedrock"


@pytest.mark.parametrize(
    ("selector", "provider_id", "input_rate"),
    [
        ("meta-llama/Llama-3.3-70B-Instruct:together", "togetherai", "0.88"),
        ("meta-llama/Llama-3.3-70B-Instruct:groq", None, None),
        ("meta-llama/Llama-3.3-70B-Instruct:cheapest", None, None),
    ],
)
def test_huggingface_pinned_backend(
    index: ModelsDevPriceIndex, selector: str, provider_id: str | None, input_rate: str | None
) -> None:
    price = index.resolve("huggingface", selector)
    if provider_id is None:
        assert price is None
    else:
        assert price is not None
        assert price.provider_id == provider_id
        assert price.input == Decimal(str(input_rate))


def test_huggingface_backend_via_implementation(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("hf-prod", "meta-llama/Llama-3.3-70B-Instruct:together", implementation="huggingface")
    assert price is not None
    assert price.provider_id == "togetherai"


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-4-5", "anthropic:claude-sonnet-4-5"])
def test_an_otari_provider_prices_a_vendor_prefixed_id_from_the_vendor(index: ModelsDevPriceIndex, model: str) -> None:
    price = index.resolve("otari-ai", model, implementation="otari")
    assert price is not None
    assert price.reference == "models.dev:anthropic/claude-sonnet-4-5"


def test_a_vendor_prefixed_id_is_not_split_for_any_other_provider(index: ModelsDevPriceIndex) -> None:
    assert index.resolve("openai-eu", "anthropic:claude-sonnet-4-5", implementation="openai") is None


def test_an_otari_provider_does_not_price_a_model_its_vendor_does_not_list(index: ModelsDevPriceIndex) -> None:
    assert index.resolve("otari-ai", "anthropic/no-such-model", implementation="otari") is None


def test_huggingface_unpinned_uses_the_router_listing(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("huggingface", "meta-llama/Llama-3.3-70B-Instruct")
    assert price is not None
    assert price.provider_id == "huggingface"


@pytest.mark.parametrize(
    ("model", "expected_id"),
    [
        ("us.anthropic.claude-sonnet-4-20250514-v1:0", "us.anthropic.claude-sonnet-4-20250514-v1:0"),
        ("eu.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic.claude-sonnet-4-20250514-v1:0"),
        ("global.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic.claude-sonnet-4-20250514-v1:0"),
        ("anthropic.claude-sonnet-4-20250514", "anthropic.claude-sonnet-4-20250514-v1:0"),
        ("apac.anthropic.claude-3-haiku-20240307-v1:0", "anthropic.claude-3-haiku-20240307-v1:0"),
        ("amazon.nova-pro-v1:0", "eu.amazon.nova-pro"),
        ("amazon.nova-lite", "amazon.nova-lite-v1:0"),
        ("us.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0"),
    ],
)
def test_bedrock_id_normalization(index: ModelsDevPriceIndex, model: str, expected_id: str) -> None:
    price = index.resolve("bedrock", model)
    assert price is not None
    assert (price.provider_id, price.model_id) == ("amazon-bedrock", expected_id)


def test_agnostic_match_answers_when_name_is_unambiguous(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("unknown-gateway", "gpt-4.1")
    assert price is not None
    assert price.provider_id == "openai"


def test_agnostic_match_with_no_provider(index: ModelsDevPriceIndex) -> None:
    price = index.resolve(None, "gpt-4.1")
    assert price is not None
    assert price.reference == "models.dev:openai/gpt-4.1"


def test_agnostic_match_is_case_insensitive(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("x", "GPT-4.1")
    assert price is not None
    assert price.model_id == "gpt-4.1"


def test_agnostic_match_same_price_across_providers_is_unambiguous(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("x", "shared/same-price")
    assert price is not None
    assert price.provider_id == "groq"


def test_agnostic_match_differing_prices_is_ambiguous(index: ModelsDevPriceIndex) -> None:
    assert index.resolve("x", "shared/diff-price") is None
    assert index.resolve("x", "meta-llama/Llama-3.3-70B-Instruct") is None


def test_agnostic_match_by_canonical_model_id(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("x", "anthropic/claude-sonnet-4-5")
    assert price is not None
    assert price.provider_id == "anthropic"


def test_agnostic_match_by_canonical_tail_with_differing_prices_is_ambiguous(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("x", "claude-sonnet-4")
    assert price is None


def test_vendor_prefixed_id_priced_under_vendor(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("some-aggregator", "anthropic.claude-sonnet-4-5")
    assert price is not None
    assert price.provider_id == "anthropic"


def test_vendor_prefixed_id_behind_region_prefix(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("some-aggregator", "us.openai.gpt-4.1")
    assert price is not None
    assert price.provider_id == "openai"


def test_unknown_model_is_none(index: ModelsDevPriceIndex) -> None:
    assert index.resolve("openai", "no-such-model") is None
    assert index.resolve(None, "no.such.model") is None


def test_malformed_catalog_entries_are_skipped() -> None:
    index = ModelsDevPriceIndex.from_document(
        {
            "a": "nope",
            "b": {"id": "b", "models": []},
            "c": {
                "id": "c",
                "models": {"m": {"id": "m", "cost": {"input": "x", "output": -1, "tiers": "bad"}}, "n": 3},
            },
        }
    )
    price = index.resolve("c", "m")
    assert price is not None
    assert not price.priced
    assert len(index) == 1


def test_index_is_immutable(index: ModelsDevPriceIndex) -> None:
    price = index.resolve("openai", "gpt-4.1")
    assert price is not None
    with pytest.raises(AttributeError):
        price.input = Decimal(0)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        index.extra = 1  # type: ignore[attr-defined]


def _generation(day: int, input_rate: int, *, baseline: bool = False) -> PriceGeneration:
    catalog = {"p": {"id": "p", "models": {"m": {"id": "m", "cost": {"input": input_rate, "output": 1}}}}}
    return PriceGeneration(
        datetime(2026, 1, day, tzinfo=UTC), ModelsDevPriceIndex.from_document(catalog), baseline=baseline
    )


def _rate_at(generations: list[PriceGeneration] | PriceTimeline, day: int) -> Decimal | None:
    found = resolve_as_of(generations, datetime(2026, 1, day, 12, tzinfo=UTC), "p", "m")
    return found.input if found else None


def test_as_of_picks_the_generation_in_effect() -> None:
    generations = [_generation(20, 3), _generation(5, 1), _generation(10, 2)]

    assert _rate_at(generations, 5) == Decimal(1)
    assert _rate_at(generations, 9) == Decimal(1)
    assert _rate_at(generations, 10) == Decimal(2)
    assert _rate_at(generations, 25) == Decimal(3)


def test_as_of_before_the_first_generation_is_unpriced() -> None:
    generations = [_generation(5, 1), _generation(10, 2)]
    assert _rate_at(generations, 1) is None
    assert select_generation(generations, datetime(2026, 1, 1, tzinfo=UTC)) is None


def test_baseline_generation_answers_every_earlier_date() -> None:
    generations = [_generation(5, 1, baseline=True), _generation(10, 2)]
    assert _rate_at(generations, 1) == Decimal(1)
    assert _rate_at(generations, 12) == Decimal(2)


def test_naive_datetimes_are_utc() -> None:
    generations = [_generation(5, 1), _generation(10, 2)]
    found = resolve_as_of(generations, datetime(2026, 1, 7), "p", "m")
    assert found is not None
    assert found.input == Decimal(1)


def test_timeline_must_be_sorted() -> None:
    with pytest.raises(ValueError, match="sorted"):
        PriceTimeline((_generation(10, 2), _generation(5, 1)))
    assert _rate_at(PriceTimeline.build([_generation(10, 2), _generation(5, 1)]), 11) == Decimal(2)


def test_as_of_with_no_generations_is_none() -> None:
    assert select_generation([], datetime(2026, 1, 1, tzinfo=UTC)) is None
    assert resolve_as_of([], datetime(2026, 1, 1, tzinfo=UTC), "p", "m") is None


def _bedrock(*models: tuple[str, int]) -> ModelsDevPriceIndex:
    listing = {m: {"id": m, "cost": {"input": rate, "output": 1}} for m, rate in models}
    return ModelsDevPriceIndex.from_document({"amazon-bedrock": {"id": "amazon-bedrock", "models": listing}})


def test_bedrock_v2_is_never_priced_from_v1() -> None:
    index = _bedrock(("anthropic.claude-x-v1:0", 3))
    assert index.resolve("bedrock", "anthropic.claude-x-v2:0") is None
    assert index.resolve("bedrock", "anthropic.claude-x-v2") is None
    assert index.resolve("bedrock", "anthropic.claude-x") is not None


def test_bedrock_geo_is_never_swapped_for_another() -> None:
    index = _bedrock(("us.anthropic.claude-x-v1:0", 3))
    assert index.resolve("bedrock", "eu.anthropic.claude-x-v1:0") is None
    found = index.resolve("bedrock", "anthropic.claude-x-v1:0")
    assert found is not None
    assert found.model_id == "us.anthropic.claude-x-v1:0"


def test_bedrock_geo_less_request_with_disagreeing_geo_listings_is_unpriced() -> None:
    disagree = _bedrock(("us.anthropic.claude-x-v1:0", 3), ("eu.anthropic.claude-x-v1:0", 4))
    assert disagree.resolve("bedrock", "anthropic.claude-x-v1:0") is None
    agree = _bedrock(("us.anthropic.claude-x-v1:0", 3), ("eu.anthropic.claude-x-v1:0", 3))
    assert agree.resolve("bedrock", "anthropic.claude-x-v1:0") is not None


def test_bedrock_geo_less_request_with_disagreeing_geo_listings_is_not_priced_at_the_vendor() -> None:
    """Bedrock found the model and could not price it; the vendor's own listing is not a substitute."""
    index = ModelsDevPriceIndex.from_document(
        {
            "amazon-bedrock": {
                "id": "amazon-bedrock",
                "models": {
                    "us.zai.glm-x": {"id": "us.zai.glm-x", "cost": {"input": 2, "output": 8}},
                    "eu.zai.glm-x": {"id": "eu.zai.glm-x", "cost": {"input": 3, "output": 9}},
                },
            },
            "zai": {"id": "zai", "models": {"glm-x": {"id": "glm-x", "cost": {"input": 1, "output": 4}}}},
            "moonshotai": {
                "id": "moonshotai",
                "models": {"kimi-x": {"id": "kimi-x", "cost": {"input": 1, "output": 4}}},
            },
            "moonshot": {"id": "moonshot", "models": {"kimi-x": {"id": "kimi-x", "cost": {"input": 1, "output": 4}}}},
        }
    )

    found = index.resolve("bedrock", "us.zai.glm-x")
    assert found is not None
    assert (found.provider_id, found.input) == ("amazon-bedrock", Decimal("2"))

    assert index.resolve("bedrock", "zai.glm-x") is None
    assert index.resolve("some-bedrock", "zai.glm-x", implementation="bedrock") is None
    # Spelled with a vendor row of its own, next to the Bedrock one.
    assert index.resolve("bedrock", "moonshotai.kimi-x") is None
    assert index.resolve("bedrock", "moonshot.kimi-x") is None


def test_bedrock_geo_less_request_with_disagreeing_geo_listings_is_not_priced_from_an_exact_id_elsewhere() -> None:
    """Another provider listing the exact geo-less id does not settle a price Bedrock's regions disagree on."""
    index = ModelsDevPriceIndex.from_document(
        {
            "amazon-bedrock": {
                "id": "amazon-bedrock",
                "models": {
                    "us.zai.glm-x": {"id": "us.zai.glm-x", "cost": {"input": 2, "output": 8}},
                    "eu.zai.glm-x": {"id": "eu.zai.glm-x", "cost": {"input": 3, "output": 9}},
                },
            },
            "reseller": {
                "id": "reseller",
                "models": {"zai.glm-x": {"id": "zai.glm-x", "cost": {"input": 1, "output": 4}}},
            },
        }
    )

    assert index.resolve("bedrock", "zai.glm-x") is None


def test_bedrock_vendor_prefixed_id_is_not_priced_at_the_vendor_through_the_implementation() -> None:
    """A hosted provider named anything is Bedrock when its implementation is, and the vendor row is no substitute."""
    index = ModelsDevPriceIndex.from_document(
        {
            "amazon-bedrock": {
                "id": "amazon-bedrock",
                "models": {
                    "us.zai.glm-x": {"id": "us.zai.glm-x", "cost": {"input": 2, "output": 8}},
                    "eu.zai.glm-x": {"id": "eu.zai.glm-x", "cost": {"input": 3, "output": 9}},
                },
            },
            "zai": {"id": "zai", "models": {"glm-x": {"id": "glm-x", "cost": {"input": 1, "output": 4}}}},
            "moonshot": {"id": "moonshot", "models": {"kimi-x": {"id": "kimi-x", "cost": {"input": 1, "output": 4}}}},
            "moonshotai": {
                "id": "moonshotai",
                "models": {"kimi-x": {"id": "kimi-x", "cost": {"input": 1, "output": 4}}},
            },
        }
    )

    assert index.resolve("aws-prod", "moonshot.kimi-x", implementation="bedrock") is None
    # No region lists this one, so there is no Bedrock price to disagree about.
    assert index.resolve("aws-prod", "zai.glm-x", implementation="bedrock") is None
    assert index.resolve("aws-prod", "eu.zai.glm-y", implementation="bedrock") is None
    assert index.resolve("aws-prod", "zai.glm-x") is not None


def test_bedrock_geo_less_request_mixing_a_priced_and_an_unpriced_region_is_not_priced_at_the_vendor() -> None:
    """A region lists the model without a price; the regions share no single price, so the scope refuses."""
    index = ModelsDevPriceIndex.from_document(
        {
            "amazon-bedrock": {
                "id": "amazon-bedrock",
                "models": {
                    "us.zai.glm-x": {"id": "us.zai.glm-x", "cost": {"input": 2, "output": 8}},
                    "eu.zai.glm-x": {"id": "eu.zai.glm-x"},
                },
            },
            "zai": {"id": "zai", "models": {"glm-x": {"id": "glm-x", "cost": {"input": 1, "output": 4}}}},
        }
    )

    assert index.resolve("bedrock", "zai.glm-x") is None


def test_bedrock_global_request_does_not_match_a_regional_listing() -> None:
    index = _bedrock(("eu.anthropic.claude-x", 3))
    assert index.resolve("bedrock", "global.anthropic.claude-x-v1:0") is None


def test_vendor_walk_uses_only_a_head_that_is_a_provider() -> None:
    index = ModelsDevPriceIndex.from_document(
        {
            "openai": {"id": "openai", "models": {"gpt-4.1": {"id": "gpt-4.1", "cost": {"input": 2, "output": 8}}}},
            "other": {"id": "other", "models": {"x.gpt-4.1": {"id": "x.gpt-4.1", "cost": {"input": 9, "output": 9}}}},
        }
    )
    assert index.resolve("agg", "openai.gpt-4.1") is not None
    assert index.resolve("agg", "nobody.gpt-4.1") is None


def test_agnostic_match_blocked_by_an_unpriced_listing() -> None:
    catalog = {
        "a": {"id": "a", "models": {"m": {"id": "m", "cost": {"input": 1, "output": 1}}}},
        "b": {"id": "b", "models": {"m": {"id": "m"}}},
    }
    assert ModelsDevPriceIndex.from_document(catalog).resolve("x", "m") is None


def test_agnostic_match_without_a_slash_in_the_canonical_id_is_one_candidate() -> None:
    catalog = {"a": {"id": "a", "models": {"m": {"id": "m", "canonical_model_id": "m", "cost": {"input": 1}}}}}
    found = ModelsDevPriceIndex.from_document(catalog).resolve("x", "m")
    assert found is not None
    assert found.provider_id == "a"


def _tiers_for(cost: dict[str, Any]) -> list[dict[str, float | int]]:
    catalog = {"p": {"id": "p", "models": {"m": {"id": "m", "cost": {"input": 1, "output": 1, **cost}}}}}
    found = ModelsDevPriceIndex.from_document(catalog).resolve("p", "m")
    assert found is not None
    return found.pricing_tiers()


def test_over_200k_is_used_when_no_context_tier_was_extracted() -> None:
    over = {"input": 2, "output": 2}
    assert _tiers_for({"tiers": [{"tier": {"type": "other", "size": 5}, "input": 3}], "context_over_200k": over}) == [
        {"min_input_tokens": 200000, "input_price_per_million": 2.0, "output_price_per_million": 2.0}
    ]
    assert _tiers_for({"tiers": [], "context_over_200k": over})[0]["min_input_tokens"] == 200000


@pytest.mark.parametrize("size", [0, -5, 1.5, True])
def test_unusable_tier_sizes_are_ignored(size: object) -> None:
    assert _tiers_for({"tiers": [{"tier": {"type": "context", "size": size}, "input": 3}]}) == []


def test_integral_float_tier_size_is_accepted() -> None:
    assert (
        _tiers_for({"tiers": [{"tier": {"type": "context", "size": 32000.0}, "input": 3}]})[0]["min_input_tokens"]
        == 32000
    )


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), 1_000_000.5, 1e12, True, "3"])
def test_implausible_rates_are_rejected(value: object) -> None:
    assert parse_rate(value) is None


def test_rates_inside_the_bounds_parse() -> None:
    assert parse_rate(0) == Decimal(0)
    assert parse_rate(0.3) == Decimal("0.3")
    assert parse_rate(1_000_000) == Decimal(1_000_000)


def test_vertex_claude_is_priced_where_v2_lists_it_and_where_v1_does() -> None:
    """v2 moved Vertex's Claude models under ``google-vertex``; v1 and older snapshots keep them apart."""
    claude = "claude-sonnet-4-5@20250929"

    def price(provider: str) -> Decimal | None:
        # The same id at another price elsewhere, so only the scoped lookup can answer.
        document = {
            provider: {"models": {claude: {"cost": {"input": 3, "output": 15}}}},
            "other": {"models": {claude: {"cost": {"input": 9, "output": 15}}}},
        }
        found = ModelsDevPriceIndex.from_document(document).resolve("vertexaianthropic", claude)
        return None if found is None else found.input

    assert price("google-vertex") == Decimal(3)
    assert price("google-vertex-anthropic") == Decimal(3)


def test_a_v2_entry_carries_every_price_the_document_gives() -> None:
    """The index keeps the whole cost block beside the v1 rates it derives, for a row to store."""
    from gateway.types.models_dev import parse_catalog_v2, pricing_document

    sample = Path(__file__).resolve().parents[1] / "fixtures" / "models_dev_v2_sample.json"
    document = json.loads(sample.read_text("utf-8"))
    catalog = parse_catalog_v2(document)

    index = ModelsDevPriceIndex.from_catalog(catalog)

    entry = index.get("openai", "gpt-4o")
    assert entry is not None and entry.pricing is not None
    assert pricing_document(entry.pricing) == document["openai"]["models"]["gpt-4o"]["cost"]
    assert entry.input == Decimal("2.5")


def test_a_v1_entry_carries_no_block(index: ModelsDevPriceIndex) -> None:
    entry = index.get("anthropic", "claude-sonnet-4-5")
    assert entry is not None
    assert entry.pricing is None


def _two_hosts(first_search: float, second_search: float) -> ModelsDevPriceIndex:
    from gateway.types.models_dev import parse_catalog_v2

    def host(name: str, search: float) -> dict[str, Any]:
        cost = {"text": {"input": {"price": 3}, "output": {"price": 15}}, "web_search": {"price": search}}
        return {"id": name, "models": {"shared-model": {"id": "shared-model", "cost": cost}}}

    return ModelsDevPriceIndex.from_catalog(
        parse_catalog_v2({"hosta": host("hosta", first_search), "hostb": host("hostb", second_search)})
    )


def test_hosts_that_agree_on_the_text_price_alone_give_no_block() -> None:
    entry = _two_hosts(10, 35).resolve(None, "shared-model")

    assert entry is not None
    assert (entry.input, entry.pricing) == (Decimal(3), None)


def test_hosts_that_agree_on_the_whole_block_give_it() -> None:
    entry = _two_hosts(10, 10).resolve(None, "shared-model")

    assert entry is not None and entry.pricing is not None
    assert entry.pricing.web_search is not None and entry.pricing.web_search.price == 10


def _two_audio_hosts(first: float, second: float, *, second_search: float | None = None) -> ModelsDevPriceIndex:
    from gateway.types.models_dev import parse_catalog_v2

    def host(name: str, price: float, search: float | None) -> dict[str, Any]:
        cost: dict[str, Any] = {"audio": {"input": {"price": price, "unit": "minute"}}}
        if search is not None:
            cost["web_search"] = {"price": search}
        return {"id": name, "models": {"shared-model": {"id": "shared-model", "cost": cost}}}

    return ModelsDevPriceIndex.from_catalog(
        parse_catalog_v2({"hosta": host("hosta", first, None), "hostb": host("hostb", second, second_search)})
    )


def test_a_model_priced_only_in_a_measured_slot_is_priced_where_the_hosts_agree_on_it() -> None:
    """A per-minute audio price with no text price still prices the model, and still has to agree across hosts."""
    agreed = _two_audio_hosts(0.006, 0.006).resolve(None, "shared-model")

    assert agreed is not None and agreed.priced
    assert agreed.slot_columns is not None
    assert (agreed.slot_columns.unit, agreed.slot_columns.input_price_per_million) == ("minute", Decimal(6000))
    assert _two_audio_hosts(0.006, 0.01).resolve(None, "shared-model") is None
    # The slot price is read from the block, so hosts that differ elsewhere in it give no default.
    assert _two_audio_hosts(0.006, 0.006, second_search=10).resolve(None, "shared-model") is None


def test_hosts_that_write_the_same_block_in_another_order_still_agree() -> None:
    from gateway.types.models_dev import parse_catalog_v2

    first = {"text": {"input": {"price": 3}, "output": {"price": 15}}, "web_search": {"price": 10}}
    second = {"web_search": {"price": 10}, "text": {"output": {"price": 15}, "input": {"price": 3}}}
    index = ModelsDevPriceIndex.from_catalog(
        parse_catalog_v2(
            {
                "hosta": {"id": "hosta", "models": {"shared-model": {"id": "shared-model", "cost": first}}},
                "hostb": {"id": "hostb", "models": {"shared-model": {"id": "shared-model", "cost": second}}},
            }
        )
    )

    entry = index.resolve(None, "shared-model")

    assert entry is not None and entry.pricing is not None


def _ovhcloud(**models: float) -> ModelsDevPriceIndex:
    listing = {m: {"id": m, "cost": {"input": rate, "output": rate}} for m, rate in models.items()}
    return ModelsDevPriceIndex.from_document(
        {
            "ovhcloud": {"id": "ovhcloud", "models": listing},
            "scaleway": {
                "id": "scaleway",
                "models": {m.casefold(): {"id": m.casefold(), "cost": {"input": 9}} for m in models},
            },
        }
    )


def test_a_provider_id_that_differs_only_in_case_is_priced_from_its_provider() -> None:
    """models.dev lowercases OVHcloud's ids; the provider lists them in mixed case."""
    index = _ovhcloud(**{"mistral-small-3.2-24b-instruct-2506": 0.1})
    found = index.resolve("ovhcloud", "Mistral-Small-3.2-24B-Instruct-2506")
    assert found is not None
    assert (found.provider_id, found.input) == ("ovhcloud", Decimal("0.1"))


def test_a_case_folded_match_in_the_provider_beats_another_providers_price() -> None:
    found = _ovhcloud(m=0.01).resolve("ovhcloud", "M")
    assert found is not None
    assert (found.provider_id, found.input) == ("ovhcloud", Decimal("0.01"))


def test_the_exact_id_beats_one_that_differs_only_in_case() -> None:
    index = _ovhcloud(**{"model-a": 1, "Model-A": 2})
    found = index.resolve("ovhcloud", "Model-A")
    assert found is not None
    assert found.input == Decimal(2)


def test_a_huggingface_backend_id_that_differs_only_in_case_is_priced() -> None:
    found = _ovhcloud(**{"qwen3-32b": 0.5}).resolve("huggingface", "Qwen3-32B:ovh")
    assert found is not None
    assert found.provider_id == "ovhcloud"


def test_an_id_listed_twice_resolves_alike_in_any_case() -> None:
    listing = {"a": {"id": "Qwen3-32B", "cost": {"input": 1}}, "b": {"id": "Qwen3-32B", "cost": {"input": 2}}}
    index = ModelsDevPriceIndex.from_document({"ovhcloud": {"id": "ovhcloud", "models": listing}})
    exact = index.resolve("ovhcloud", "Qwen3-32B")
    folded = index.resolve("ovhcloud", "qwen3-32b")
    assert exact is not None
    assert folded is exact


def test_an_exact_id_under_a_later_provider_beats_one_in_another_case_under_an_earlier_one() -> None:
    """Vertex's Claude models map to two provider ids; every exact id is tried before any case-folded one."""
    index = ModelsDevPriceIndex.from_document(
        {
            "google-vertex-anthropic": {"id": "google-vertex-anthropic", "models": {"model-a": {"cost": {"input": 1}}}},
            "google-vertex": {"id": "google-vertex", "models": {"Model-A": {"cost": {"input": 2}}}},
        }
    )
    found = index.resolve("vertexaianthropic", "Model-A")
    assert found is not None
    assert (found.provider_id, found.input) == ("google-vertex", Decimal(2))


def test_equal_rates_share_one_decimal() -> None:
    assert parse_rate(0.25) is parse_rate(0.25)


def test_a_shared_rate_keeps_its_spelling() -> None:
    assert (str(parse_rate(1)), str(parse_rate(1.0))) == ("1", "1.0")


def test_a_rate_that_is_not_a_price_is_still_refused_when_repeated() -> None:
    assert parse_rate(-1.0) is None
    assert parse_rate(-1.0) is None


def test_an_unchanged_entry_is_reused_and_a_changed_one_is_not(raw: dict[str, Any]) -> None:
    previous = ModelsDevPriceIndex.from_document(raw)
    moved = json.loads(json.dumps(raw))
    moved["anthropic"]["models"]["claude-sonnet-4-5"]["cost"]["input"] = 4

    index = ModelsDevPriceIndex.from_document(moved, reuse=previous)

    assert index.get("openai", "gpt-4o") is previous.get("openai", "gpt-4o")
    changed = index.get("anthropic", "claude-sonnet-4-5")
    assert changed is not None
    assert changed is not previous.get("anthropic", "claude-sonnet-4-5")
    assert changed.input == Decimal("4")
    assert len(index) == len(previous)
