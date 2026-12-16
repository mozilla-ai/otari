"""A row the offered-models surface seeds carries the community default's cost block."""

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from gateway.models.pricing import ModelPricing, rates_of
from gateway.services.pricing import DeploymentPricingService
from gateway.services.providers._org_provider_model_service import _apply_default, _same_rates, _seeded_row

_AT = datetime(2026, 6, 1, tzinfo=UTC)
_BLOCK = {
    "text": {"input": {"price": 2.5, "cache": {"read": 1.25}}, "output": {"price": 10}},
    "web_search": {"price": 10},
}


def _default(**given: object) -> ModelPricing:
    return ModelPricing(
        model_key="openai:gpt-4o",
        effective_at=_AT,
        input_price_per_million=Decimal("2.5"),
        output_price_per_million=Decimal(10),
        cache_read_price_per_million=Decimal("1.25"),
        pricing_tiers=[],
        **given,
    )


def test_a_seeded_row_carries_the_default_s_block() -> None:
    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", _default(rates=_BLOCK), _AT)

    assert row.rates == _BLOCK
    assert row.input_price_per_million == Decimal("2.5")


def test_a_default_with_no_block_seeds_the_block_its_columns_say() -> None:
    default = _default()

    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", default, _AT)

    assert row.rates == rates_of(default)
    assert row.rates["text"]["input"]["cache"] == {"read": Decimal("1.25")}


def test_a_refresh_moves_the_block_with_the_columns() -> None:
    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", _default(), _AT)
    moved = _default(rates=_BLOCK)
    moved.input_price_per_million = Decimal(3)

    _apply_default(row, moved)

    assert (row.input_price_per_million, row.rates) == (Decimal(3), _BLOCK)


def test_a_refresh_moves_the_unit_with_the_rates() -> None:
    """A default that moved from a token price to a per-image price changes what a request is billed on."""
    row = _seeded_row(uuid.uuid4(), "deepinfra:flux-1-dev", _default(unit="token"), _AT)
    moved = _default(unit="image")
    moved.input_price_per_million = Decimal(9000)
    moved.output_price_per_million = Decimal(0)
    moved.cache_read_price_per_million = None

    _apply_default(row, moved)

    assert (row.unit, row.input_price_per_million) == ("image", Decimal(9000))
    assert row.rates["image"]["output"] == {"price": Decimal("0.009"), "unit": "image"}


def test_the_same_number_in_another_unit_is_another_price() -> None:
    row = _seeded_row(uuid.uuid4(), "deepinfra:flux-1-dev", _default(unit="token"), _AT)

    assert _same_rates(row, _default(unit="token"))
    assert not _same_rates(row, _default(unit="image"))


def test_a_price_only_the_block_carries_is_not_the_same_rate() -> None:
    """A search price sits nowhere in the columns, so two rows that differ only there charge differently."""
    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", _default(rates=_BLOCK), _AT)
    cheaper_search = {**_BLOCK, "web_search": {"price": 4}}

    assert _same_rates(row, _default(rates=_BLOCK))
    assert not _same_rates(row, _default(rates=cheaper_search))


def test_a_block_of_decimals_matches_the_default_s_floats() -> None:
    """A stored block reads back as ``Decimal``; a default from a listing holds floats. Same price."""
    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", _default(rates=_BLOCK), _AT)
    as_read_back = {
        "text": {
            "input": {"price": Decimal("2.5"), "cache": {"read": Decimal("1.25")}},
            "output": {"price": Decimal(10)},
        },
        "web_search": {"price": Decimal(10)},
    }

    assert DeploymentPricingService.rates_match(row, _default(rates=as_read_back))
    assert _same_rates(row, _default(rates=as_read_back))


def test_a_price_whose_unit_is_left_out_matches_the_same_price_per_token() -> None:
    """A unit left out means per token, and an absent cache is the same as one set to nothing."""
    row = _seeded_row(uuid.uuid4(), "openai:gpt-4o", _default(rates=_BLOCK), _AT)
    with_units = {
        "text": {
            "input": {"price": 2.5, "unit": "token", "cache": {"read": 1.25}},
            "output": {"price": 10, "unit": "token", "cache": None},
        },
        "web_search": {"price": 10, "unit": "token"},
    }

    assert DeploymentPricingService.rates_match(row, _default(rates=with_units))
    assert not DeploymentPricingService.rates_match(
        row, _default(rates={**with_units, "web_search": {"price": 10, "unit": "request"}})
    )
