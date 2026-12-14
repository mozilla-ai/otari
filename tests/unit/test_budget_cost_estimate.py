"""Unit tests for threshold-aware budget reservation estimates.

Compared exactly: the estimate is a ``Decimal`` quantized to the micro-dollar
(mozilla-ai/otari#691), so the expected amount is spelled as the arithmetic that
produces it rather than approximated. ``pytest.approx`` here would pass on an
estimate that had gone back to binary floating point.
"""

from decimal import Decimal
from typing import Any

from gateway.models.budgets import MAX_COUNT_LIMIT, Budget
from gateway.models.pricing import ModelPricing
from gateway.services.budgets._reservations import (
    EstimateInputs,
    RequestSize,
    _blocked_axis,
    estimate_cost,
    estimate_tokens,
    missing_usage_settlement,
)


def _micro_dollars(*terms: Decimal | int) -> Decimal:
    """The USD total of per-million-token charges, exactly.

    Each term is ``tokens * rate``, which the cost core divides by a million
    once. Written this way so the expected value stays the arithmetic under
    test rather than a constant somebody would have to re-derive.
    """
    return sum((Decimal(term) for term in terms), Decimal(0)) / 1_000_000


def _pricing(**overrides: Any) -> ModelPricing:
    defaults = {
        "model_key": "anthropic:claude-sonnet-4",
        "input_price_per_million": 3.0,
        "output_price_per_million": 15.0,
        "cache_write_price_per_million": 3.75,
        "pricing_tiers": [
            {
                "min_input_tokens": 200_000,
                "input_price_per_million": 6.0,
                "output_price_per_million": 22.5,
                "cache_write_price_per_million": 7.5,
            }
        ],
    }
    defaults.update(overrides)
    return ModelPricing(**defaults)


def test_estimate_cost_uses_base_rates_below_context_threshold() -> None:
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=199_999 * 4,
        max_output_tokens=100,
        default_output_tokens=1_024,
    )

    assert estimate == _micro_dollars(199_999 * 3, 100 * 15)


def test_estimate_cost_uses_context_tier_for_all_meters_at_threshold() -> None:
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=200_000 * 4,
        max_output_tokens=100,
        default_output_tokens=1_024,
    )

    assert estimate == _micro_dollars(200_000 * 6, Decimal(100) * Decimal("22.5"))


def test_estimate_cost_reserves_explicit_cache_write_at_the_write_rate() -> None:
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=1_000 * 4,
        max_output_tokens=100,
        default_output_tokens=1_024,
        cache_write_ttl="5m",
    )

    # Any prompt token could become a 5m cache write, so the input side is
    # reserved at the (dearer) cache-write rate rather than stacked on top of it.
    assert estimate == _micro_dollars(Decimal(1_000) * Decimal("3.75"), 100 * 15)


def test_estimate_cost_reserves_cache_write_using_the_context_tier() -> None:
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=200_000 * 4,
        max_output_tokens=100,
        default_output_tokens=1_024,
        cache_write_ttl="5m",
    )

    # The estimated input alone crosses the tier, so the tier's write and output
    # rates apply; the tier is selected from the real billable total, not double.
    assert estimate == _micro_dollars(Decimal(200_000) * Decimal("7.5"), Decimal(100) * Decimal("22.5"))


def test_estimate_cost_reserves_a_one_hour_cache_write_at_twice_the_input_rate() -> None:
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=1_000 * 4,
        max_output_tokens=0,
        default_output_tokens=1_024,
        cache_write_ttl="1h",
    )

    assert estimate == _micro_dollars(1_000 * 6)


def test_estimate_cost_falls_back_to_input_when_cache_write_is_unpriced() -> None:
    estimate = estimate_cost(
        _pricing(cache_write_price_per_million=None),
        prompt_chars=1_000 * 4,
        max_output_tokens=0,
        default_output_tokens=1_024,
        cache_write_ttl="1h",
    )

    assert estimate == _micro_dollars(1_000 * 3)


def test_estimate_cost_preserves_a_free_cache_write_rate() -> None:
    estimate = estimate_cost(
        _pricing(cache_write_price_per_million=0.0),
        prompt_chars=1_000 * 4,
        max_output_tokens=0,
        default_output_tokens=1_024,
        cache_write_ttl="1h",
    )

    assert estimate == _micro_dollars(1_000 * 3)


def test_estimate_cost_caps_the_output_it_assumes_at_what_the_model_serves() -> None:
    """A client cannot ask a model for more output than the model writes, so a huge max_tokens is not charged."""
    estimate = estimate_cost(
        _pricing(),
        prompt_chars=2 * 4,
        max_output_tokens=1_000_000,
        default_output_tokens=1_024,
        output_token_limit=8_192,
    )

    assert estimate == _micro_dollars(2 * 3, 8_192 * 15)


def test_estimate_cost_leaves_the_output_it_assumes_alone_with_no_known_limit() -> None:
    """Without a catalog limit the declared bound stands, and a bound under the limit is untouched."""
    asked = estimate_cost(_pricing(), prompt_chars=2 * 4, max_output_tokens=1_000_000, default_output_tokens=1_024)
    under = estimate_cost(
        _pricing(), prompt_chars=2 * 4, max_output_tokens=100, default_output_tokens=1_024, output_token_limit=8_192
    )

    assert asked == _micro_dollars(2 * 3, 1_000_000 * 15)
    assert under == _micro_dollars(2 * 3, 100 * 15)


def test_missing_usage_settlement_prices_the_output_the_request_size_bounds() -> None:
    """The amount an answer without usage settles at is the one its request size prices, model limit included."""
    size = RequestSize(
        prompt_chars=2 * 4, max_output_tokens=1_000_000, default_output_tokens=1_024, model_output_limit=8_192
    )

    settlement = missing_usage_settlement("estimate", pricing=_pricing(), size=size)

    assert settlement.cost_override == _micro_dollars(2 * 3, 8_192 * 15)
    assert size.estimated_output_tokens() == 8_192


def test_estimate_tokens_sums_the_two_figures_the_cost_is_priced_from() -> None:
    """Prompt chars at four to the token, rounded up, plus the declared output bound."""
    assert estimate_tokens(prompt_chars=401, max_output_tokens=1_000, default_output_tokens=4_096) == 101 + 1_000


def test_estimate_tokens_falls_back_to_the_default_output_bound() -> None:
    """An unbounded request reserves the deployment's cap, as the cost estimate does."""
    assert estimate_tokens(prompt_chars=0, max_output_tokens=None, default_output_tokens=4_096) == 4_096


def test_estimate_tokens_treats_a_zero_output_bound_as_a_bound() -> None:
    """``max_output_tokens=0`` is an explicit "no output", not an omitted field."""
    assert estimate_tokens(prompt_chars=8, max_output_tokens=0, default_output_tokens=4_096) == 2


def test_estimate_tokens_clamps_hostile_inputs() -> None:
    """Negatives cannot shrink a hold: both figures floor at zero."""
    assert estimate_tokens(prompt_chars=-100, max_output_tokens=-50, default_output_tokens=4_096) == 0


def test_estimate_tokens_is_clamped_by_the_reserve_path_not_here() -> None:
    """The estimator reports what a request asks for; the gate is what bounds it.

    ``max_output_tokens`` is client-supplied and nothing on the wire limits it, so
    an enormous figure reaches here honestly and ``reserve_budget`` clamps it to
    ``MAX_COUNT_LIMIT`` before it can be added to a BIGINT counter.
    """
    asked = estimate_tokens(prompt_chars=0, max_output_tokens=10**18, default_output_tokens=4_096)

    assert asked == 10**18
    assert min(asked, MAX_COUNT_LIMIT) == MAX_COUNT_LIMIT


def test_request_size_bounds_the_cost_and_the_tokens_of_a_cap_beyond_the_model() -> None:
    """One request size, one output figure: the dollar hold and the token hold both stop at what the model serves."""
    size = EstimateInputs(
        prompt_chars=2 * 4, max_output_tokens=1_000_000, default_output_tokens=1_024, model_output_limit=8_192
    )

    assert size.estimated_output_tokens() == 8_192
    assert size.estimate(_pricing()) == _micro_dollars(2 * 3, 8_192 * 15)
    assert size.estimated_tokens() == 2 + 8_192


def test_request_size_leaves_a_cap_within_the_model_alone() -> None:
    """A cap under what the model serves is what the request asked for, so the limit changes nothing."""
    size = EstimateInputs(
        prompt_chars=2 * 4, max_output_tokens=1_000, default_output_tokens=1_024, model_output_limit=8_192
    )

    assert size.estimated_output_tokens() == 1_000
    assert size.estimate(_pricing()) == _micro_dollars(2 * 3, 1_000 * 15)


def test_request_size_keeps_the_declared_cap_when_the_model_limit_is_unknown() -> None:
    """Without a catalog limit the client's own cap stands, as it always has."""
    size = EstimateInputs(prompt_chars=0, max_output_tokens=1_000_000, default_output_tokens=1_024)

    assert size.estimated_output_tokens() == 1_000_000
    assert size.estimate(_pricing()) == _micro_dollars(0, 1_000_000 * 15)


def test_the_count_limit_survives_the_round_trip_through_a_json_number() -> None:
    """The published schema carries this as a double, so it has to be exact as one.

    The BIGINT maximum is not: it renders as one *above* itself, so a client
    sending the maximum the spec advertises would send a value the column refuses.
    """
    assert int(float(MAX_COUNT_LIMIT)) == MAX_COUNT_LIMIT
    # And three of them still fit the column the gate sums into.
    assert 3 * MAX_COUNT_LIMIT < 2**63 - 1


def _axis(budget: Budget, *, new_request: bool = True, **counters: object) -> str:
    """``_blocked_axis`` with every counter at zero unless the case sets it."""
    base: dict[str, object] = {
        "spend": Decimal(0),
        "reserved": Decimal(0),
        "tokens": 0,
        "reserved_tokens": 0,
        "requests": 0,
        "reserved_requests": 0,
        # A dollar amount of zero, not an absent one: `None` says the request has
        # no dollar axis at all, which is the free-model case tested separately.
        "amount": Decimal(0),
        "held_tokens": 0,
        "held_requests": 0,
        "resets_at": None,
    }
    base.update(counters)
    return _blocked_axis(budget, new_request=new_request, **base).name  # type: ignore[arg-type]


def test_the_refusal_names_an_axis_already_at_its_cap() -> None:
    """The commonest refusal of all, and the one a "would exceed" test alone misses.

    A user at their cap is refused for a request that holds nothing, so the axis
    has to be found by the gate's strict clause rather than by arithmetic on the
    hold. The dollar axis stays "budget", so the message a dollar refusal has
    always sent is unchanged.
    """
    assert _axis(Budget(budget_id="b", max_budget=10.0), spend=10.0) == "budget"
    assert _axis(Budget(budget_id="b", token_limit=1_000), tokens=1_000) == "token"
    assert _axis(Budget(budget_id="b", request_limit=2), requests=2, held_requests=1) == "request"


def test_the_refusal_names_the_axis_a_hold_would_push_past() -> None:
    budget = Budget(budget_id="b", max_budget=10.0, token_limit=1_000)

    assert _axis(budget, spend=9.0, amount=Decimal("2")) == "budget"
    assert _axis(budget, tokens=900, held_tokens=200) == "token"


def test_the_refusal_names_the_spent_axis_not_the_one_with_room() -> None:
    """The point of naming it: a token cutover cannot debug "budget limit"."""
    budget = Budget(budget_id="b", max_budget=10.0, token_limit=5)

    assert _axis(budget, spend=1.0, tokens=5) == "token"


def test_a_money_counter_read_as_a_float_does_not_raise() -> None:
    """A session can still hold the float a caller assigned, and mixing raises.

    This is what made the refusal path a 500 instead of a 403 for a user exactly
    at their cap.
    """
    assert _axis(Budget(budget_id="b", max_budget=10.0), spend=10.0, reserved=Decimal(0)) == "budget"


def test_a_top_up_is_not_asked_the_arrival_question() -> None:
    """Its own hold is what filled the axis, so "already at the cap" is not its test.

    "budget" is also the no-axis-found answer, so this asserts the token axis
    instead, where the two are distinguishable.
    """
    budget = Budget(budget_id="b", max_budget=None, token_limit=1_000)

    assert _axis(budget, tokens=1_000, new_request=True) == "token"
    assert _axis(budget, tokens=1_000, new_request=False) == "budget"


def test_an_absent_dollar_amount_removes_that_axis_from_the_answer() -> None:
    """A free request is never gated on dollars, so dollars cannot have refused it.

    Both caps are spent here, so naming either would look plausible; only the
    token one was actually asked.
    """
    budget = Budget(budget_id="b", max_budget=10.0, token_limit=1_000)

    # Spelled out rather than unpacked from a dict: `_axis` takes a keyword-only
    # `new_request`, so a `**kwargs` of floats is a type error against it.
    assert _axis(budget, amount=Decimal(0), spend=10.0, tokens=1_000) == "budget"
    assert _axis(budget, amount=None, spend=10.0, tokens=1_000) == "token"


def test_an_absent_dollar_amount_with_no_other_cap_names_nothing() -> None:
    """Rather than falling back to the axis it was not gated on."""
    assert _axis(Budget(budget_id="b", max_budget=10.0), amount=None, spend=10.0) == "budget"


def test_a_request_with_no_output_cap_holds_what_the_model_serves() -> None:
    """With no cap the model may write up to its own limit, so the hold assumes that rather than the default."""
    size = EstimateInputs(
        prompt_chars=2 * 4, max_output_tokens=None, default_output_tokens=1_024, model_output_limit=8_192
    )

    assert size.estimated_output_tokens() == 8_192
    assert size.estimate(_pricing()) == _micro_dollars(2 * 3, 8_192 * 15)
    assert size.estimated_tokens() == 2 + 8_192
    # A per-minute rule still counts the request at the configured default, as a provider's quota does.
    assert size.quota_tokens() == 2 + 1_024


def test_a_request_with_no_output_cap_holds_the_default_where_the_model_limit_is_unknown() -> None:
    """Without a catalog limit the configured default is the only figure there is."""
    size = EstimateInputs(prompt_chars=0, max_output_tokens=None, default_output_tokens=1_024)

    assert size.estimated_output_tokens() == 1_024


def test_missing_usage_settlement_charges_the_default_not_the_model_limit_a_hold_assumes() -> None:
    """The hold is an upper bound, but an answer without usage is charged the request's own figure."""
    size = RequestSize(
        prompt_chars=2 * 4, max_output_tokens=None, default_output_tokens=1_024, model_output_limit=8_192
    )

    settlement = missing_usage_settlement("estimate", pricing=_pricing(), size=size)

    assert settlement.cost_override == _micro_dollars(2 * 3, 1_024 * 15)


def test_each_choice_holds_its_own_output_limit() -> None:
    """``n`` answers each write up to the limit, so a cap is held once per choice and not clamped as a total."""
    size = EstimateInputs(
        prompt_chars=0, max_output_tokens=8_000, default_output_tokens=1_024, model_output_limit=8_192, choices=3
    )

    assert size.estimated_output_tokens() == 3 * 8_000


def test_a_turn_on_stored_context_holds_the_models_context_window() -> None:
    """The provider bills the stored conversation as input, which the request does not carry."""
    size = EstimateInputs(
        prompt_chars=2 * 4,
        max_output_tokens=10,
        default_output_tokens=1_024,
        model_context_limit=1_000,
        stored_context_tokens=500,
    )

    assert size.estimate(_pricing()) == _micro_dollars(1_000 * 3, 10 * 15)
    assert size.estimated_tokens() == 1_000 + 10
    assert size.quota_tokens() == 2 + 10


def test_a_turn_on_stored_context_holds_the_configured_ceiling_where_the_window_is_unknown() -> None:
    """Without a catalog window the turn holds ``stored_context_tokens``; one storing nothing holds its own."""
    stored = EstimateInputs(
        prompt_chars=2 * 4, max_output_tokens=10, default_output_tokens=1_024, stored_context_tokens=500
    )
    carried = EstimateInputs(
        prompt_chars=2 * 4, max_output_tokens=10, default_output_tokens=1_024, model_context_limit=1_000
    )

    assert stored.estimated_tokens() == 500 + 10
    assert carried.estimated_tokens() == 2 + 10
