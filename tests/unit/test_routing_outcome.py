"""How a served request relates to the offering its plan put first, and how that reaches its span."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import Mock

import pytest
from any_llm import LLMProvider

from gateway.api.routes._pipeline_types import _routing_plan_record
from gateway.models.usage import UsageLog
from gateway.schemas.usage_and_telemetry import RoutingPlanRecord, read_routing_plan
from gateway.services.log_writer import _llm_call
from gateway.services.pricing import routing_outcome
from gateway.services.pricing_service import RequestPrices
from gateway.services.routing import CompiledPlan, PlanRanking
from gateway.services.traces import RequestTrace
from gateway.types.attempt import Attempt
from gateway.types.offering_rates import OfferingRates

_T0 = datetime(2026, 12, 17, 9, tzinfo=UTC)
_FIRST = {"input_per_million": 0.28, "output_per_million": 0.42, "cache_read_per_million": 0.028}


def _plan(**changes: Any) -> RoutingPlanRecord:
    fields: dict[str, Any] = {
        "first_choice": "deepseek:deepseek-v3",
        "first_choice_rates": _FIRST,
        "same_model": True,
        "pinned": False,
        "attempts": [
            {"selector": "deepseek:deepseek-v3", "reason": "cooling", "rates": _FIRST},
            {
                "selector": "fireworks:deepseek-v3",
                "reason": "ranked",
                "rates": {"input_per_million": 0.56, "output_per_million": 1.68, "cache_write_per_million": 0.0},
            },
        ],
    }
    return RoutingPlanRecord.model_validate(fields | changes)


def _row(**overrides: Any) -> UsageLog:
    fields: dict[str, Any] = {
        "id": "row-1",
        "timestamp": _T0 + timedelta(seconds=3),
        "latency_ms": 2900,
        "model": "deepseek-v3",
        "provider": "fireworks",
        "status": "success",
        "prompt_tokens": 10_000,
        "completion_tokens": 1_000,
        "cost": Decimal("0.00728"),
        "request_group_id": "req-1",
        "attempt_position": 2,
        "routing_plan": _plan().model_dump(exclude_none=True),
    }
    return UsageLog(**(fields | overrides))


def test_a_later_offering_that_cost_more_is_a_fallback_priced_against_the_first_choice() -> None:
    outcome = routing_outcome(_row(), _plan())
    assert outcome.move == "fallback"
    assert outcome.first_choice_cost == Decimal("0.0028") + Decimal("0.00042")


def test_a_pin_that_served_first_and_cost_more_is_pinned() -> None:
    assert routing_outcome(_row(attempt_position=1), _plan(pinned=True)).move == "pinned"


def test_leaving_the_first_choice_with_no_failure_or_pin_is_routed() -> None:
    assert routing_outcome(_row(attempt_position=1), _plan()).move == "routed"


def test_leaving_the_first_choice_for_no_more_money_is_not_shown() -> None:
    outcome = routing_outcome(_row(cost=Decimal("0.0030")), _plan())
    assert outcome.move is None
    assert outcome.first_choice_cost is not None


@pytest.mark.parametrize(
    "plan",
    [_plan(same_model=False), _plan(first_choice_rates=None)],
    ids=["across models", "first choice unpriced"],
)
def test_a_move_nobody_can_price_is_shown_without_a_figure(plan: RoutingPlanRecord) -> None:
    outcome = routing_outcome(_row(cost=Decimal("0.0001")), plan)
    assert outcome.move == "fallback"
    assert outcome.first_choice_cost is None


def test_an_unpriced_served_offering_is_a_move() -> None:
    assert routing_outcome(_row(cost=None), _plan()).move == "fallback"


@pytest.mark.parametrize(
    ("row", "plan"),
    [
        ({"provider": "deepseek"}, _plan()),
        ({"status": "absorbed"}, _plan()),
        ({"status": "error"}, _plan()),
        ({}, None),
        ({}, _plan(first_choice=None)),
    ],
    ids=["served by the first choice", "absorbed", "failed", "no plan", "no first choice"],
)
def test_nothing_to_show(row: dict[str, Any], plan: RoutingPlanRecord | None) -> None:
    outcome = routing_outcome(_row(**row), plan)
    assert (outcome.move, outcome.first_choice_cost) == (None, None)


def test_a_served_fallback_span_carries_the_move_rates_and_first_choice_cost() -> None:
    trace = RequestTrace(
        request_id="req-1",
        workspace_id=uuid.uuid4(),
        user_id="alice",
        api_key_id="key-1",
        endpoint="/v1/chat/completions",
        started_at=_T0,
        max_spans=8,
    )
    trace.record_llm_call(_llm_call(_row()))
    [span] = trace.spans
    attributes = span.attributes
    assert attributes["otari.routing.first_choice"] == "deepseek:deepseek-v3"
    assert attributes["otari.routing.reason"] == "ranked"
    assert attributes["otari.routing.move"] == "fallback"
    assert attributes["otari.routing.first_choice_cost"] == pytest.approx(0.00322)
    assert attributes["otari.routing.rate.input"] == pytest.approx(0.56)
    assert attributes["otari.routing.rate.cache_write"] == 0.0
    assert "otari.routing.rate.cache_read" not in attributes
    assert attributes["otari.routing.first_choice.rate.cache_read"] == pytest.approx(0.028)


def test_a_row_without_a_plan_adds_no_routing_attributes() -> None:
    call = _llm_call(_row(routing_plan=None))
    assert (call.first_choice, call.routing_move, call.first_choice_cost, call.rates) == (None, None, None, {})


def test_a_ranked_plan_is_written_with_its_first_choice_reasons_and_rates() -> None:
    plan = CompiledPlan(
        policy_name="catalog",
        attempts=[
            Attempt(1, "fireworks", LLMProvider.FIREWORKS, "deepseek-v3"),
            Attempt(2, "deepseek", LLMProvider.DEEPSEEK, "deepseek-v3"),
        ],
        ranking=PlanRanking(
            first_choice="deepseek:deepseek-v3",
            same_model=True,
            pinned=True,
            reasons={"fireworks:deepseek-v3": "pinned", "deepseek:deepseek-v3": "behind_pin"},
            rates={
                "fireworks:deepseek-v3": OfferingRates(Decimal("0.56"), Decimal("1.68")),
                "deepseek:deepseek-v3": None,
            },
        ),
    )
    stored = _routing_plan_record(plan, plan.attempts[0])
    record = read_routing_plan(stored)
    assert record is not None
    assert (record.first_choice, record.same_model, record.pinned) == ("deepseek:deepseek-v3", True, True)
    assert record.first_choice_rates is None
    assert [(a.selector, a.reason) for a in record.attempts] == [
        ("fireworks:deepseek-v3", "pinned"),
        ("deepseek:deepseek-v3", "behind_pin"),
    ]
    assert record.attempts[0].rates is not None and record.attempts[0].rates.output_per_million == 1.68


def test_late_rates_fill_only_missing_prices_using_each_attempts_payer() -> None:
    first = Attempt(1, "deepseek", LLMProvider.DEEPSEEK, "deepseek-v3", deployment_paid=True)
    served = Attempt(2, "fireworks", LLMProvider.FIREWORKS, "deepseek-v3")
    plan = CompiledPlan(
        policy_name="catalog",
        attempts=[first, served],
        ranking=PlanRanking(
            first_choice=first.selector,
            same_model=True,
            rates={first.selector: None, served.selector: OfferingRates(Decimal("0.56"), Decimal("1.68"))},
        ),
    )
    prices = Mock(spec=RequestPrices)
    prices.known_rates.return_value = {
        first.selector: OfferingRates(Decimal("0.28"), Decimal("0.42")),
        served.selector: OfferingRates(Decimal("9"), Decimal("10")),
    }

    record = read_routing_plan(_routing_plan_record(plan, served, prices))

    prices.known_rates.assert_called_once_with([("deepseek", "deepseek-v3", True), ("fireworks", "deepseek-v3", False)])
    assert record is not None and record.first_choice_rates is not None
    assert record.first_choice_rates.input_per_million == 0.28
    assert record.attempts[0].rates == record.first_choice_rates
    assert record.attempts[1].rates is not None and record.attempts[1].rates.input_per_million == 0.56


def test_a_row_its_first_choice_served_carries_no_plan() -> None:
    first = Attempt(1, "openai", LLMProvider.OPENAI, "gpt-5")
    plan = CompiledPlan(
        policy_name="coding-default",
        attempts=[first, Attempt(2, "anthropic", LLMProvider.ANTHROPIC, "claude-sonnet-4-5")],
        ranking=PlanRanking(first_choice=first.selector, same_model=False),
    )
    assert _routing_plan_record(plan, first) is None
    assert _routing_plan_record(plan, plan.attempts[1]) == {
        "first_choice": "openai:gpt-5",
        "same_model": False,
        "pinned": False,
        "attempts": [{"selector": "openai:gpt-5"}, {"selector": "anthropic:claude-sonnet-4-5"}],
        "dropped": [],
    }


def test_fixed_tool_charges_do_not_create_a_routing_premium() -> None:
    outcome = routing_outcome(_row(tool_cost=Decimal("0.01"), cost=Decimal("0.01322")), _plan())
    assert outcome.move is None
    assert outcome.first_choice_cost == Decimal("0.01322")


def test_first_choice_uses_claude_one_hour_cache_writes() -> None:
    plan = _plan(
        first_choice="anthropic:claude-sonnet",
        first_choice_rates={"input_per_million": 0.1, "output_per_million": 1.0, "cache_write_per_million": 0.125},
    )
    row = _row(
        prompt_tokens=0,
        completion_tokens=0,
        cache_write_tokens=4000,
        cache_write_1h_tokens=4000,
        cost=Decimal("0.0008"),
    )
    outcome = routing_outcome(row, plan)
    assert outcome.first_choice_cost == Decimal("0.0008")
    assert outcome.move is None
