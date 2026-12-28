"""Compare a served request with the first choice recorded at admission."""

from decimal import Decimal
from types import SimpleNamespace

from gateway.core.metered_pricing import calculate_token_cost
from gateway.models.usage import UsageLog
from gateway.schemas.usage_and_telemetry import RoutingMove, RoutingOutcome, RoutingPlanRecord


def routing_outcome(log: UsageLog, plan: RoutingPlanRecord | None) -> RoutingOutcome:
    if plan is None or plan.first_choice is None or log.status != "success":
        return RoutingOutcome()
    if f"{log.provider}:{log.model}" == plan.first_choice:
        return RoutingOutcome()
    rates = plan.first_choice_rates
    first_choice_cost = (
        calculate_token_cost(
            SimpleNamespace(
                model_key=plan.first_choice,
                input_price_per_million=Decimal(str(rates.input_per_million)),
                output_price_per_million=Decimal(str(rates.output_per_million)),
                cache_read_price_per_million=_rate(rates.cache_read_per_million),
                cache_write_price_per_million=_rate(rates.cache_write_per_million),
            ),
            input_tokens=log.prompt_tokens or 0,
            output_tokens=log.completion_tokens or 0,
            cache_tokens_included=bool(log.cache_tokens_in_prompt),
            cache_read_tokens=log.cache_read_tokens or 0,
            cache_write_tokens=log.cache_write_tokens or 0,
            cache_write_1h_tokens=log.cache_write_1h_tokens or 0,
        )
        if plan.same_model and rates is not None
        else None
    )
    # Compare whole request totals with the same tool charges on both sides.
    if first_choice_cost is not None and log.tool_cost is not None:
        first_choice_cost += log.tool_cost
    cost = log.cost if isinstance(log.cost, Decimal) else None
    if first_choice_cost is not None and cost is not None and cost <= first_choice_cost:
        return RoutingOutcome(first_choice_cost=first_choice_cost)
    position = log.attempt_position or 1
    move: RoutingMove = "fallback" if position > 1 else "pinned" if plan.pinned else "routed"
    return RoutingOutcome(move=move, first_choice_cost=first_choice_cost)


def _rate(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(value))
