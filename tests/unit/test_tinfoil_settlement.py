"""What a Tinfoil request is charged: its tokens at the deployment's rate, and its web search as a provider search."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from gateway.models.pricing import ModelPricing
from gateway.models.usage import UsageLog
from gateway.services import pricing_service
from gateway.services.inference import TinfoilSettlement
from gateway.services.log_writer import _llm_call
from gateway.services.pricing import ModelSearchRate, ToolCharges, charge_tool_calls
from gateway.services.pricing._tool_pricing import tool_rate_lookup
from gateway.services.pricing_service import ResolvedPricing, _first_tool_rate
from gateway.services.providers import TinfoilUsage
from gateway.types.tool_charges import LabelCalls

pytestmark = pytest.mark.asyncio

LABEL = "tinfoil:gpt-oss-120b"
NOW = datetime(2026, 12, 11, tzinfo=UTC)
# Tinfoil's list price for gpt-oss-120b: $0.15 in, $0.60 out, per million tokens.
REPORT = (
    "prompt=6169,completion=402,total=6571,cached_prompt_tokens=1344,model=gpt-oss-120b,"
    "web_search_calls=1,other_cost_usd=0.0002,cost_usd=0.05136655"
)
TOKENS = Decimal("0.001167")
PRICING = ResolvedPricing(
    ModelPricing(
        model_key=LABEL,
        input_price_per_million=Decimal("0.15"),
        output_price_per_million=Decimal("0.60"),
        cache_read_price_per_million=Decimal("0.15"),
    ),
    "deployment",
)
TOKEN_RATES = {
    "input": Decimal("0.15"),
    "output": Decimal("0.60"),
    "cache_read": Decimal("0.15"),
    "cache_write": Decimal("0.15"),
}


class Harness:
    def __init__(self, *, deployment_paid: bool = False, list_price: bool = True, fail: bool = False) -> None:
        self.charged: list[tuple[Decimal | None, dict[str, Any]]] = []
        self.reconciled: list[Decimal] = []
        self.priced: list[tuple[Sequence[LabelCalls], ModelSearchRate | None]] = []
        self.rows: list[UsageLog] = []
        self._fail = fail
        harness = self

        class Charge:
            async def settle(self, cost: Decimal | None, **kwargs: Any) -> None:
                harness.charged.append((cost, kwargs))

        class Writer:
            async def put(self, row: UsageLog) -> None:
                harness.rows.append(row)

        async def reconcile(cost: Decimal, tokens: int) -> None:
            self.reconciled.append(cost)

        async def noop() -> None:
            return None

        self.settlement = TinfoilSettlement(
            Charge() if deployment_paid else None,  # type: ignore[arg-type]
            reconcile=reconcile,
            refund=noop,
            savepoint=lambda: nullcontext(),
            discard=noop,
            price_tools=self._price,
            label=LABEL,
            hold=Decimal(1),
            hold_tokens=1,
            log_writer=Writer(),  # type: ignore[arg-type]
        )

    async def _price(
        self, calls: Sequence[LabelCalls], as_of: datetime, search_rate: ModelSearchRate | None
    ) -> ToolCharges:
        if self._fail:
            msg = "pricing lookup failed"
            raise RuntimeError(msg)
        self.priced.append((calls, search_rate))
        rates = {}
        for entry in calls:
            lookup = tool_rate_lookup(entry)
            if lookup is not None:
                rates[lookup] = _first_tool_rate(lookup, {}, {}, as_of, search_rate)
        return charge_tool_calls(calls, rates)

    async def run(self, report: str, pricing: ResolvedPricing | None = PRICING) -> UsageLog:
        def usage_row(status: str, **outcome: Any) -> UsageLog:
            return UsageLog(
                id="row", model="gpt-oss-120b", endpoint="/v1/tinfoil/chat", status=status, timestamp=NOW, **outcome
            )

        upstream = SimpleNamespace(status_code=200, usage=TinfoilUsage.parse(report), sealed=True, complete=True)
        await self.settlement.settle(upstream, usage_row=usage_row, pricing_found=pricing)  # type: ignore[arg-type]
        return self.rows[0]


@pytest.fixture(autouse=True)
def default_pricing() -> Generator[None]:
    pricing_service.configure_default_pricing(True)
    yield
    pricing_service.configure_default_pricing(False)


async def test_a_search_is_one_provider_search_at_the_list_price() -> None:
    harness = Harness()

    row = await harness.run(REPORT)

    assert row.cost == TOKENS + Decimal("0.0002") + Decimal("0.05")
    assert row.tool_cost == Decimal("0.05")
    assert harness.reconciled == [row.cost]
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1
    assert (row.billing_meters or {})["tools"]["web_search"]["unit_rate"] == 0.05
    line = (row.pricing_breakdown or [])[-1]
    assert (line["label"], line["units"], line["cost"]) == ("tinfoil:web_search", 1, 0.05)
    assert line["per"] == "request"
    assert row.token_rates == TOKEN_RATES


async def test_however_many_searches_it_ran_the_request_is_billed_one() -> None:
    harness = Harness()

    row = await harness.run(REPORT.replace("web_search_calls=1", "web_search_calls=4"))

    assert row.tool_cost == Decimal("0.05")


async def test_a_request_that_did_not_search_has_no_tool_charge() -> None:
    harness = Harness()

    row = await harness.run(REPORT.replace("web_search_calls=1", "web_search_calls=0"))

    assert row.tool_cost == Decimal(0)
    assert row.cost == TOKENS + Decimal("0.0002")
    assert "tools" not in (row.billing_meters or {})
    assert all(line.get("label") != "tinfoil:web_search" for line in row.pricing_breakdown or [])
    assert harness.priced == []
    assert row.token_rates == TOKEN_RATES


async def test_a_search_with_no_price_is_charged_at_least_what_tinfoil_reports() -> None:
    pricing_service.configure_default_pricing(False)
    harness = Harness()

    row = await harness.run(REPORT)

    assert row.cost == Decimal("0.05136655")
    assert row.tool_cost == Decimal(0)
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1
    assert not row.token_rates


async def test_a_priced_search_is_not_floored_at_tinfoils_cost() -> None:
    harness = Harness()

    row = await harness.run(REPORT.replace("cost_usd=0.05136655", "cost_usd=9"))

    assert row.cost == TOKENS + Decimal("0.0002") + Decimal("0.05")


async def test_an_unpriced_model_is_charged_tinfoils_cost_without_counting_the_search_twice() -> None:
    harness = Harness()

    row = await harness.run(REPORT, pricing=None)

    assert row.cost == Decimal("0.05136655")
    assert row.tool_cost == Decimal(0)
    assert "tools" not in (row.billing_meters or {})
    assert harness.priced == []
    assert not row.token_rates


async def test_a_failed_price_lookup_settles_on_tinfoils_cost() -> None:
    harness = Harness(fail=True)

    row = await harness.run(REPORT)

    assert row.cost == Decimal("0.05136655")
    assert row.tool_cost is None
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1
    assert harness.reconciled == [row.cost]
    assert not row.token_rates


async def test_a_deployment_paid_search_is_charged_to_the_organization_with_the_request() -> None:
    harness = Harness(deployment_paid=True)

    row = await harness.run(REPORT)

    [(cost, kwargs)] = harness.charged
    assert cost == row.cost == row.deployment_paid_cost == TOKENS + Decimal("0.0002") + Decimal("0.05")
    assert row.tool_cost == Decimal("0.05")
    assert kwargs["tools"] == {}
    [(calls, _)] = harness.priced
    assert [entry.deployment_paid for entry in calls] == [True]


async def test_a_search_on_the_organizations_own_key_is_not_deployment_paid() -> None:
    harness = Harness()

    row = await harness.run(REPORT)

    [(calls, _)] = harness.priced
    assert [entry.deployment_paid for entry in calls] == [False]
    assert row.deployment_paid_cost is None
    assert harness.charged == []


async def test_an_unpriced_search_under_the_token_cost_keeps_the_token_rates() -> None:
    pricing_service.configure_default_pricing(False)
    harness = Harness()

    row = await harness.run(REPORT.replace("cost_usd=0.05136655", "cost_usd=0.000001"))

    assert row.cost == TOKENS + Decimal("0.0002")
    assert row.token_rates == TOKEN_RATES


async def test_cached_tokens_are_counted_inside_the_prompt_on_the_trace() -> None:
    harness = Harness()

    call = _llm_call(await harness.run(REPORT))

    assert (call.input_tokens, call.cache_read_tokens) == (6169, 1344)
