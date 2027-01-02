"""Unit tests for the mid-failover reservation top-up (issue #463).

``top_up_reservation_for_attempt`` is the only thing stopping a fallover to a
pricier candidate from spending past a cap the budget gate already approved. The
gate runs once, against the head candidate, so without this a policy whose
``on_failure`` chain climbs in price would serve the expensive model on the cheap
model's hold.

It also carries the ``require_pricing`` gate for fallback candidates, for the
same reason: the admission gate prices only the head, so an unpriced model that
would 402 when named directly would otherwise serve, and log ``cost=null``,
purely by being reached as a fallback.

These are pure unit tests. ``resolve_model_pricing`` and ``increase_reservation``
are stubbed, so what is pinned is the decision logic: when the hold grows, by how
much, when it does not, and which failure the caller sees.
"""

import logging
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm import LLMProvider
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

import gateway.api.routes._pipeline as pipeline
from gateway.api.routes._attempts import CandidateCannotServe
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import BUDGET_EXCEEDED, PRICING_REQUIRED, error_headers
from gateway.exceptions.budget_exceptions import ProviderSpendCeilingExceededError, SpendCeilingExceededError
from gateway.log_config import logger as gateway_logger
from gateway.services import model_catalog_service, pricing_service
from gateway.services.budgets import EstimateInputs, ReservationHandle
from gateway.services.catalog import ModelLimits
from gateway.types.attempt import Attempt
from gateway.types.models_dev import parse_catalog

# Cost the stubbed estimator returns per (instance, model), standing in for the
# real pricing lookup plus `estimate_cost`.
_PRICES = {
    ("openai", "cheap"): 1.0,
    ("openai", "same"): 5.0,
    ("anthropic", "pricey"): 9.0,
}


def _attempt(position: int, instance: str, model: str) -> Attempt:
    return Attempt(
        position=position,
        instance=instance,
        provider=LLMProvider.OPENAI,
        model=model,
        kwargs={"api_key": "sk-test"},
    )


def _ctx(
    *,
    estimate: Decimal = Decimal(5),
    counts_toward_budget: bool = True,
    require_pricing: bool = False,
    db: object | None = object(),
    reservation: ReservationHandle | None = None,
    estimate_inputs: object | None = None,
    tool_hold: Decimal = Decimal(0),
) -> Any:
    """A context carrying only what the top-up reads.

    Deliberately a SimpleNamespace rather than a real ``RequestContext``: the
    function touches six attributes, and building the real thing would drag in
    auth, rate limiting, and the allow-list resolver for no added coverage.
    """
    return SimpleNamespace(
        db=cast(AsyncSession, db) if db is not None else None,
        uow=object(),
        rate_limit_grant=None,
        # Resolved once in the preamble on a real request. None is "this
        # organization has no rate override", so the top-up prices against the
        # deployment list, which is what ``_PRICES`` below stands in for.
        organization_id=None,
        # No memo, as for a context the preamble priced nothing on: the top-up resolves its own.
        prices=None,
        reservation=reservation
        or ReservationHandle(
            user_id="user-1",
            estimate=estimate,
            reserved=True,
            strategy="for_update",
            counts_toward_budget=counts_toward_budget,
            scope_ceilings=(),
        ),
        estimate_inputs=(
            estimate_inputs
            if estimate_inputs is not None
            else EstimateInputs(prompt_chars=400, max_output_tokens=100, default_output_tokens=100)
        ),
        config=GatewayConfig(require_pricing=require_pricing),
        workspace_id=None,
        tool_hold=tool_hold,
        stored_state_refusal=None,
    )


@pytest.fixture
def increases(monkeypatch: pytest.MonkeyPatch) -> list[Decimal]:
    """Record every size a top-up grows the reservation to, with pricing stubbed from ``_PRICES``."""
    recorded: list[Decimal] = []

    async def fake_find_pricing(_db: Any, instance: str, model: str, *, organization_id: Any, **_kwargs: Any) -> Any:
        # ``organization_id`` is named, and deliberately has no default, so this
        # fake stops binding if the real call site drops the keyword. With a
        # default it would bind cleanly and the regression would pass silently,
        # which is the opposite of what naming it here is for.
        price = _PRICES.get((instance, model))
        if price is None:
            return None
        rate = SimpleNamespace(unit="token", price=price, input_price_per_million=price, output_price_per_million=price)
        return SimpleNamespace(pricing=rate)

    def fake_estimate(self: EstimateInputs, pricing: Any) -> Decimal:
        return Decimal(0) if pricing is None else Decimal(str(pricing.price))

    limits = {("openai", "cheap"): 2_000, ("openai", "same"): 2_000, ("anthropic", "pricey"): 8_000}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get((provider, model_id)))

    async def fake_increase(_db: Any, _handle: Any, *, estimate: Decimal, **_kwargs: Any) -> None:
        recorded.append(estimate)

    # The top-up prices through the request's price memo, which resolves here.
    monkeypatch.setattr(pricing_service, "resolve_model_pricing", fake_find_pricing)
    monkeypatch.setattr(EstimateInputs, "estimate", fake_estimate)
    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(pipeline, "increase_reservation", fake_increase)
    return recorded


@pytest.mark.asyncio
async def test_a_fallback_grows_the_hold_to_its_own_estimate(increases: list[Decimal]) -> None:
    """The candidate's whole estimate, because each leg grows only by what it lacks of it."""
    await pipeline.top_up_reservation_for_attempt(_ctx(estimate=Decimal(5)), _attempt(2, "anthropic", "pricey"))
    assert increases == [Decimal(9)]


@pytest.mark.asyncio
async def test_a_fallback_keeps_the_hold_of_the_tool_calls_already_run(increases: list[Decimal]) -> None:
    """Tool calls are billed whichever attempt wins, so their hold stays on top of the fallback's estimate."""
    ctx = _ctx(estimate=Decimal(5), tool_hold=Decimal("0.02"))
    await pipeline.top_up_reservation_for_attempt(ctx, _attempt(2, "anthropic", "pricey"))
    assert increases == [Decimal("9.02")]


@pytest.mark.asyncio
async def test_a_refused_top_up_stops_the_chain_with_the_failover_detail(
    monkeypatch: pytest.MonkeyPatch, increases: list[Decimal]
) -> None:
    """The refusal is reported as its own condition rather than as a generic
    budget rejection: the caller was admitted, so "you are out of budget" alone
    would look like the gate contradicting itself.
    """

    async def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise HTTPException(status_code=402, detail="budget exceeded")

    monkeypatch.setattr(pipeline, "increase_reservation", refuse)

    with pytest.raises(HTTPException) as exc_info:
        await pipeline.top_up_reservation_for_attempt(_ctx(estimate=Decimal(5)), _attempt(2, "anthropic", "pricey"))

    assert exc_info.value.status_code == 402
    assert exc_info.value.detail == pipeline.budget_exhausted_mid_failover_detail()
    assert "failing over" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_a_refused_top_up_keeps_the_budget_code(
    monkeypatch: pytest.MonkeyPatch, increases: list[Decimal]
) -> None:
    """The detail is replaced, but the code and scope a client maps the refusal by are not."""
    refusal_headers = error_headers(BUDGET_EXCEEDED, budget_scope="user")

    async def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise HTTPException(status_code=403, detail="budget exceeded", headers=refusal_headers)

    monkeypatch.setattr(pipeline, "increase_reservation", refuse)

    with pytest.raises(HTTPException) as exc_info:
        await pipeline.top_up_reservation_for_attempt(_ctx(estimate=Decimal(5)), _attempt(2, "anthropic", "pricey"))

    assert exc_info.value.detail == pipeline.budget_exhausted_mid_failover_detail()
    assert exc_info.value.headers == refusal_headers


@pytest.mark.asyncio
async def test_an_unpriced_fallback_is_refused_under_require_pricing(increases: list[Decimal]) -> None:
    """Otherwise a model that 402s when named directly serves for free by being
    reached as a fallback, and logs cost=null.
    """
    with pytest.raises(HTTPException) as exc_info:
        await pipeline.top_up_reservation_for_attempt(
            _ctx(require_pricing=True), _attempt(2, "openai", "no-such-model")
        )

    assert exc_info.value.status_code == 402
    assert increases == []


@pytest.mark.asyncio
async def test_an_unpriced_fallback_is_allowed_when_require_pricing_is_off(increases: list[Decimal]) -> None:
    await pipeline.top_up_reservation_for_attempt(_ctx(require_pricing=False), _attempt(2, "openai", "no-such-model"))
    assert increases == [Decimal(0)]


@pytest.mark.asyncio
async def test_a_budget_exempt_request_skips_the_pricing_gate(increases: list[Decimal]) -> None:
    """A request that is never debited cannot overshoot a cap, so the gate does
    not apply to it. Matches the admission-time rule.
    """
    await pipeline.top_up_reservation_for_attempt(
        _ctx(require_pricing=True, counts_toward_budget=False), _attempt(2, "openai", "no-such-model")
    )
    assert increases == [Decimal(0)]


@pytest.mark.asyncio
async def test_no_reservation_means_nothing_to_top_up(increases: list[Decimal]) -> None:
    """Budget enforcement disabled, or a user with no budget: there is no hold to
    grow, so the chain proceeds rather than failing on a missing handle.
    """
    ctx = _ctx()
    ctx.reservation = None
    await pipeline.top_up_reservation_for_attempt(ctx, _attempt(2, "anthropic", "pricey"))
    assert increases == []


@pytest.mark.asyncio
async def test_no_estimate_inputs_means_nothing_to_reprice(increases: list[Decimal]) -> None:
    ctx = _ctx()
    ctx.estimate_inputs = None
    await pipeline.top_up_reservation_for_attempt(ctx, _attempt(2, "anthropic", "pricey"))
    assert increases == []


class _Budgets:
    """Stands in for the budget service a move goes through, recording the provider of each move."""

    def __init__(self) -> None:
        self.moves: list[str] = []
        self.error: BaseException | None = None
        # The request size each move was priced from, so a candidate's own output limit is visible.
        self.sizes: list[Any] = []

    async def move_reservation(self, _handle: Any, attempt: Attempt, **kwargs: Any) -> None:
        self.moves.append(attempt.instance)
        self.sizes.append(kwargs.get("estimate_inputs"))
        if self.error is not None:
            raise self.error


@pytest.fixture
def budgets(monkeypatch: pytest.MonkeyPatch) -> _Budgets:
    fake = _Budgets()
    monkeypatch.setattr(pipeline, "get_budget_service", lambda _uow, _db: fake)
    return fake


def _refused_by(provider_key_id: str | None) -> SpendCeilingExceededError:
    error = ProviderSpendCeilingExceededError if provider_key_id is not None else SpendCeilingExceededError
    return error("Workspace has exceeded budget limit", scope_type="workspace")


@pytest.mark.asyncio
async def test_a_fallback_is_moved_onto_its_providers_budgets(budgets: _Budgets) -> None:
    await pipeline.move_reservation_for_attempt(_ctx(), _attempt(2, "anthropic", "pricey"))

    assert budgets.moves == ["anthropic"]


@pytest.mark.asyncio
async def test_a_fallback_is_moved_at_its_own_output_limit(budgets: _Budgets, monkeypatch: pytest.MonkeyPatch) -> None:
    """The move holds the candidate's ceilings, so it prices the candidate's own output limit, not the head's."""
    limits = {("openai", "cheap"): 16_000, ("anthropic", "pricey"): 8_000}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get((provider, model_id)))

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    head = EstimateInputs(
        prompt_chars=400, max_output_tokens=100_000, default_output_tokens=100, model_output_limit=16_000
    )

    await pipeline.move_reservation_for_attempt(_ctx(estimate_inputs=head), _attempt(2, "anthropic", "pricey"))

    assert budgets.sizes[0].model_output_limit == 8_000
    assert budgets.sizes[0].estimated_output_tokens() == 8_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instance", ["team-openai", "hosted-openai@eu"], ids=["organization key slug", "hosted region"]
)
async def test_a_fallback_is_moved_at_the_limit_of_the_implementation_that_serves_it(
    budgets: _Budgets, monkeypatch: pytest.MonkeyPatch, instance: str
) -> None:
    """A move onto a slug's or a region's budgets asks models.dev by its implementation, not by its name."""

    def fake_limits(
        _config: Any, _catalog: Any, _model_key: str, _organization_id: Any = None, *, provider_type: Any = None
    ) -> Any:
        return ModelLimits(context_window=None, max_output_tokens=4_096 if provider_type == "openai" else None)

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    head = EstimateInputs(prompt_chars=400, max_output_tokens=1_000_000, default_output_tokens=100)

    await pipeline.move_reservation_for_attempt(_ctx(estimate_inputs=head), _attempt(2, instance, "gpt-4"))

    assert budgets.sizes[0].model_output_limit == 4_096


@pytest.mark.asyncio
async def test_every_candidate_is_moved_when_the_walk_admits_it(budgets: _Budgets) -> None:
    admit = pipeline._candidate_admission(_ctx())

    await admit(_attempt(1, "openai", "cheap"))
    await admit(_attempt(2, "anthropic", "pricey"))

    assert budgets.moves == ["openai", "anthropic"]


@pytest.mark.asyncio
async def test_a_fallback_whose_providers_budget_is_full_is_skipped(budgets: _Budgets) -> None:
    """A full budget on the fallback's provider says nothing about the next candidate, so the walk moves on."""
    budgets.error = _refused_by("anthropic")

    with pytest.raises(CandidateCannotServe) as exc_info:
        await pipeline.move_reservation_for_attempt(_ctx(), _attempt(2, "anthropic", "pricey"))

    refusal = exc_info.value.refusal
    assert (refusal.status_code, refusal.detail) == (403, "Workspace has exceeded budget limit")
    assert refusal.headers == error_headers(BUDGET_EXCEEDED, budget_scope="workspace")


@pytest.mark.asyncio
async def test_a_full_budget_on_every_provider_stops_the_chain(budgets: _Budgets) -> None:
    budgets.error = _refused_by(None)

    with pytest.raises(HTTPException) as exc_info:
        await pipeline.move_reservation_for_attempt(_ctx(), _attempt(2, "anthropic", "pricey"))

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == pipeline.budget_exhausted_mid_failover_detail()
    assert exc_info.value.headers == error_headers(BUDGET_EXCEEDED, budget_scope="workspace")


@pytest.mark.asyncio
async def test_a_database_failure_during_a_move_stops_the_chain(budgets: _Budgets) -> None:
    """A database failure is not the provider's, so the walk must not try the next candidate as if it were."""
    budgets.error = OperationalError("UPDATE scoped_budgets", {}, Exception("connection lost"))

    with pytest.raises(HTTPException) as exc_info:
        await pipeline.move_reservation_for_attempt(_ctx(), _attempt(2, "anthropic", "pricey"))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == pipeline.BUDGETS_UNAVAILABLE_DETAIL


@pytest.mark.asyncio
async def test_a_database_failure_during_a_move_is_logged_without_its_message(
    budgets: _Budgets, caplog: pytest.LogCaptureFixture
) -> None:
    """A database error's message can carry the row it touched, so it is described, not logged."""
    budgets.error = OperationalError("UPDATE scoped_budgets", {}, Exception("DETAIL: Failing row contains (secret)"))
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.ERROR, logger="gateway")
    try:
        with pytest.raises(HTTPException):
            await pipeline.move_reservation_for_attempt(_ctx(), _attempt(2, "anthropic", "pricey"))
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [record] = [r for r in caplog.records if "Could not move the reservation" in r.getMessage()]
    assert record.getMessage().endswith(": OperationalError Exception")
    assert record.exc_info is None
    assert "Failing row" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instance", ["team-openai", "hosted-openai@eu"], ids=["organization key slug", "hosted region"]
)
async def test_a_fallback_is_held_at_the_limit_of_the_implementation_that_serves_it(
    monkeypatch: pytest.MonkeyPatch, instance: str
) -> None:
    """The top-up asks models.dev by the candidate's implementation, which a slug or a region's name is not."""
    limits: list[int | None] = []

    def fake_limits(
        _config: Any, _catalog: Any, _model_key: str, _organization_id: Any = None, *, provider_type: Any = None
    ) -> Any:
        return ModelLimits(context_window=None, max_output_tokens=4_096 if provider_type == "openai" else None)

    def fake_estimate(self: EstimateInputs, _pricing: Any) -> Decimal:
        limits.append(self.model_output_limit)
        return Decimal(1)

    async def exists(_db: Any, _instance: str, _model: str, *, organization_id: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(pricing=SimpleNamespace(unit="token", input_price_per_million=1.0))

    async def keep(_db: Any, _handle: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(EstimateInputs, "estimate", fake_estimate)
    monkeypatch.setattr(pricing_service, "resolve_model_pricing", exists)
    monkeypatch.setattr(pipeline, "increase_reservation", keep)
    head = EstimateInputs(prompt_chars=400, max_output_tokens=1_000_000, default_output_tokens=100)

    await pipeline.top_up_reservation_for_attempt(
        _ctx(estimate=Decimal(1), estimate_inputs=head), _attempt(2, instance, "gpt-4")
    )

    assert limits == [4_096]


@pytest.mark.asyncio
async def test_a_fallback_grows_the_token_hold_to_its_own_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fallback that writes more than the head grows the token hold too, or a token ceiling keeps the head's.

    Dollars and tokens are both the request's size, and a failover's size is the candidate's: growing only the
    dollars lets the larger model write past a ceiling that never saw its output.
    """
    held: list[tuple[Decimal, int]] = []

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, _model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=4_000 if provider == "anthropic" else None)

    def fake_estimate(self: EstimateInputs, _pricing: Any) -> Decimal:
        return Decimal(9)

    async def exists(_db: Any, instance: str, model: str, *, organization_id: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(pricing=SimpleNamespace(unit="token", input_price_per_million=1.0))

    async def keep(_db: Any, _handle: Any, *, estimate: Decimal, tokens: int = 0, **_kwargs: Any) -> None:
        held.append((estimate, tokens))

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(EstimateInputs, "estimate", fake_estimate)
    monkeypatch.setattr(pricing_service, "resolve_model_pricing", exists)
    monkeypatch.setattr(pipeline, "increase_reservation", keep)
    head = EstimateInputs(prompt_chars=400, max_output_tokens=10_000, default_output_tokens=100)

    await pipeline.top_up_reservation_for_attempt(
        _ctx(estimate=Decimal(5), estimate_inputs=head), _attempt(2, "anthropic", "pricey")
    )

    # The prompt's hundred tokens and the candidate's four thousand, not the head's ten thousand.
    assert held == [(Decimal(9), 100 + 4_000)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instance", ["team-openai", "hosted-openai@eu"], ids=["organization key slug", "hosted region"]
)
async def test_a_candidate_is_looked_up_under_the_implementation_that_serves_it(instance: str) -> None:
    """A slug and a region are names of their own, and models.dev lists the model under its implementation.

    Asking by the name finds no metadata entry, so a declared million-token cap is priced uncapped; the
    implementation the candidate resolved to is what the catalog is asked by.
    """
    doc = {
        "openai": {
            "models": {
                "gpt-4": {"id": "gpt-4", "name": "GPT-4", "limit": {"context": 128_000, "output": 4_096}},
            }
        }
    }
    head = EstimateInputs(prompt_chars=400, max_output_tokens=1_000_000, default_output_tokens=100)

    with patch.object(model_catalog_service, "_fallback", return_value=parse_catalog(doc)):
        inputs = pipeline._with_candidate_limits(
            head, GatewayConfig(), instance, "gpt-4", None, LLMProvider.OPENAI.value
        )

    assert inputs.model_output_limit == 4_096
    assert inputs.estimated_output_tokens() == 4_096


@pytest.mark.asyncio
async def test_a_fallback_is_held_at_its_own_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 16k head can fall back to a model that writes less, or to one the catalog does not describe.

    The hold is what the candidate would cost, so it takes that candidate's own output limit, and none at all
    where the catalog knows none: reusing the head's would over-hold the smaller model and invent a limit for
    the undescribed one.
    """
    head = EstimateInputs(
        prompt_chars=400, max_output_tokens=100_000, default_output_tokens=100, model_output_limit=16_000
    )
    limits = {("anthropic", "pricey"): 8_000}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get((provider, model_id)))

    priced: list[int | None] = []

    def fake_estimate(self: EstimateInputs, _pricing: Any) -> Decimal:
        priced.append(self.model_output_limit)
        return Decimal(1)

    async def exists(_db: Any, instance: str, model: str, *, organization_id: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(pricing=SimpleNamespace(unit="token", input_price_per_million=1.0))

    async def keep(_db: Any, _handle: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(EstimateInputs, "estimate", fake_estimate)
    monkeypatch.setattr(pricing_service, "resolve_model_pricing", exists)
    monkeypatch.setattr(pipeline, "increase_reservation", keep)

    await pipeline.top_up_reservation_for_attempt(
        _ctx(estimate=Decimal(1), estimate_inputs=head), _attempt(2, "anthropic", "pricey")
    )
    await pipeline.top_up_reservation_for_attempt(
        _ctx(estimate=Decimal(1), estimate_inputs=head), _attempt(2, "openai", "cheap")
    )

    # The smaller model's own limit, and no limit at all for the one models.dev does not describe.
    assert priced == [8_000, None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "skipped"),
    [
        (HTTPException(status_code=402, detail="no price", headers=error_headers(PRICING_REQUIRED)), True),
        (HTTPException(status_code=403, detail="over budget", headers=error_headers(BUDGET_EXCEEDED)), False),
    ],
)
async def test_a_hosted_candidate_with_no_rate_is_skipped_and_one_over_budget_stops_the_chain(
    monkeypatch: pytest.MonkeyPatch, refusal: HTTPException, skipped: bool
) -> None:
    async def serve(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(instance="openai", provider=LLMProvider.OPENAI, kwargs={})

    async def grow(*_args: Any, **_kwargs: Any) -> None:
        raise refusal

    monkeypatch.setattr(pipeline, "serve_on_hosted_provider", serve)
    monkeypatch.setattr(pipeline, "_grow_reservation", grow)
    ctx = _ctx()
    ctx.workspace_id = None
    ctx.country_gate = None
    ctx.plan = None
    credential = pipeline._hosted_candidate(ctx, port=cast(Any, object()), billing=cast(Any, object()))

    with pytest.raises(CandidateCannotServe if skipped else HTTPException) as exc_info:
        await credential(_attempt(2, "openai", "gpt-4o"))

    assert (exc_info.value.refusal if isinstance(exc_info.value, CandidateCannotServe) else exc_info.value) is refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(("priced_when_deployment_paid", "admitted"), [(True, True), (False, False)])
async def test_a_fallback_priced_only_at_the_deployments_rate_admits_the_plan(
    monkeypatch: pytest.MonkeyPatch, priced_when_deployment_paid: bool, admitted: bool
) -> None:
    """Who pays for a fallback is known only once the walk resolves its credential, so either rate admits it."""

    class _Prices:
        async def prime(self, _candidates: Any) -> None:
            return None

        async def resolve(self, _db: Any, _instance: str, _model: str, *, deployment_paid: bool) -> Any:
            return SimpleNamespace(pricing=object() if deployment_paid and priced_when_deployment_paid else None)

    monkeypatch.setattr(pipeline, "pricing_required_but_missing", lambda pricing, **_kwargs: pricing is None)
    plan = SimpleNamespace(attempts=[_attempt(1, "openai", "brand-new"), _attempt(2, "openai", "hosted-only")])

    admitting = await pipeline._first_priced_later_candidate(
        cast(AsyncSession, object()), cast(Any, _Prices()), cast(Any, plan), require_pricing=True
    )

    assert (admitting is not None) is admitted


@pytest.mark.asyncio
async def test_the_later_candidates_prices_are_read_in_one_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pricing an unpriced head's fallbacks one model at a time would be an N+1 on the request path."""
    primed: list[list[tuple[str, str]]] = []

    class _Prices:
        async def prime(self, candidates: Any) -> None:
            primed.append(list(candidates))

        async def resolve(self, _db: Any, _instance: str, model: str, *, deployment_paid: bool) -> Any:
            return SimpleNamespace(pricing=object() if model == "priced" else None)

    monkeypatch.setattr(pipeline, "pricing_required_but_missing", lambda pricing, **_kwargs: pricing is None)
    plan = SimpleNamespace(
        attempts=[_attempt(1, "openai", "head"), _attempt(2, "openai", "unpriced"), _attempt(3, "anthropic", "priced")]
    )

    admitting = await pipeline._first_priced_later_candidate(
        cast(AsyncSession, object()), cast(Any, _Prices()), cast(Any, plan), require_pricing=True
    )

    assert admitting is not None
    assert admitting[0].model == "priced"
    assert primed == [[("openai", "unpriced"), ("anthropic", "priced")]]


class _NoopUow:
    async def __aenter__(self) -> "_NoopUow":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _make_budget_service_with_moves(moves: Any) -> Any:
    from gateway.services.budgets import _service as budget_service_module

    service = object.__new__(budget_service_module.BudgetService)
    service._uow = cast(Any, _NoopUow())
    service._moves = moves
    return service


@pytest.mark.asyncio
async def test_move_reservation_retries_transient_lock_error_and_retargets(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient SQLite 'database is locked' during a fallback move retries instead of refusing the fallback."""
    from gateway.services.budgets import _service as budget_service_module
    from gateway.services.budgets._reservation_moves import MoveOutcome

    monkeypatch.setattr(budget_service_module, "_MOVE_RETRY_BACKOFF", 0.0, raising=False)
    move_obj = SimpleNamespace(reservation_id="res-1", writes_row=False)
    retargeted: list[Any] = []
    calls = {"apply": 0, "landed": 0}

    class _FlakyMoves:
        async def plan(self, *_args: Any, **_kwargs: Any) -> Any:
            return move_obj

        async def apply(self, *_args: Any) -> MoveOutcome:
            calls["apply"] += 1
            if calls["apply"] <= 2:
                raise OperationalError("UPDATE scoped_budgets", {}, Exception("database is locked"))
            return MoveOutcome()

        async def landed(self, *_args: Any) -> bool:
            calls["landed"] += 1
            return False

        def retarget(self, _handle: Any, move: Any) -> None:
            retargeted.append(move)

    service = _make_budget_service_with_moves(_FlakyMoves())
    handle = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(1),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
        reservation_id="res-1",
    )

    async def _no_price(_i: str, _m: str) -> None:
        return None

    await service.move_reservation(
        handle, _attempt(2, "deepseek", "deepseek-v4-flash"), estimate_inputs=None, price_of=_no_price
    )

    assert calls["apply"] == 3
    assert calls["landed"] == 2
    assert retargeted == [move_obj]


@pytest.mark.asyncio
async def test_move_reservation_stops_retrying_when_landed_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """When _move_landed cannot reach the database, retrying could double-hold, so it re-raises."""
    from gateway.services.budgets import _service as budget_service_module
    from gateway.services.budgets._reservation_moves import MoveOutcome

    monkeypatch.setattr(budget_service_module, "_MOVE_RETRY_BACKOFF", 0.0, raising=False)
    move_obj = SimpleNamespace(reservation_id="res-1", writes_row=False)
    calls = {"apply": 0}

    class _DownMoves:
        async def plan(self, *_args: Any, **_kwargs: Any) -> Any:
            return move_obj

        async def apply(self, *_args: Any) -> MoveOutcome:
            calls["apply"] += 1
            raise OperationalError("UPDATE scoped_budgets", {}, Exception("connection lost"))

        async def landed(self, *_args: Any) -> bool:
            raise OperationalError("SELECT", {}, Exception("connection lost"))

        def retarget(self, _handle: Any, _move: Any) -> None:
            raise AssertionError("should not retarget")

    service = _make_budget_service_with_moves(_DownMoves())
    handle = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(1),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
        reservation_id="res-1",
    )

    async def _no_price(_i: str, _m: str) -> None:
        return None

    with pytest.raises(OperationalError):
        await service.move_reservation(
            handle, _attempt(2, "deepseek", "deepseek-v4-flash"), estimate_inputs=None, price_of=_no_price
        )

    assert calls["apply"] == 1


@pytest.mark.asyncio
async def test_move_reservation_does_not_retry_a_move_it_cannot_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no ledger row before the move and none written by it, a retry could release the dropped holds twice."""
    from gateway.services.budgets import _service as budget_service_module
    from gateway.services.budgets._reservation_moves import MoveOutcome

    monkeypatch.setattr(budget_service_module, "_MOVE_RETRY_BACKOFF", 0.0, raising=False)
    move_obj = SimpleNamespace(reservation_id="unwritten", writes_row=False)
    calls = {"apply": 0}

    class _LockedMoves:
        async def plan(self, *_args: Any, **_kwargs: Any) -> Any:
            return move_obj

        async def apply(self, *_args: Any) -> MoveOutcome:
            calls["apply"] += 1
            raise OperationalError("UPDATE scoped_budgets", {}, Exception("database is locked"))

        async def landed(self, *_args: Any) -> bool:
            return False

        def retarget(self, _handle: Any, _move: Any) -> None:
            raise AssertionError("should not retarget")

    service = _make_budget_service_with_moves(_LockedMoves())
    handle = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(1),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
    )

    async def _no_price(_i: str, _m: str) -> None:
        return None

    with pytest.raises(OperationalError):
        await service.move_reservation(
            handle, _attempt(2, "deepseek", "deepseek-v4-flash"), estimate_inputs=None, price_of=_no_price
        )

    assert calls["apply"] == 1


@pytest.mark.asyncio
async def test_move_reservation_does_not_retry_a_failed_pricing_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Planning queries pricing on the request's session, which a failed statement leaves aborted on PostgreSQL."""
    from gateway.services.budgets import _service as budget_service_module

    monkeypatch.setattr(budget_service_module, "_MOVE_RETRY_BACKOFF", 0.0, raising=False)
    calls = {"plan": 0}

    class _PricingFails:
        async def plan(self, *_args: Any, price_of: Any, **_kwargs: Any) -> Any:
            calls["plan"] += 1
            return await price_of("deepseek", "deepseek-v4-flash")

        async def apply(self, *_args: Any) -> Any:
            raise AssertionError("should not apply")

    service = _make_budget_service_with_moves(_PricingFails())
    handle = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(1),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
        reservation_id="res-1",
    )

    async def _locked_price(_i: str, _m: str) -> None:
        raise OperationalError("SELECT model_pricing", {}, Exception("database is locked"))

    with pytest.raises(OperationalError):
        await service.move_reservation(
            handle, _attempt(2, "deepseek", "deepseek-v4-flash"), estimate_inputs=None, price_of=_locked_price
        )

    assert calls["plan"] == 1
