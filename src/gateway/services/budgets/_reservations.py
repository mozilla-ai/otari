from __future__ import annotations

import contextlib
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from math import ceil
from typing import Any, Literal, cast

from any_llm import AnyLLM
from any_llm.exceptions import AnyLLMError
from any_llm.types.completion import CompletionUsage
from fastapi import HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core import error_codes
from gateway.core.config import END_USER_BUDGET_HEADER
from gateway.core.database import DATABASE_ERRORS
from gateway.core.metered_pricing import estimate_metered_cost, priced_per_request
from gateway.core.usage import cache_read_tokens_of, cache_write_tokens_of
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.budgets import (
    MAX_COUNT_LIMIT,
    RESERVATION_RELEASED,
    RESERVATION_SETTLED,
    SCOPE_API_TOKEN,
    Budget,
    BudgetResetLog,
)
from gateway.models.money import to_usd
from gateway.models.pricing import MAX_REPORTED_UNITS, ModelPricing
from gateway.models.users import User
from gateway.repositories.budgets import ApplicableCeiling, BudgetRepositories, HeldAmounts, ScopedBudgetRepository
from gateway.repositories.users_repository import get_active_user
from gateway.services.budgets import _ledger as ledger
from gateway.services.budgets._key_cap import _KeyCap
from gateway.services.budgets._periods import budget_window
from gateway.services.budgets._refusals import (
    BlockedAxis,
    KeyRefusalHint,
    blocked_on,
    end_user_fields,
    key_limit_detail,
    refusal_detail,
    user_subject,
)
from gateway.services.budgets._scoped_enforcement import (
    ApplicableBudget,
    BudgetScopeRequest,
    blocked_axis,
    get_provider_ceilings,
    get_scope_ceilings,
    roll_and_list_applicable,
    roll_ended_windows,
    scope_ids_for,
)
from gateway.services.budgets._scoped_enforcement import release as release_scoped
from gateway.services.budgets._scoped_enforcement import reserve as reserve_scoped
from gateway.services.budgets._scoped_enforcement import settle as settle_scoped
from gateway.services.pricing import (
    NO_FACTS,
    PriceFacts,
    Quantities,
    Slot,
    apply_rules,
    has_completion_meter,
    price_usage,
)
from gateway.services.pricing_service import find_model_pricing, is_free_pricing, search_unit_cost
from gateway.services.provider_kwargs import provider_key
from gateway.types.budget_state import BudgetState

BUDGET_EXCEEDED = Counter(
    "gateway_budget_exceeded",
    "Total number of budget exceeded events",
    registry=REGISTRY,
)

# Counters are NUMERIC(18, 6), so SQL constants must be Decimal: a bare float in a CASE arm or
# .values() makes PostgreSQL resolve the expression as double precision.
ZERO = Decimal(0)

# Fallback when a caller does not pass the deployment's ``budget_reservation_ttl_sec``. Fifteen
# minutes is well past the slowest request that uses it, and reclaiming a live hold is the one
# failure the TTL must not have.
DEFAULT_RESERVATION_TTL_SEC = 900


async def _active_user_with_budget(db: AsyncSession, user_id: str) -> tuple[User, Budget | None] | None:
    row = (
        await db.execute(
            select(User, Budget)
            .outerjoin(Budget, Budget.budget_id == User.budget_id)
            .where(User.user_id == user_id, User.deleted_at.is_(None))
            # The session commits rather than rolls back, so an identity-mapped
            # user would otherwise keep reservation counters older than the row.
            .execution_options(populate_existing=True)
        )
    ).first()
    return None if row is None else (row[0], row[1])


async def _cas_reset_user_budget(db: AsyncSession, user: User, budget: Budget, now: datetime) -> User:
    # Captured before the roll: rollback() expires ORM instances, so reading
    # user.user_id in the error path would attempt sync IO in the async
    # session (MissingGreenlet), masking the original commit error.
    user_id_str = user.user_id
    if await _roll_user_window(db, user, budget, now):
        try:
            await db.commit()
        except SQLAlchemyError as e:
            await db.rollback()
            logger.error("Failed to commit CAS budget reset for user '%s': %s", user_id_str, e)
            raise
        refreshed = await get_active_user(db, user_id_str)
        return refreshed or user

    # Commit the empty transaction rather than roll back: rollback() expires every instance in the
    # session and the caller still reads this user, its budget and the resolved prices.
    await db.commit()
    await db.refresh(user)
    return user


async def _roll_user_window(db: AsyncSession, user: User, budget: Budget, now: datetime) -> bool:
    """Start the user's next budget window if the current one ended by ``now``, and log it; whether this caller did.

    Never commits, so a caller can roll the window in the transaction that goes on to spend in it.
    """
    # Both cadences, through the one derivation: a calendar-aligned budget has no
    # ``budget_duration_sec``, and a null next reset never fires, so the row would never refill.
    window = budget_window(now, budget)
    started_at, next_reset_at = window if window is not None else (now, None)

    result = await db.execute(
        update(User)
        .where(
            User.user_id == user.user_id,
            User.deleted_at.is_(None),
            User.next_budget_reset_at.is_not(None),
            User.next_budget_reset_at <= now,
        )
        .values(
            spend=ZERO,
            # Every axis, for the reason ``spend`` is zeroed: the window is what a
            # counter counts over, so a rolled window starts each of them fresh.
            # The holds are left alone, so one taken before the roll is still
            # released against the right counter after it.
            current_tokens=0,
            current_requests=0,
            # The window's start, not ``now``: an aligned budget rolled late
            # belongs to the period it is in, not to the moment it was noticed.
            budget_started_at=started_at,
            next_budget_reset_at=next_reset_at,
        )
        .execution_options(synchronize_session=False)
    )

    rowcount = getattr(result, "rowcount", 0)
    if not rowcount or rowcount <= 0:
        return False
    db.add(
        BudgetResetLog(
            user_id=user.user_id,
            budget_id=budget.budget_id,
            previous_spend=user.spend,
            reset_at=now,
            next_reset_at=next_reset_at,
        )
    )
    return True


async def get_budget_state(
    db: AsyncSession, user_id: str, scope: BudgetScopeRequest | None = None, *, strategy: str = "for_update"
) -> BudgetState:
    if _normalize_strategy(strategy) == "disabled" or (
        scope is not None and scope.api_key is not None and scope.api_key.exclude_from_budget
    ):
        return BudgetState()
    caps: list[tuple[float, float]] = []
    row = (
        await db.execute(
            select(User.spend, User.reserved, User.next_budget_reset_at, Budget.max_budget)
            .outerjoin(Budget, User.budget_id == Budget.budget_id)
            .where(User.user_id == user_id, User.deleted_at.is_(None))
        )
    ).one_or_none()
    if row is not None:
        spend, reserved, next_reset_at, max_budget = row
        if max_budget is not None:
            # An ended window is rolled before the request reserves against it,
            # which zeroes recorded spend and keeps the holds.
            ended = next_reset_at is not None and datetime.now(UTC) >= next_reset_at
            recorded = ZERO if ended else spend or ZERO
            caps.append((float(recorded) + float(reserved or 0), float(max_budget)))

    if scope is not None:
        now = datetime.now(UTC)
        for ceiling in await get_scope_ceilings(db, user_id=user_id, scope=scope):
            if ceiling.provider_key_id is not None or ceiling.max_budget is None:
                continue
            ended = ceiling.period_end is not None and now >= ceiling.period_end
            recorded = ZERO if ended else ceiling.current_spend
            caps.append((float(recorded + ceiling.reserved_spend), float(ceiling.max_budget)))

    if not caps:
        return BudgetState()
    return BudgetState(
        used_pct=max(committed / cap * 100.0 if cap > 0 else 100.0 for committed, cap in caps),
        remaining_usd=min(max(0.0, cap - committed) for committed, cap in caps),
    )


async def _is_model_free(
    db: AsyncSession,
    model: str,
    *,
    pricing_provider: str | None = None,
    organization_id: uuid.UUID | None = None,
) -> bool:
    """organization_id decides whose rates apply, so freeness resolves exactly as the request is
    billed, including organization overrides to or from zero.
    """
    try:
        if pricing_provider is None:
            provider, model_name = AnyLLM.split_model_provider(model)
            pricing_provider = provider_key(provider) or None
        else:
            model_name = model
        pricing = await find_model_pricing(db, pricing_provider, model_name, organization_id=organization_id)
        return is_free_pricing(pricing)
    except (AnyLLMError, ValueError, SQLAlchemyError) as e:
        logger.warning("Failed to determine provider pricing: %s", e)

    return False


def _blocked_axis(
    budget: Budget,
    *,
    spend: Decimal,
    reserved: Decimal,
    tokens: int,
    reserved_tokens: int,
    requests: int,
    reserved_requests: int,
    amount: Decimal | None,
    held_tokens: int,
    held_requests: int,
    new_request: bool,
    resets_at: datetime | None,
) -> BlockedAxis:
    """Recompute which axis refused from the counters using the gate's own clauses, both of them, or
    an exact-fit refusal names no axis. The dollar axis is named budget, not spend, because
    callers key on that message.
    """
    axes: tuple[tuple[str, Decimal | int | None, Decimal | int, Decimal | int], ...] = (
        (
            "budget",
            budget.max_budget if amount is not None else None,
            to_usd(spend) + to_usd(reserved),
            to_usd(amount or ZERO),
        ),
        ("token", budget.token_limit, tokens + reserved_tokens, held_tokens),
        ("request", budget.request_limit, requests + reserved_requests, held_requests),
    )
    for name, cap, committed, wanted in axes:
        if cap is None:
            continue
        blocked = blocked_on(
            name,
            committed=Decimal(str(committed)),
            cap=Decimal(str(cap)),
            wanted=Decimal(str(wanted)),
            new_request=new_request,
        )
        if blocked is not None:
            return replace(blocked, resets_at=resets_at)
    return BlockedAxis("budget")


async def _key_limit_is_shared(db: AsyncSession, ceiling_id: str) -> bool:
    repositories = BudgetRepositories.on(db)
    ceiling = await repositories.ceilings.get(ceiling_id)
    budget = None if ceiling is None else await repositories.budgets.get(ceiling.budget_id)
    return budget is not None and await _KeyCap(repositories).is_shared(budget)


async def _scoped_refusal_detail(
    db: AsyncSession,
    refused: ApplicableBudget,
    blocked: BlockedAxis,
    *,
    new_request: bool,
    reserved_output_tokens: int | None,
    hint: KeyRefusalHint | None,
) -> str:
    if refused.scope_type == SCOPE_API_TOKEN:
        usage = await ScopedBudgetRepository(db).get_usage(refused.budget_id)
        detail = key_limit_detail(
            blocked,
            limit=None if usage is None else usage.max_budget,
            new_request=new_request,
            hint=hint,
            shared=hint is not None and hint.cli_key and await _key_limit_is_shared(db, refused.budget_id),
            reserved_output_tokens=reserved_output_tokens,
        )
        if detail is not None:
            return detail
    return refusal_detail(
        refused.subject, blocked, new_request=new_request, reserved_output_tokens=reserved_output_tokens
    )


def _budget_exceeded(
    detail: str,
    blocked: BlockedAxis,
    *,
    budget_scope: str,
    fields: dict[str, str] | None = None,
    end_user_budget_id: str | None = None,
) -> HTTPException:
    headers = error_codes.error_headers(
        error_codes.BUDGET_EXCEEDED,
        budget_scope=budget_scope,
        retry_after=blocked.retry_after(datetime.now(UTC)),
    )
    if end_user_budget_id is not None:
        headers[END_USER_BUDGET_HEADER] = end_user_budget_id
    return error_codes.RefusalException(status.HTTP_403_FORBIDDEN, detail, headers=headers, fields=fields)


def _normalize_strategy(strategy: str | None) -> str:
    normalized = (strategy or "for_update").strip().lower()
    if normalized not in {"for_update", "cas", "disabled"}:
        return "for_update"
    return normalized


@dataclass(frozen=True)
class MissingUsageSettlement:
    cost_override: Decimal | None
    error: str | None
    allow_free: bool
    # The tokens the token ceiling settles at: the request's own size, which a per-user hold may not have bound.
    settled_tokens: int = 0


@dataclass(frozen=True)
class RequestSize:
    prompt_chars: int
    max_output_tokens: int | None
    default_output_tokens: int
    model_output_limit: int | None = None
    choices: int = 1

    def estimated_output_tokens(self) -> int:
        output_tokens = self.max_output_tokens if self.max_output_tokens is not None else self.default_output_tokens
        return clamp_output_tokens(output_tokens, self.model_output_limit) * max(self.choices, 1)

    def estimated_tokens(self) -> int:
        return estimate_prompt_tokens(self.prompt_chars) + self.estimated_output_tokens()


def missing_usage_settlement(
    policy: str,
    *,
    pricing: ModelPricing | None,
    size: RequestSize | None,
    cache_write_ttl: Literal["5m", "1h"] | None = None,
    facts: PriceFacts = NO_FACTS,
) -> MissingUsageSettlement:
    """The amount comes from size and pricing, never from a hold, since a hold may not exist. Output
    is priced at the request's own limit or the configured default, not the model's whole limit,
    because this is a charge, not an upper bound.
    """
    if policy == "allow_free":
        return MissingUsageSettlement(cost_override=None, error=None, allow_free=True)
    estimated = (
        estimate_cost(
            pricing,
            prompt_chars=size.prompt_chars,
            max_output_tokens=size.estimated_output_tokens(),
            default_output_tokens=size.default_output_tokens,
            cache_write_ttl=cache_write_ttl,
            facts=facts,
        )
        if size is not None
        else None
    )
    return MissingUsageSettlement(
        cost_override=estimated,
        error="completed without usage data" if policy == "fail" else None,
        allow_free=False,
        # A user whose only ceiling is scoped holds nothing on its own row, so the hold is not what this used.
        settled_tokens=size.estimated_tokens() if size is not None else 0,
    )


@dataclass
class ReservationHandle:
    """``reserved`` records whether ``estimate`` was added to ``users.reserved``. The scoped fields
    are separate, because a user with no budget can still hold against a scoped ceiling.
    """

    user_id: str
    estimate: Decimal
    reserved: bool
    strategy: str
    # When false, reconciliation records the usage row's cost but does not write it to
    # ``users.spend`` and never gates enforcement. Set for requests on keys flagged
    # ``exclude_from_budget`` and for imported usage.
    counts_toward_budget: bool = True
    scoped_budgets: tuple[ApplicableBudget, ...] = ()
    scoped_estimate: Decimal = ZERO
    # Held amounts on the other two axes are split per leg like the money amount; a single figure
    # would release a top-up delta from one leg and strand it on the other, and no sweep revisits a
    # terminal row.
    token_estimate: int = 0
    scoped_token_estimate: int = 0
    request_estimate: int = 0
    scoped_request_estimate: int = 0
    reservation_id: str | None = None
    # The row's commit reported failure and the fence that would tell whether it landed failed too.
    row_unconfirmed: bool = False
    _claim_id: str | None = field(default=None, repr=False, compare=False)
    reservation_ttl_sec: int = DEFAULT_RESERVATION_TTL_SEC
    key_refusal_hint: KeyRefusalHint | None = None
    scope_ceilings: tuple[ApplicableCeiling, ...] = field(kw_only=True)

    @property
    def scoped_budget_ids(self) -> tuple[str, ...]:
        return tuple(applicable.budget_id for applicable in self.scoped_budgets)

    @property
    def holds_nothing(self) -> bool:
        return not self.reserved and not self.scoped_budgets

    def __post_init__(self) -> None:
        if self._claim_id is None:
            self._claim_id = str(uuid.uuid4())

    @property
    def claim_id(self) -> str:
        return self.reservation_id or cast("str", self._claim_id)


@dataclass(frozen=True)
class EstimateInputs:
    prompt_chars: int
    max_output_tokens: int | None
    default_output_tokens: int
    model_output_limit: int | None = None
    cache_write_ttl: Literal["5m", "1h"] | None = None
    facts: PriceFacts = NO_FACTS
    choices: int = 1
    model_context_limit: int | None = None
    stored_context_tokens: int | None = None

    def _output_per_choice(self, default: int) -> int:
        output_tokens = self.max_output_tokens if self.max_output_tokens is not None else default
        return clamp_output_tokens(output_tokens, self.model_output_limit)

    def estimated_output_tokens(self) -> int:
        unset = self.model_output_limit if self.model_output_limit is not None else self.default_output_tokens
        return self._output_per_choice(unset) * max(self.choices, 1)

    def held_prompt_chars(self) -> int:
        if self.stored_context_tokens is None:
            return self.prompt_chars
        stored = self.model_context_limit if self.model_context_limit is not None else self.stored_context_tokens
        return max(self.prompt_chars, max(stored, 0) * CHARS_PER_TOKEN)

    def estimate(self, pricing: ModelPricing | None) -> Decimal:
        return estimate_cost(
            pricing,
            prompt_chars=self.held_prompt_chars(),
            max_output_tokens=self.estimated_output_tokens(),
            default_output_tokens=self.default_output_tokens,
            cache_write_ttl=self.cache_write_ttl,
            facts=self.facts,
        )

    def estimated_tokens(self) -> int:
        return estimate_prompt_tokens(self.held_prompt_chars()) + self.estimated_output_tokens()

    def quota_tokens(self) -> int:
        return estimate_prompt_tokens(self.prompt_chars) + self._output_per_choice(self.default_output_tokens) * max(
            self.choices, 1
        )

    def bounded_output(self, written: int | None) -> int:
        if written is None:
            return self.estimated_output_tokens()
        return clamp_output_tokens(written, self.model_output_limit)

    def get_reserved_output_tokens(self, pricing: ModelPricing | None) -> int | None:
        if pricing is None or not has_completion_meter(pricing) or priced_per_request(pricing):
            return None
        if pricing.output_price_per_million <= 0:
            return None
        return self.estimated_output_tokens()


CHARS_PER_TOKEN = 4


def clamp_output_tokens(output_tokens: int, model_output_limit: int | None) -> int:
    if model_output_limit is not None:
        output_tokens = min(output_tokens, model_output_limit)
    return max(output_tokens, 0)


def estimate_tokens(
    *,
    prompt_chars: int,
    max_output_tokens: int | None,
    default_output_tokens: int,
) -> int:
    """The same two figures :func:`estimate_cost` prices, summed instead of priced, so a token hold
    and a dollar hold describe one request. Reconciled to the measured total at settlement.
    """
    prompt_tokens = (max(prompt_chars, 0) + 3) // 4
    output_tokens = max_output_tokens if max_output_tokens is not None else default_output_tokens
    return prompt_tokens + max(output_tokens, 0)


def estimate_output_tokens(streamed_chars: int) -> int:
    return (max(streamed_chars, 0) + 3) // 4


def estimate_prompt_tokens(prompt_chars: int) -> int:
    return estimate_tokens(prompt_chars=prompt_chars, max_output_tokens=0, default_output_tokens=0)


def estimate_abandoned_stream_usage(
    *, policy: str, prompt_chars: int | None, streamed_chars: int
) -> CompletionUsage | None:
    if policy != "estimate" or prompt_chars is None:
        return None
    prompt_tokens = estimate_prompt_tokens(prompt_chars)
    output_tokens = estimate_output_tokens(streamed_chars)
    return CompletionUsage(
        prompt_tokens=prompt_tokens, completion_tokens=output_tokens, total_tokens=prompt_tokens + output_tokens
    )


def _reports_prompt(usage: CompletionUsage) -> bool:
    return bool(usage.prompt_tokens or cache_read_tokens_of(usage) or cache_write_tokens_of(usage))


def topped_up_partial_usage(
    *,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage,
    usage_is_final: bool,
) -> CompletionUsage | None:
    if usage_is_final:
        return None
    reported_output = reported_usage.completion_tokens or 0
    completion_tokens = max(reported_output, estimate_output_tokens(streamed_chars))
    prompt_tokens = reported_usage.prompt_tokens or 0
    if not _reports_prompt(reported_usage) and prompt_chars is not None:
        prompt_tokens = estimate_prompt_tokens(prompt_chars)
    if completion_tokens == reported_output and prompt_tokens == (reported_usage.prompt_tokens or 0):
        return None
    return reported_usage.model_copy(
        update={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    )


@dataclass(frozen=True)
class AbandonedStreamRow:
    usage: CompletionUsage | None
    incomplete: bool
    error: str | None
    at_hold: bool = False


def settle_abandoned_stream(
    *,
    policy: str,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage | None,
    usage_is_final: bool,
    has_tool_work: bool,
    per_request: bool = False,
    may_owe_unstreamed: bool = False,
) -> AbandonedStreamRow | None:
    if may_owe_unstreamed and not (reported_usage is not None and usage_is_final) and policy != "allow_free":
        return AbandonedStreamRow(usage=reported_usage, incomplete=True, error=None, at_hold=True)
    estimated = (
        None
        if reported_usage is not None
        else estimate_abandoned_stream_usage(policy=policy, prompt_chars=prompt_chars, streamed_chars=streamed_chars)
    )
    if not (has_tool_work or per_request or reported_usage is not None or estimated is not None):
        return None
    if reported_usage is not None and policy == "estimate":
        reported_usage = (
            topped_up_partial_usage(
                prompt_chars=prompt_chars,
                streamed_chars=streamed_chars,
                reported_usage=reported_usage,
                usage_is_final=usage_is_final,
            )
            or reported_usage
        )
    return AbandonedStreamRow(
        usage=reported_usage or estimated,
        incomplete=estimated is not None,
        error=None if estimated is not None else "client disconnected before the stream completed",
    )


def settle_cut_stream(
    *,
    policy: str,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage | None,
    usage_is_final: bool,
) -> CompletionUsage | None:
    if policy != "estimate":
        return None
    if reported_usage is not None:
        return topped_up_partial_usage(
            prompt_chars=prompt_chars,
            streamed_chars=streamed_chars,
            reported_usage=reported_usage,
            usage_is_final=usage_is_final,
        )
    prompt_tokens = estimate_prompt_tokens(prompt_chars) if prompt_chars is not None else 0
    output_tokens = estimate_output_tokens(streamed_chars)
    if not (prompt_tokens or output_tokens):
        return None
    return CompletionUsage(
        prompt_tokens=prompt_tokens, completion_tokens=output_tokens, total_tokens=prompt_tokens + output_tokens
    )


def estimate_cost(
    pricing: ModelPricing | None,
    *,
    prompt_chars: int,
    max_output_tokens: int | None,
    default_output_tokens: int,
    cache_write_ttl: Literal["5m", "1h"] | None = None,
    facts: PriceFacts = NO_FACTS,
    output_token_limit: int | None = None,
) -> Decimal:
    """Prompt tokens are approximated as chars / 4 rounded up; with Anthropic cache creation the
    input is reserved at the write rate for the requested TTL (1h also covers 5m writes).
    """
    if pricing is None or not has_completion_meter(pricing):
        return ZERO
    # Whole tokens, rounded up: the estimate is an upper bound, so the fraction rounds towards the
    # gateway.
    prompt_tokens = (max(prompt_chars, 0) + 3) // 4
    pricing = apply_rules(pricing, replace(facts, context=prompt_tokens)).rate
    output_tokens = max_output_tokens if max_output_tokens is not None else default_output_tokens
    output_tokens = clamp_output_tokens(output_tokens, output_token_limit)
    # Stays ``Decimal``: on an answer the provider returned without usage the estimate is what the
    # row settles at (:func:`missing_usage_settlement`), so it is accounting, and keeping it exact
    # means the amount released is the amount held.
    return estimate_metered_cost(
        pricing,
        estimated_input_tokens=prompt_tokens,
        estimated_output_tokens=output_tokens,
        cache_write_ttl=cache_write_ttl,
    )


# A search unit is one query over up to this many documents, and a document
# longer than ``_SEARCH_CHUNK_TOKENS`` with the query is split into chunks that
# each count as a document (Cohere's rule, the provider that bills per unit).
_DOCUMENTS_PER_SEARCH_UNIT = 100
_SEARCH_CHUNK_TOKENS = 500


def rerank_estimate(
    pricing: ModelPricing | None,
    *,
    query_chars: int,
    document_chars: Sequence[int],
    facts: PriceFacts = NO_FACTS,
) -> Decimal:
    if pricing is not None and priced_per_request(pricing):
        chunks = sum(max(1, ceil((query_chars + chars) / 4 / _SEARCH_CHUNK_TOKENS)) for chars in document_chars)
        units = max(1, ceil(chunks / _DOCUMENTS_PER_SEARCH_UNIT))
        return search_unit_cost(units, apply_rules(pricing, facts).rate)
    prompt_chars = query_chars + sum(document_chars)
    return estimate_cost(
        pricing, prompt_chars=prompt_chars, max_output_tokens=None, default_output_tokens=0, facts=facts
    )


def count_estimate(pricing: ModelPricing | None, *, meter: str, count: int, facts: PriceFacts = NO_FACTS) -> Decimal:
    clamped = min(max(count, 0), MAX_REPORTED_UNITS)
    charge = price_usage(pricing, tokens=None, units={meter: clamped}, facts=facts)
    return charge.cost if charge is not None else ZERO


def report_estimate(
    pricing: ModelPricing | None,
    *,
    slot: Slot | None,
    quantities: Quantities,
    units: Mapping[str, int],
    facts: PriceFacts = NO_FACTS,
) -> Decimal:
    clamped = {meter: min(max(count, 0), MAX_REPORTED_UNITS) for meter, count in units.items()}
    measured = {unit: max(Decimal(quantity), ZERO) for unit, quantity in quantities.items()}
    charge = price_usage(pricing, tokens=None, units=clamped, quantities=measured, slot=slot, facts=facts)
    return charge.cost if charge is not None else ZERO


def _ceiling_held(scoped: tuple[ApplicableBudget, ...], usd: Decimal | None, tokens: int, requests: int) -> HeldAmounts:
    if not scoped:
        return HeldAmounts(amount=ZERO, tokens=0, requests=0)
    return HeldAmounts(amount=usd or ZERO, tokens=tokens, requests=requests)


async def _held_handle(
    db: AsyncSession,
    *,
    user_id: str,
    user_reserved: bool,
    user_held: HeldAmounts,
    strategy: str,
    counts_toward_budget: bool,
    scoped: tuple[ApplicableBudget, ...],
    ceiling_held: HeldAmounts,
    scope_ceilings: tuple[ApplicableCeiling, ...],
    ttl_seconds: int,
    record_reservation: bool,
    user_hold_uncommitted: bool = False,
) -> ReservationHandle:
    """The row is written after every conditional UPDATE lands, so the ledger never claims an unheld
    amount. A ledger write failure degrades to an unledgered hold rather than failing the
    request; with user_hold_uncommitted the hold commits with its row and ceilings are given back
    on failure.
    """
    reservation_id: str | None = None
    row_unconfirmed = False
    if user_hold_uncommitted:
        try:
            if record_reservation:
                reservation_id = await ledger.record(
                    db,
                    user_id=user_id,
                    user_reserved=user_reserved,
                    user_held=user_held,
                    scoped_budgets=scoped,
                    ceiling_held=ceiling_held,
                    ttl_seconds=ttl_seconds,
                    commit=False,
                )
            await db.flush()
        except DATABASE_ERRORS:
            # Before the commit, so nothing of this transaction landed.
            with contextlib.suppress(*DATABASE_ERRORS):
                await db.rollback()
            if scoped:
                await release_scoped(
                    db,
                    [item.budget_id for item in scoped],
                    ceiling_held.amount,
                    tokens=ceiling_held.tokens,
                    requests=ceiling_held.requests,
                )
            raise
        try:
            await db.commit()
        except DATABASE_ERRORS:
            # A commit can land and still report failure, a lost connection say,
            # and the sweep then returns the ceilings through the ledger row, so
            # they are given back here only once the row is known not to exist.
            with contextlib.suppress(*DATABASE_ERRORS):
                await db.rollback()
            if scoped and reservation_id is not None:
                try:
                    await ledger.release_unrecorded(
                        db,
                        reservation_id,
                        user_id=user_id,
                        scoped_budget_ids=[item.budget_id for item in scoped],
                        held=ceiling_held,
                    )
                except DATABASE_ERRORS:
                    with contextlib.suppress(*DATABASE_ERRORS):
                        await db.rollback()
                    logger.error(
                        "Could not tell whether reservation %s committed; its scoped budget holds are left in place.",
                        reservation_id,
                        exc_info=True,
                    )
            raise
    elif record_reservation:
        try:
            reservation_id = await ledger.record(
                db,
                user_id=user_id,
                user_reserved=user_reserved,
                user_held=user_held,
                scoped_budgets=scoped,
                ceiling_held=ceiling_held,
                ttl_seconds=ttl_seconds,
                commit=False,
            )
            if reservation_id is not None:
                await db.commit()
        except SQLAlchemyError:
            # Leave the session usable for the caller's own settlement writes; a
            # failed commit otherwise poisons it for the rest of the request.
            with contextlib.suppress(SQLAlchemyError):
                await db.rollback()
            # A commit can land and still report failure; the handle then settles through that row,
            # or the sweep would release its holds a second time.
            if reservation_id is not None:
                try:
                    if not await ledger.recorded(db, reservation_id, user_id=user_id):
                        reservation_id = None
                except SQLAlchemyError:
                    with contextlib.suppress(SQLAlchemyError):
                        await db.rollback()
                    # Dropping the id would let the request release a row the sweep may also release.
                    row_unconfirmed = True
            if reservation_id is None:
                logger.warning(
                    "Could not write the reservation ledger row for user %s; the hold is live but "
                    "unledgered, so it settles through the handle and is not reclaimable by the sweep.",
                    user_id,
                    exc_info=True,
                )
    return ReservationHandle(
        user_id=user_id,
        estimate=user_held.amount,
        reserved=user_reserved,
        strategy=strategy,
        counts_toward_budget=counts_toward_budget,
        scoped_budgets=scoped,
        scoped_estimate=ceiling_held.amount,
        token_estimate=user_held.tokens,
        scoped_token_estimate=ceiling_held.tokens,
        request_estimate=user_held.requests,
        scoped_request_estimate=ceiling_held.requests,
        reservation_id=reservation_id,
        row_unconfirmed=row_unconfirmed,
        reservation_ttl_sec=ttl_seconds,
        scope_ceilings=scope_ceilings,
    )


async def _confirm_row(db: AsyncSession, handle: ReservationHandle) -> None:
    """Never commits, so the fence lands with whatever the caller writes next: a row that never
    landed is fenced and the handle settles unledgered; one that did is claimed like any other.
    """
    if not handle.row_unconfirmed or handle.reservation_id is None:
        return
    if not await ledger.landed(db, handle.reservation_id, user_id=handle.user_id):
        handle.reservation_id = None
    handle.row_unconfirmed = False


async def reserve_budget(
    db: AsyncSession,
    user_id: str,
    estimate: Decimal | float,
    *,
    model: str | None = None,
    pricing_provider: str | None = None,
    estimated_tokens: int = 0,
    requests: int = 1,
    new_request: bool = True,
    strategy: str = "for_update",
    counts_toward_budget: bool = True,
    scope: BudgetScopeRequest | None = None,
    organization_id: uuid.UUID | None = None,
    model_is_free: bool | None = None,
    reservation_ttl_sec: int = DEFAULT_RESERVATION_TTL_SEC,
    record_reservation: bool = True,
    reserved_output_tokens: int | None = None,
    key_refusal_hint: KeyRefusalHint | None = None,
) -> ReservationHandle:
    # Widen to Decimal once: a float added to a NUMERIC column makes PostgreSQL resolve the
    # expression as double precision. A negative client-derived estimate would reduce
    # users.reserved, so it is floored.
    held = max(to_usd(estimate), ZERO)
    # Clamped at both ends: a negative reduces a hold, and an enormous one overflows the BIGINT
    # counter sum, giving a 500 instead of the 403.
    held_tokens = min(max(estimated_tokens, 0), MAX_COUNT_LIMIT)
    held_requests = max(requests, 0)
    normalized = _normalize_strategy(strategy)
    loaded = await _active_user_with_budget(db, user_id)
    user, attached_budget = loaded if loaded is not None else (None, None)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' not found",
            headers=error_codes.error_headers(error_codes.USER_NOT_FOUND),
        )
    if user.blocked:
        raise error_codes.RefusalException(
            status.HTTP_403_FORBIDDEN,
            f"{user_subject(user_id, external_id=user.external_id)} is blocked",
            headers=error_codes.error_headers(error_codes.USER_BLOCKED),
            fields=end_user_fields(user.external_id),
        )

    if not counts_toward_budget:
        return ReservationHandle(
            user_id=user_id,
            estimate=ZERO,
            reserved=False,
            strategy=normalized,
            counts_toward_budget=False,
            scope_ceilings=(),
        )

    if normalized == "disabled":
        return ReservationHandle(user_id=user_id, estimate=ZERO, reserved=False, strategy=normalized, scope_ceilings=())

    budget = attached_budget

    if budget is not None:
        now = datetime.now(UTC)
        if user.next_budget_reset_at and now >= user.next_budget_reset_at:
            # Always reset through the atomic CAS: no row lock is held here, so a read-modify-write
            # reset would let concurrent requests at the boundary double-reset.
            user = await _cas_reset_user_budget(db, user, budget, now)

    ceilings: tuple[ApplicableCeiling, ...] = ()
    scoped: tuple[ApplicableBudget, ...] = ()
    if scope is not None:
        ceilings = await get_scope_ceilings(db, user_id=user_id, scope=scope)
        scoped = await roll_and_list_applicable(db, get_provider_ceilings(ceilings, scope.provider_instance))
    no_reservation = ReservationHandle(
        user_id=user_id,
        estimate=ZERO,
        reserved=False,
        strategy=normalized,
        reservation_ttl_sec=reservation_ttl_sec,
        scope_ceilings=ceilings,
    )
    if budget is None and not scoped:
        return no_reservation

    # A free model's dollar axis is neither held nor gated (usd is None), priced at the caller's
    # organization's rate. It still holds on token and request caps, and for dollar caps so gateway-
    # run tool calls can grow it.
    usd: Decimal | None = held
    if model_is_free is None and model:
        model_is_free = await _is_model_free(
            db, model, pricing_provider=pricing_provider, organization_id=organization_id
        )
    if model_is_free:
        budget_caps_anything = budget is not None and (
            budget.max_budget is not None or budget.token_limit is not None or budget.request_limit is not None
        )
        if not budget_caps_anything and not scoped:
            return no_reservation
        usd = None

    # Reclaim leaked holds only when about to take a hold, and skip on a top-up or when a per-user
    # budget row holds nothing. A user with no budget holds on ceilings alone, which the row does
    # not show.
    holds_nothing = budget is not None and not (user.reserved or user.reserved_tokens or user.reserved_requests)
    if record_reservation and not holds_nothing:
        await ledger.reclaim_expired_for_user(db, user_id)

    if scoped:
        refused = await reserve_scoped(
            db, scoped, usd, tokens=held_tokens, requests=held_requests, new_request=new_request
        )
        if refused is not None:
            BUDGET_EXCEEDED.inc()
            blocked = await blocked_axis(
                db,
                refused,
                amount=usd,
                tokens=held_tokens,
                requests=held_requests,
                new_request=new_request,
            )
            raise _budget_exceeded(
                await _scoped_refusal_detail(
                    db,
                    refused,
                    blocked,
                    new_request=new_request,
                    reserved_output_tokens=reserved_output_tokens,
                    hint=key_refusal_hint,
                ),
                blocked,
                budget_scope=refused.scope_type,
            )

    if budget is None:
        return await _held_handle(
            db,
            user_id=user_id,
            user_reserved=False,
            user_held=HeldAmounts(amount=ZERO, tokens=0, requests=0),
            strategy=normalized,
            counts_toward_budget=counts_toward_budget,
            scoped=scoped,
            ceiling_held=HeldAmounts(amount=usd or ZERO, tokens=held_tokens, requests=held_requests),
            scope_ceilings=ceilings,
            ttl_seconds=reservation_ttl_sec,
            record_reservation=record_reservation,
        )

    if budget.max_budget is None and budget.token_limit is None and budget.request_limit is None:
        await db.execute(
            update(User)
            .where(User.user_id == user_id, User.deleted_at.is_(None))
            .values(
                reserved=User.reserved + (usd or ZERO),
                reserved_tokens=User.reserved_tokens + held_tokens,
                reserved_requests=User.reserved_requests + held_requests,
            )
            .execution_options(synchronize_session=False)
        )
        return await _held_handle(
            db,
            user_id=user_id,
            user_reserved=True,
            user_hold_uncommitted=True,
            user_held=HeldAmounts(amount=usd or ZERO, tokens=held_tokens, requests=held_requests),
            strategy=normalized,
            counts_toward_budget=counts_toward_budget,
            scoped=scoped,
            ceiling_held=_ceiling_held(scoped, usd, held_tokens, held_requests),
            scope_ceilings=ceilings,
            ttl_seconds=reservation_ttl_sec,
            record_reservation=record_reservation,
        )

    # An arrival is also rejected when an axis is already at or over its cap (catching zero-estimate
    # requests); a top-up asks only whether the delta fits (new_request). All axes are ANDed and a
    # refusal takes no hold.
    def guards_for(committed: Any, held_amount: Any, cap: Any) -> list[Any]:
        clauses: list[Any] = [committed + held_amount <= cap]
        if new_request:
            clauses.append(committed < cap)
        return clauses

    guards: list[Any] = []
    if budget.max_budget is not None and usd is not None:
        guards += guards_for(User.spend + User.reserved, usd, budget.max_budget)
    if budget.token_limit is not None:
        guards += guards_for(User.current_tokens + User.reserved_tokens, held_tokens, budget.token_limit)
    if budget.request_limit is not None:
        guards += guards_for(User.current_requests + User.reserved_requests, held_requests, budget.request_limit)
    result = await db.execute(
        update(User)
        .where(
            User.user_id == user_id,
            User.deleted_at.is_(None),
            *guards,
        )
        .values(
            reserved=User.reserved + (usd or ZERO),
            reserved_tokens=User.reserved_tokens + held_tokens,
            reserved_requests=User.reserved_requests + held_requests,
        )
        .execution_options(synchronize_session=False)
    )

    if not getattr(result, "rowcount", 0):
        await db.commit()
        BUDGET_EXCEEDED.inc()
        await release_scoped(
            db,
            [item.budget_id for item in scoped],
            usd or ZERO,
            tokens=held_tokens,
            requests=held_requests,
        )
        # Re-read for the message alone: the counters this request was gated on
        # are the ones on the row now, and the refusal path can afford a query
        # where the admission path cannot.
        refused_on = await get_active_user(db, user_id)
        blocked = (
            _blocked_axis(
                budget,
                spend=refused_on.spend,
                reserved=refused_on.reserved,
                tokens=refused_on.current_tokens,
                reserved_tokens=refused_on.reserved_tokens,
                requests=refused_on.current_requests,
                reserved_requests=refused_on.reserved_requests,
                amount=usd,
                held_tokens=held_tokens,
                held_requests=held_requests,
                new_request=new_request,
                resets_at=refused_on.next_budget_reset_at,
            )
            if refused_on is not None
            else BlockedAxis("budget")
        )
        raise _budget_exceeded(
            refusal_detail(
                user_subject(user_id, external_id=user.external_id),
                blocked,
                new_request=new_request,
                reserved_output_tokens=reserved_output_tokens,
            ),
            blocked,
            budget_scope="user",
            fields=end_user_fields(user.external_id),
            end_user_budget_id=budget.budget_id if user.external_id is not None else None,
        )

    return await _held_handle(
        db,
        user_id=user_id,
        user_reserved=True,
        user_hold_uncommitted=True,
        user_held=HeldAmounts(amount=usd or ZERO, tokens=held_tokens, requests=held_requests),
        strategy=normalized,
        counts_toward_budget=counts_toward_budget,
        scoped=scoped,
        ceiling_held=_ceiling_held(scoped, usd, held_tokens, held_requests),
        scope_ceilings=ceilings,
        ttl_seconds=reservation_ttl_sec,
        record_reservation=record_reservation,
    )


async def reconcile_reservation(
    db: AsyncSession,
    handle: ReservationHandle,
    actual_cost: Decimal | float,
    *,
    actual_tokens: int = 0,
) -> None:
    """Idempotent by reservation identity: only the first claimant releases, and a request outliving
    its TTL records spend but releases nothing. If the commit fails the claim and writes roll
    back together so the TTL sweep reclaims the hold, since reset leaves reserved untouched.
    """
    await _stage_settlement(db, handle, actual_cost, actual_tokens=actual_tokens)
    # One commit for claim, ceilings and user row, or a terminal row could keep its hold with no
    # sweep to revisit it. A lost claim commits its empty transaction too, since rollback() expires
    # every ORM instance.
    await db.commit()


async def _stage_settlement(
    db: AsyncSession, handle: ReservationHandle, actual_cost: Decimal | float, *, actual_tokens: int
) -> None:
    # Claim the terminal transition first: only the winner releases the hold and records spend. A
    # request holding nothing writes the claim itself, and an already-terminated claim makes this a
    # retry.
    await _confirm_row(db, handle)
    row = handle.reservation_id
    if row is None and handle.holds_nothing:
        row = handle.claim_id
        if not await ledger.claim_request(
            db,
            row,
            user_id=handle.user_id,
            ttl_seconds=handle.reservation_ttl_sec,
            counts_toward_budget=handle.counts_toward_budget,
        ):
            return
    reclaimed_early = False
    if not await ledger.try_terminate(db, row, RESERVATION_SETTLED):
        # A lost claim is either another settlement site (nothing to do) or the TTL sweep having
        # reclaimed the hold, in which case the spend is still owed; dropping it leaves users.spend
        # short of the sum of its rows.
        if not await ledger.try_settle_reclaimed(db, row):
            return
        reclaimed_early = True
        logger.warning(
            "Reservation %s was reclaimed as leaked before its request settled; recording the spend "
            "without releasing a hold. Raise budget_reservation_ttl_sec above the slowest request served.",
            row,
        )
    # Settled cost reaches users.spend exactly (micro-dollar Decimal); a float caller is widened,
    # not the counter narrowed. A negative cost never reduces spend.
    spent = max(to_usd(actual_cost), ZERO)
    settled_tokens = max(actual_tokens, 0)
    values: dict[str, object] = {}
    # Budget-exempt rows never fold into users.spend; gating the write here, not just the reserve,
    # makes an empty handle safe at every reconcile site.
    if spent and handle.counts_toward_budget:
        values["spend"] = User.spend + spent
    # Window counters are recorded only on a leg that held: a user with no budget has no window, and
    # counting would accumulate against whatever budget is attached next.
    if handle.reserved and handle.counts_toward_budget:
        if settled_tokens:
            values["current_tokens"] = User.current_tokens + settled_tokens
        if handle.request_estimate:
            values["current_requests"] = User.current_requests + handle.request_estimate
    # Nothing to give back when the reclaim already did it: subtracting a second
    # time is the double release the ledger exists to prevent.
    if handle.reserved and not reclaimed_early:
        values["reserved"] = ledger.release_reserved_expression(handle.estimate)
        if handle.token_estimate:
            values["reserved_tokens"] = ledger.release_reserved_count_expression(
                User.reserved_tokens, handle.token_estimate
            )
        if handle.request_estimate:
            values["reserved_requests"] = ledger.release_reserved_count_expression(
                User.reserved_requests, handle.request_estimate
            )
    # Lock the user row before the ceilings in every transaction writing both, so lock order is
    # fixed. A soft-deleted user is written too, or its spend would be lost and its hold left
    # outstanding.
    if values:
        await db.execute(
            update(User)
            .where(User.user_id == handle.user_id)
            .values(**values)
            .execution_options(synchronize_session=False)
        )
    # Every scoped ceiling the reservation held against has to be unwound too, or
    # the hold outlives the request and permanently shrinks that ceiling.
    await settle_scoped(
        db,
        handle.scoped_budget_ids,
        actual_cost=spent,
        held=ZERO if reclaimed_early else handle.scoped_estimate,
        actual_tokens=settled_tokens,
        held_tokens=0 if reclaimed_early else handle.scoped_token_estimate,
        requests=handle.scoped_request_estimate,
        held_requests=0 if reclaimed_early else handle.scoped_request_estimate,
        counts_toward_budget=handle.counts_toward_budget,
        commit=False,
    )


async def record_external_spend(db: AsyncSession, user_id: str, cost: Decimal | float) -> None:
    """Never commits: callers fold this inside a Unit of Work beside the charge and usage rows.
    Dollars only and no scoped ceilings are touched, since the handle is unreserved.
    """
    handle = ReservationHandle(user_id=user_id, estimate=ZERO, reserved=False, strategy="disabled", scope_ceilings=())
    await _stage_settlement(db, handle, cost, actual_tokens=0)


@dataclass(frozen=True)
class SpentLeg:
    """What an unreserved charge left one budget at: whether it is used up now, and until when it stays so.

    ``until`` is when its window starts again, None for a budget with no period.
    """

    exhausted: bool
    until: datetime | None = None


async def record_unreserved_user_spend(db: AsyncSession, user_id: str, cost: Decimal, *, now: datetime) -> SpentLeg:
    """Add an already-incurred ``cost`` to the user's spend, in the window it was spent in, without a hold.

    The cost of a call made outside the reservation flow, such as a priced call to a memory provider, charged after
    the fact as :func:`record_external_spend` charges a batch's: recorded, not gated, since the call already
    happened. Unlike that one it rolls an ended window first, so a cost incurred after a reset lands in the new
    window rather than being zeroed by the next request's reset, and it never commits, so the caller writes the
    record of the cost in the same transaction.

    Dollars only: there is no request or token to count, and nothing was held to release. A user with no row is
    charged nothing.
    """
    found = await _active_user_with_budget(db, user_id)
    if found is None:
        return SpentLeg(exhausted=False)
    user, budget = found
    if budget is not None and user.next_budget_reset_at is not None and user.next_budget_reset_at <= now:
        await _roll_user_window(db, user, budget, now)
    spent = max(to_usd(cost), ZERO)
    if spent:
        await db.execute(
            update(User)
            .where(User.user_id == user_id, User.deleted_at.is_(None))
            .values(spend=User.spend + spent)
            .execution_options(synchronize_session=False)
        )
    if budget is None or budget.max_budget is None:
        return SpentLeg(exhausted=False)
    row = (
        await db.execute(
            select(User.spend, User.reserved, User.next_budget_reset_at).where(
                User.user_id == user_id, User.deleted_at.is_(None)
            )
        )
    ).one_or_none()
    if row is None:
        return SpentLeg(exhausted=False)
    spend, reserved, next_reset_at = row
    return SpentLeg(exhausted=(spend or ZERO) + (reserved or ZERO) >= budget.max_budget, until=next_reset_at)


@dataclass(frozen=True)
class UnreservedCharge:
    """A cost to charge, and who caused it.

    ``user_id`` is the billed user, None for a cost no member caused (one about a whole workspace), which then
    falls on the workspace's and its organization's ceilings alone. ``api_key_id`` is the key that made the call.
    """

    workspace_id: uuid.UUID
    user_id: str | None
    api_key_id: str | None
    cost: Decimal


@dataclass(frozen=True)
class ChargedSubject:
    """Whether a budget one caller's charges went to is used up now, and until when it stays so at the latest.

    ``until`` is the soonest window end among the used-up budgets, None where one of them has no period.
    """

    exhausted: bool
    until: datetime | None = None


_Subject = tuple[uuid.UUID, str | None, str | None]


class UnreservedSpend:
    """Charges costs already incurred outside the reservation flow to the budgets of whoever caused them.

    A priced call to a memory provider Otari does not run is made before any budget knows its cost and holds
    nothing, so it is charged after the fact, as a batch's results are (:func:`record_external_spend`). Unlike a
    batch it knows who caused it, so it is charged to every budget a model request of that caller settles against:
    the user's own, and the ceilings on the key, the member's memberships, the workspace and the organization. A
    ceiling narrowed to one model provider is left out, since no model provider served it.

    Dollars only, with no hold taken or released. Nothing here commits: the caller runs it in the transaction that
    records the cost, so the record and the charge land together or not at all. Users are locked first and ceilings
    last, each set in a fixed order, as every transaction that writes both does.
    """

    def __init__(self, db: AsyncSession) -> None:
        self._db = db
        self._ceilings = ScopedBudgetRepository(db)

    async def charge(self, charges: Sequence[UnreservedCharge], *, now: datetime) -> dict[_Subject, ChargedSubject]:
        """Charge every positive cost, and say for each caller ``(workspace, user, key)`` whether a budget is spent.

        Never commits.
        """
        by_subject: dict[_Subject, Decimal] = defaultdict(lambda: ZERO)
        for charge in charges:
            if charge.cost > ZERO:
                by_subject[(charge.workspace_id, charge.user_id, charge.api_key_id)] += charge.cost
        if not by_subject:
            return {}

        # Every read first, so the writes below take their locks in one order.
        applicable = {
            subject: get_provider_ceilings(
                await self._ceilings.list_applicable(
                    await scope_ids_for(self._db, workspace_id=subject[0], owner=subject[1], api_key_id=subject[2])
                ),
                None,
            )
            for subject in by_subject
        }

        per_user: dict[str, Decimal] = defaultdict(lambda: ZERO)
        for (_, user_id, _), cost in by_subject.items():
            if user_id is not None:
                per_user[user_id] += cost
        users: dict[str, SpentLeg] = {}
        for user_id in sorted(per_user):
            users[user_id] = await record_unreserved_user_spend(self._db, user_id, per_user[user_id], now=now)

        per_ceiling: dict[str, Decimal] = defaultdict(lambda: ZERO)
        ceilings = {ceiling.scoped_budget_id: ceiling for found in applicable.values() for ceiling in found}
        for subject, found in applicable.items():
            for ceiling in found:
                per_ceiling[ceiling.scoped_budget_id] += by_subject[subject]
        ordered = sorted(per_ceiling)
        # A window that ended is started again before the cost lands, so the cost counts in the window it was
        # incurred in rather than in the one a request would zero next.
        await roll_ended_windows(self._ceilings, [ceilings[budget_id] for budget_id in ordered], now)
        for budget_id in ordered:
            await self._ceilings.settle(
                [budget_id],
                spend=per_ceiling[budget_id],
                held=ZERO,
                tokens=0,
                held_tokens=0,
                requests=0,
                held_requests=0,
            )

        spent_ceilings: dict[str, SpentLeg] = {}
        for budget_id in ordered:
            usage = await self._ceilings.get_usage(budget_id)
            if usage is not None and usage.max_budget is not None:
                spent_ceilings[budget_id] = SpentLeg(
                    exhausted=usage.current_spend + usage.reserved_spend >= usage.max_budget, until=usage.period_end
                )

        outcome: dict[_Subject, ChargedSubject] = {}
        for subject, found in applicable.items():
            legs = [spent_ceilings[c.scoped_budget_id] for c in found if c.scoped_budget_id in spent_ceilings]
            if subject[1] is not None and subject[1] in users:
                legs.append(users[subject[1]])
            outcome[subject] = _subject_outcome(legs)
        return outcome


def _subject_outcome(legs: Sequence[SpentLeg]) -> ChargedSubject:
    spent = [leg for leg in legs if leg.exhausted]
    if not spent:
        return ChargedSubject(exhausted=False)
    ends = [leg.until for leg in spent]
    return ChargedSubject(exhausted=True, until=None if None in ends else min(end for end in ends if end is not None))


async def refund_reservation(db: AsyncSession, handle: ReservationHandle) -> None:
    """Idempotent by reservation identity, as reconcile_reservation is: release_reservation is
    reachable from many sites and only control flow keeps two from firing for one request.
    """
    await _confirm_row(db, handle)
    if not await ledger.try_terminate(db, handle.reservation_id, RESERVATION_RELEASED):
        # Commit the empty transaction: nothing matched, and rollback() expires every ORM instance,
        # making the caller's next attribute read sync IO on an async session.
        await db.commit()
        return
    if handle.reserved:
        values: dict[str, object] = {"reserved": ledger.release_reserved_expression(handle.estimate)}
        if handle.token_estimate:
            values["reserved_tokens"] = ledger.release_reserved_count_expression(
                User.reserved_tokens, handle.token_estimate
            )
        if handle.request_estimate:
            values["reserved_requests"] = ledger.release_reserved_count_expression(
                User.reserved_requests, handle.request_estimate
            )
        await db.execute(
            update(User)
            .where(User.user_id == handle.user_id)
            .values(**values)
            .execution_options(synchronize_session=False)
        )
    await release_scoped(
        db,
        handle.scoped_budget_ids,
        handle.scoped_estimate,
        tokens=handle.scoped_token_estimate,
        requests=handle.scoped_request_estimate,
        commit=False,
    )
    await db.commit()


async def increase_reservation(
    db: AsyncSession,
    handle: ReservationHandle,
    *,
    estimate: Decimal | float,
    tokens: int = 0,
    model: str | None = None,
    model_is_free: bool | None = None,
    strategy: str = "for_update",
) -> None:
    """Each leg grows by what it lacks, on exactly the scoped rows the original reservation took,
    and the request axis is not grown. Raises on rejection without cleaning up; the caller
    refunds the handle.
    """
    # Clamp before the scoped hold is taken, or the ceilings add an unbounded size to a BIGINT and a
    # 403 becomes a 500.
    size = max(to_usd(estimate), ZERO)
    size_tokens = min(max(tokens, 0), MAX_COUNT_LIMIT)
    # Both axes are measured before either is tested, because they grow
    # independently: attachments that expand the prompt raise the token estimate
    # while a model priced at zero leaves the dollar one untouched.
    additional = max(size - handle.scoped_estimate, ZERO) if handle.scoped_budgets else ZERO
    grown_tokens = max(size_tokens - handle.scoped_token_estimate, 0) if handle.scoped_budgets else 0
    user_additional = max(size - handle.estimate, ZERO)
    user_grown_tokens = max(size_tokens - handle.token_estimate, 0)
    if additional <= ZERO and grown_tokens == 0 and user_additional <= ZERO and user_grown_tokens == 0:
        return
    # A budget-exempt request never grows a reservation: there is nothing to hold or gate, and the
    # top-up path would otherwise re-enter the enforced flow and reserve against the user's budget.
    if not handle.counts_toward_budget:
        return
    await _confirm_row(db, handle)
    if additional > ZERO or grown_tokens > 0:
        scoped_usd = None if model_is_free and additional <= ZERO else additional
        refused = await reserve_scoped(
            db, handle.scoped_budgets, scoped_usd, tokens=grown_tokens, requests=0, new_request=False
        )
        if refused is not None:
            BUDGET_EXCEEDED.inc()
            blocked = await blocked_axis(
                db,
                refused,
                amount=scoped_usd,
                tokens=grown_tokens,
                requests=0,
                new_request=False,
            )
            raise _budget_exceeded(
                await _scoped_refusal_detail(
                    db, refused, blocked, new_request=False, reserved_output_tokens=None, hint=handle.key_refusal_hint
                ),
                blocked,
                budget_scope=refused.scope_type,
            )
        # Recorded here, next to the hold it describes, and before the per-user
        # call below can refuse: what the caller's refund releases is what the
        # handle says, so a growth recorded any later is a growth nothing gives
        # back.
        handle.scoped_estimate += additional
        handle.scoped_token_estimate += grown_tokens
    # No scope is passed and record_reservation=False, or the delta would be held twice and a second
    # ledger row with its own TTL could be reclaimed, returning part of a live hold.
    delta: ReservationHandle | None = None
    if user_additional > ZERO or user_grown_tokens > 0:
        grown_user_leg = await reserve_budget(
            db,
            handle.user_id,
            user_additional,
            estimated_tokens=user_grown_tokens,
            requests=0,
            new_request=False,
            model=model,
            model_is_free=model_is_free,
            strategy=strategy,
            record_reservation=False,
        )
        if grown_user_leg.reserved:
            delta = grown_user_leg
            handle.estimate += delta.estimate
            handle.token_estimate += delta.token_estimate
            handle.reserved = True
    if delta is None and additional <= ZERO and grown_tokens == 0:
        return

    # Fold both deltas under one guard after both holds landed, so the ledger never claims more than
    # counters hold. If the guard is lost the sweep reclaimed this hold: give the deltas back and
    # unwind the handle; late settlement records the spend.
    grown = await ledger.grow(
        db,
        handle.reservation_id,
        user_delta=delta.estimate if delta is not None else ZERO,
        user_grew=delta is not None,
        scoped_delta=additional,
        token_delta=delta.token_estimate if delta is not None else 0,
        scoped_token_delta=grown_tokens,
    )
    if not grown:
        logger.warning(
            "Reservation %s was reclaimed as leaked before its top-up; returning the delta. "
            "Raise budget_reservation_ttl_sec above the slowest request served.",
            handle.reservation_id,
        )
        if additional > ZERO or grown_tokens > 0:
            await release_scoped(db, handle.scoped_budget_ids, additional, tokens=grown_tokens, requests=0)
            handle.scoped_estimate -= additional
            handle.scoped_token_estimate -= grown_tokens
        if delta is not None:
            values: dict[str, object] = {"reserved": ledger.release_reserved_expression(delta.estimate)}
            if delta.token_estimate:
                values["reserved_tokens"] = ledger.release_reserved_count_expression(
                    User.reserved_tokens, delta.token_estimate
                )
            await db.execute(
                update(User)
                .where(User.user_id == handle.user_id)
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            await db.commit()
            handle.estimate -= delta.estimate
            handle.token_estimate -= delta.token_estimate


async def hold_tool_call(
    db: AsyncSession,
    handle: ReservationHandle,
    amount: Decimal,
    *,
    strategy: str,
    calls: int = 1,
    tokens: int = 0,
    model_is_free: bool = False,
) -> Decimal | None:
    """All or nothing: a refusal gives back growth on ceilings that had room so the ledger matches
    counters. The commit ends the transaction so no budget row stays locked across the next
    provider call. On a DB error the handle keeps every growth that committed, so its settlement or
    refund gives it back, but not one whose release was sent.
    """
    held = max(to_usd(amount), ZERO) * calls
    held_tokens = max(tokens, 0) * calls
    before = replace(handle)
    try:
        await increase_reservation(
            db,
            handle,
            estimate=max(handle.estimate, handle.scoped_estimate) + held,
            tokens=max(handle.token_estimate, handle.scoped_token_estimate) + held_tokens if held_tokens else 0,
            model_is_free=model_is_free,
            strategy=strategy,
        )
    except HTTPException:
        # The ceilings are grown before the per-user leg, so a refusal there leaves them grown.
        await release_scoped(
            db,
            handle.scoped_budget_ids,
            handle.scoped_estimate - before.scoped_estimate,
            tokens=handle.scoped_token_estimate - before.scoped_token_estimate,
            commit=False,
        )
        # Before the commit, since one that reports failure may have landed: a release counted
        # twice takes another request's hold, a release lost only leaves this growth held.
        handle.scoped_estimate = before.scoped_estimate
        handle.scoped_token_estimate = before.scoped_token_estimate
        await db.commit()
        return None
    await db.commit()
    return held
