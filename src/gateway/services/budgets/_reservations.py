from __future__ import annotations

import contextlib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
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
from gateway.core.usage import cache_read_tokens_of, cache_tokens_in_prompt_of, cache_write_tokens_of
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

# Every counter in this module is a ``NUMERIC(18, 6)`` column, so the constants
# the SQL is built from are ``Decimal`` too. A bare ``0.0`` in a CASE arm or a
# ``.values()`` would make PostgreSQL resolve the whole expression as double
# precision and hand a binary-rounded amount back to an exact column.
ZERO = Decimal(0)

# Fallback when a caller does not thread the deployment's
# ``budget_reservation_ttl_sec`` through. Only the reserve site in ``_pipeline``
# has the config object to hand; the batch, search and pass-through sites take
# this. Fifteen minutes is well past the slowest request any of them serves, and
# reclaiming a live hold is the one failure the TTL must not have.
DEFAULT_RESERVATION_TTL_SEC = 900


async def _active_user_with_budget(db: AsyncSession, user_id: str) -> tuple[User, Budget | None] | None:
    """A non-deleted user and the budget it is attached to, in one query; no lock is taken."""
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
    # Both cadences, through the one derivation. Reading only
    # ``budget_duration_sec`` here left a calendar-aligned budget with a null
    # next reset, and a null next reset never fires, so the row never refilled.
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
    if rowcount and rowcount > 0:
        # Captured before commit: rollback() expires ORM instances, so reading
        # user.user_id in the error path would attempt sync IO in the async
        # session (MissingGreenlet), masking the original commit error.
        user_id_str = user.user_id
        reset_log = BudgetResetLog(
            user_id=user_id_str,
            budget_id=budget.budget_id,
            previous_spend=user.spend,
            reset_at=now,
            next_reset_at=next_reset_at,
        )
        db.add(reset_log)
        try:
            await db.commit()
        except SQLAlchemyError as e:
            await db.rollback()
            logger.error("Failed to commit CAS budget reset for user '%s': %s", user_id_str, e)
            raise
        refreshed = await get_active_user(db, user_id_str)
        return refreshed or user

    # Another request rolled the window first. Commit the empty transaction rather
    # than roll it back: rollback() expires every instance in the session, and the
    # caller goes on to read this user, its budget and the request's resolved
    # prices. Refreshed, since the row now holds the other request's reset.
    await db.commit()
    await db.refresh(user)
    return user


async def get_budget_state(
    db: AsyncSession, user_id: str, scope: BudgetScopeRequest | None = None, *, strategy: str = "for_update"
) -> BudgetState:
    """Read what a routing policy's budget conditions need.

    The numbers are those of the tightest budget gating the request: the user's
    own and, given ``scope``, every spend ceiling on the scopes it bills to that
    caps all providers. A provider-narrowed ceiling is left out, since which
    provider the request reaches is what the policy is deciding. ``used_pct`` is
    the highest of their percentages and ``remaining_usd`` the least headroom.

    Each is computed from what is committed, recorded spend plus holds, which is
    the total the budget gate enforces (:func:`reserve_budget`). Bare spend would
    let a tier-down rule read a smaller number than the gate does and fire late.

    A $0 cap is exhausted, as the gate treats it, so it reads as fully used.

    Both fields are ``None`` when no finite budget applies, which includes a key
    flagged ``exclude_from_budget`` and a ``disabled`` strategy: no budget gates
    the request, so none may tier it down. An undefined value never matches a
    condition, so the policy falls through to its default.
    """
    if _normalize_strategy(strategy) == "disabled" or (
        scope is not None and scope.api_key is not None and scope.api_key.exclude_from_budget
    ):
        return BudgetState()
    caps: list[tuple[float, float]] = []
    row = (
        await db.execute(
            select(User.spend, User.reserved, Budget.max_budget)
            .outerjoin(Budget, User.budget_id == Budget.budget_id)
            .where(User.user_id == user_id, User.deleted_at.is_(None))
        )
    ).one_or_none()
    if row is not None:
        spend, reserved, max_budget = row
        if max_budget is not None:
            caps.append((float(spend or 0) + float(reserved or 0), float(max_budget)))

    if scope is not None:
        now = datetime.now(UTC)
        for ceiling in await get_scope_ceilings(db, user_id=user_id, scope=scope):
            if ceiling.provider_key_id is not None or ceiling.max_budget is None:
                continue
            # An ended window is rolled before the request reserves against it,
            # which zeroes recorded spend and keeps the holds.
            ended = ceiling.period_end is not None and now >= ceiling.period_end
            recorded = ZERO if ended else ceiling.current_spend
            caps.append((float(recorded + ceiling.reserved_spend), float(ceiling.max_budget)))

    if not caps:
        return BudgetState()
    # Narrowed deliberately: ``BudgetState`` feeds a routing policy's percentage
    # and headroom conditions, which are thresholds rather than accounting, and
    # the compiler that reads them is float throughout.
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
    """Check if a model is free (both input and output prices are 0).

    Args:
        db: Database session
        model: Model identifier (e.g., "provider/model" or "model")
        pricing_provider: Resolved provider instance, when ``model`` is already
            the bare model name.
        organization_id: Whose rates decide it. A model the deployment prices at
            zero is not free to an organization that overrode it, and one the
            deployment charges for is free to an organization that overrode it to
            zero, so this has to be the same resolution the request is billed by.

    Returns:
        True if the model is free, False otherwise or if pricing not found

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
    """Which capped axis had no room, for the refusal message, and when the user's window ends.

    The gate is one conditional UPDATE that matches no row, so nothing in its
    result says which of three caps bound. Recomputed here from the counters, on
    the refusal path only, so a cutover onto a token or request cap has something
    to read: "exceeded budget limit" alone cannot tell an operator a spent
    allowance from a spent token allowance.

    The test per axis is the gate's own, both clauses, or this names no axis for
    the commonest refusal of all: a request that fits the remaining headroom
    exactly because there is none, which the strict clause is what catches.
    Returns the first axis with no room, in the order the gate builds its
    clauses; where two are exhausted at once, either answer is true.

    **The dollar axis is called "budget", not "spend".** That keeps the message a
    dollar refusal has always sent byte for byte, which callers and their tests
    key on, and the ask this answers was for signal on the two axes that had
    none. A refusal that changes wording for the case that already worked buys
    nothing and breaks readers. The one dollar refusal it was false for, a hold
    larger than the headroom left, carries both amounts instead (``BlockedAxis``).

    ``amount=None`` is the free-model request, whose dollar axis the gate does not
    ask about at all. It is skipped here for the same reason: naming an axis the
    request was never gated on would report the one cap with room as the one that
    refused, which is worse than the unqualified word this replaced.
    """
    # Widened rather than trusted: these come off a User the session may still
    # hold as the caller assigned it, so ``spend`` can be the float a fixture
    # wrote and ``float + Decimal`` raises. ``to_usd`` at the boundary is the same
    # rule the counters themselves follow.
    axes: tuple[tuple[str, Decimal | int | None, Decimal | int, Decimal | int], ...] = (
        # A NULL cap on the dollar axis and an absent amount are different
        # reasons to skip it, and both mean it cannot be what refused.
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
    # Every capped axis has room, so the row moved under this request between the
    # gate and here, or the user was deleted. Neither is an axis, and naming one
    # would be a guess.
    return BlockedAxis("budget")


async def _key_limit_is_shared(db: AsyncSession, ceiling_id: str) -> bool:
    """Whether the budget behind a key's ceiling caps anything besides that key, as `_KeyCap` decides it."""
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
    """The detail of a refusal by a scoped ceiling, which names the limit and the way on when a key's own refused."""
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
    """The 403 for a budget with no room, with ``Retry-After`` when its window ending would let the request in.

    ``end_user_budget_id`` is the budget of the end user refused, sent in ``Otari-End-User-Budget`` as an admitted
    request's is, so a caller can tell which budget it was put on.
    """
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
    """How to bill a successful response whose provider reported no usage, per ``stream_missing_usage_policy``."""

    # The model's charge. ``None`` leaves the row what it has, which for a token-priced model is nothing.
    cost_override: Decimal | None
    # What the row records as its failure, when the policy treats the answer as an error.
    error: str | None
    allow_free: bool
    # The tokens the token ceiling settles at: the request's own size, which a per-user hold may not have bound.
    settled_tokens: int = 0


@dataclass(frozen=True)
class RequestSize:
    """The request's own size, which an estimate is priced from whatever budget it holds against."""

    prompt_chars: int
    max_output_tokens: int | None
    default_output_tokens: int
    # The largest output the model serves, when the catalog knows it. A client cannot ask for more than the
    # model can produce, so this is what bounds the output an estimate assumes.
    model_output_limit: int | None = None
    # The answers the request asks for (Chat Completions' ``n``), each written up to the output limit.
    choices: int = 1

    def estimated_output_tokens(self) -> int:
        """The output tokens an estimate assumes: what the request asked for, up to what the model serves."""
        output_tokens = self.max_output_tokens if self.max_output_tokens is not None else self.default_output_tokens
        return clamp_output_tokens(output_tokens, self.model_output_limit) * max(self.choices, 1)

    def estimated_tokens(self) -> int:
        """The request's token total: its prompt plus the output the estimate assumes."""
        return estimate_prompt_tokens(self.prompt_chars) + self.estimated_output_tokens()


def missing_usage_settlement(
    policy: str,
    *,
    pricing: ModelPricing | None,
    size: RequestSize | None,
    cache_write_ttl: Literal["5m", "1h"] | None = None,
    facts: PriceFacts = NO_FACTS,
) -> MissingUsageSettlement:
    """How to bill a successful response whose provider reported no usage, per ``stream_missing_usage_policy``.

    ``estimate`` and ``fail`` both charge what the request is estimated to have cost, since an answer that
    certainly used tokens must not settle at zero; ``fail`` also records the request as errored.
    ``allow_free`` charges the model nothing. A model priced per request is billed by the request, not by
    the usage it reports, and a caller settles it as an ordinary success rather than asking this.

    The amount comes from ``size`` and ``pricing``, never from a budget hold: a user with no per-user
    budget, only scoped budgets, a budget-exempt key, or a deployment that disables ``budget_strategy``
    holds nothing, and the hold is zero there for every request whatever it will cost. The output it
    prices is :meth:`RequestSize.estimated_output_tokens`: the request's own limit, or the configured
    default where it sets none, rather than the model's whole output limit a hold assumes, since a hold is
    an upper bound and this is a charge. A request whose size or rate is unknown settles at nothing, and a
    rate no completion meter reads holds nothing.

    Streamed and non-streamed answers share this, so a policy cannot mean one thing on a stream and
    another on a whole response.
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
    """Tracks a budget reservation so it can be reconciled or released.

    ``reserved`` records whether ``estimate`` was added to ``users.reserved``.
    The scoped fields are separate, because a user with no budget can still hold against a scoped ceiling.
    """

    user_id: str
    estimate: Decimal
    reserved: bool
    strategy: str
    # When false, reconciliation records the usage row's cost but does NOT write it
    # to ``users.spend`` and never gates enforcement. Set for requests on keys flagged
    # ``exclude_from_budget`` (and reused for imported usage). Defaults to true so every
    # existing construction site keeps the normal enforced behavior.
    counts_toward_budget: bool = True
    # The scoped ceilings this reservation is holding against, in the order the
    # holds were taken, and the amount held on each. Empty for a caller that
    # passes no scope, which is what keeps every pre-existing construction site
    # (an empty handle for external spend, the vision side-call) inert here.
    scoped_budgets: tuple[ApplicableBudget, ...] = ()
    scoped_estimate: Decimal = ZERO
    # What each leg holds on the other two axes, split per leg exactly as the
    # money amount is. One figure for both was wrong rather than merely terse: a
    # top-up grows the ceilings unconditionally and the user leg only when it has
    # a budget to grow, so a single figure released the delta from whichever leg
    # it was last written for and stranded it on the other. Nothing releases a
    # stranded hold, because the reservation goes terminal and no sweep revisits
    # it, so the ceiling loses that headroom for the rest of its window.
    token_estimate: int = 0
    scoped_token_estimate: int = 0
    request_estimate: int = 0
    scoped_request_estimate: int = 0
    # This is None when the request holds nothing: a free model under no cap, a budget-exempt key, or nothing capped.
    reservation_id: str | None = None
    # The id this request's row is claimed under when it holds nothing, which is ``reservation_id``
    # whenever there is one. Fixed at admission so every settlement of it claims the same identity.
    _claim_id: str | None = field(default=None, repr=False, compare=False)
    # The time to live of a ledger row written for this reservation after admission.
    reservation_ttl_sec: int = DEFAULT_RESERVATION_TTL_SEC
    # What a refusal on the key's own limit says about raising it, which a top-up of this hold repeats.
    key_refusal_hint: KeyRefusalHint | None = None
    # Every ceiling on the request's scopes, whichever provider it caps, so a fallback finds its own without a query.
    # It has no default, so a construction site cannot leave out the ceilings a fallback must pass.
    scope_ceilings: tuple[ApplicableCeiling, ...] = field(kw_only=True)

    @property
    def scoped_budget_ids(self) -> tuple[str, ...]:
        """The ids of the scoped ceilings this reservation holds against."""
        return tuple(applicable.budget_id for applicable in self.scoped_budgets)

    @property
    def holds_nothing(self) -> bool:
        """Whether no leg holds anything, which admission writes no ledger row for.

        "Holds nothing" is about what is on the counters, not about who the handle stands for: an
        empty handle ``record_external_spend`` builds for spend already incurred answers ``True``
        too, and its settlement claims under the fresh id it was given.
        """
        return not self.reserved and not self.scoped_budgets

    def __post_init__(self) -> None:
        """Fix the id this request settles under when it holds nothing, so every settlement of it claims it."""
        if self._claim_id is None:
            self._claim_id = str(uuid.uuid4())

    @property
    def claim_id(self) -> str:
        """The id this request's settlement claims: its row's when it has one, else the one fixed at admission.

        A retried settle of the request claims the same id and finds it taken, where a fresh id per
        settlement would let two of them record the spend.
        """
        return self.reservation_id or cast("str", self._claim_id)


@dataclass(frozen=True)
class EstimateInputs:
    """The size of a request, which its budget hold on any model is computed from.

    The hold is the most the provider can bill the request: its whole input and every output token it may
    write. A request that sets no output limit can be written up to the model's own, so that is what it
    holds; ``default_output_tokens`` stands in only where the catalog does not know the model's limit. A turn
    that continues state the provider stored is billed that state as input too, which the request does not
    carry, so it holds the model's context window, or ``stored_context_tokens`` where that is unknown.
    """

    prompt_chars: int
    max_output_tokens: int | None
    default_output_tokens: int
    # The largest output the model serving the request is known to produce, when the catalog knows it. A
    # client cannot be charged output the model could not write, so this bounds what every estimate assumes.
    model_output_limit: int | None = None
    cache_write_ttl: Literal["5m", "1h"] | None = None
    # What the request says about itself that a price's rules ask.
    facts: PriceFacts = NO_FACTS
    # The answers the request asks for (Chat Completions' ``n``), each written up to the output limit.
    choices: int = 1
    # The largest input the model serving the request reads, when the catalog knows it.
    model_context_limit: int | None = None
    # Set for a turn that continues provider-stored state: the input tokens it holds for that state where
    # ``model_context_limit`` is unknown. ``None`` for a request that carries its whole input.
    stored_context_tokens: int | None = None

    def _output_per_choice(self, default: int) -> int:
        output_tokens = self.max_output_tokens if self.max_output_tokens is not None else default
        return clamp_output_tokens(output_tokens, self.model_output_limit)

    def estimated_output_tokens(self) -> int:
        """The output tokens a hold assumes: the declared cap up to what the model serves, else the model's limit."""
        unset = self.model_output_limit if self.model_output_limit is not None else self.default_output_tokens
        return self._output_per_choice(unset) * max(self.choices, 1)

    def held_prompt_chars(self) -> int:
        """The input a hold prices, in characters: the request's own, or the stored context it continues."""
        if self.stored_context_tokens is None:
            return self.prompt_chars
        stored = self.model_context_limit if self.model_context_limit is not None else self.stored_context_tokens
        return max(self.prompt_chars, max(stored, 0) * CHARS_PER_TOKEN)

    def estimate(self, pricing: ModelPricing | None) -> Decimal:
        """The request's hold at ``pricing``: its whole input and the most output the model serving it can write."""
        return estimate_cost(
            pricing,
            prompt_chars=self.held_prompt_chars(),
            max_output_tokens=self.estimated_output_tokens(),
            default_output_tokens=self.default_output_tokens,
            cache_write_ttl=self.cache_write_ttl,
            facts=self.facts,
        )

    def estimated_tokens(self) -> int:
        """The request's token hold, bounded by the same output figure its dollar estimate prices."""
        return estimate_prompt_tokens(self.held_prompt_chars()) + self.estimated_output_tokens()

    def quota_tokens(self) -> int:
        """The tokens a per-minute rule counts the request at: its own prompt and its cap, or the configured default.

        Smaller than :meth:`estimated_tokens`, as a provider's own quota counts a request, since a rule meters
        a rate rather than bounding what one request may spend.
        """
        return estimate_prompt_tokens(self.prompt_chars) + self._output_per_choice(self.default_output_tokens) * max(
            self.choices, 1
        )

    def bounded_output(self, written: int | None) -> int:
        """The output tokens of one round, capped at what the model serves and never negative.

        ``written`` is what that round reported writing, or ``None`` where it reported no usage and the
        request's own output limit stands. Priced and counted by one figure, so the two axes agree.
        """
        if written is None:
            return self.estimated_output_tokens()
        return clamp_output_tokens(written, self.model_output_limit)

    def get_reserved_output_tokens(self, pricing: ModelPricing | None) -> int | None:
        """Return the output tokens an estimate on ``pricing`` assumes, or None where a lower limit cannot shrink it."""
        if pricing is None or not has_completion_meter(pricing) or priced_per_request(pricing):
            return None
        if pricing.output_price_per_million <= 0:
            return None
        return self.estimated_output_tokens()


# The characters a token is assumed to carry, as every estimate here reads a prompt.
CHARS_PER_TOKEN = 4


def clamp_output_tokens(output_tokens: int, model_output_limit: int | None) -> int:
    """``output_tokens`` floored at zero and capped at what the model serves, where the catalog knows that."""
    if model_output_limit is not None:
        output_tokens = min(output_tokens, model_output_limit)
    return max(output_tokens, 0)


def estimate_tokens(
    *,
    prompt_chars: int,
    max_output_tokens: int | None,
    default_output_tokens: int,
) -> int:
    """Upper-bound total tokens for a request, for the token ceiling's hold.

    The same two figures :func:`estimate_cost` prices, summed instead of priced,
    so a token hold and a dollar hold describe one request rather than two
    guesses about it. Reconciled to the measured total at settlement.
    """
    prompt_tokens = (max(prompt_chars, 0) + 3) // 4
    output_tokens = max_output_tokens if max_output_tokens is not None else default_output_tokens
    return prompt_tokens + max(output_tokens, 0)


def estimate_output_tokens(streamed_chars: int) -> int:
    """Tokens for ``streamed_chars`` of output text, at the same ``chars / 4`` as the prompt estimate."""
    return (max(streamed_chars, 0) + 3) // 4


def estimate_prompt_tokens(prompt_chars: int) -> int:
    """Tokens for a request of ``prompt_chars``, the prompt half of :func:`estimate_tokens`."""
    return estimate_tokens(prompt_chars=prompt_chars, max_output_tokens=0, default_output_tokens=0)


def estimate_abandoned_stream_usage(
    *, policy: str, prompt_chars: int | None, streamed_chars: int
) -> CompletionUsage | None:
    """Usage to bill for a stream the client abandoned before the provider reported any.

    Only the ``estimate`` policy bills one, and only when the request's size is known.
    """
    if policy != "estimate" or prompt_chars is None:
        return None
    prompt_tokens = estimate_prompt_tokens(prompt_chars)
    output_tokens = estimate_output_tokens(streamed_chars)
    return CompletionUsage(
        prompt_tokens=prompt_tokens, completion_tokens=output_tokens, total_tokens=prompt_tokens + output_tokens
    )


def _reports_prompt(usage: CompletionUsage) -> bool:
    """Whether ``usage`` counts the prompt, including one cache reads or writes served in full."""
    return bool(usage.prompt_tokens or cache_read_tokens_of(usage) or cache_write_tokens_of(usage))


def topped_up_partial_usage(
    *,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage,
    usage_is_final: bool,
) -> CompletionUsage | None:
    """``reported_usage`` raised to what a stream that stopped short evidently used, or None when it stands.

    A report the provider marked final always stands. Otherwise the completion tokens are raised to an
    estimate of the text streamed to the client, never projected to a full completion, and a prompt the
    report does not count (no input, cache read or cache write tokens) is estimated from the request.
    Anthropic reports its input in ``message_start``, so its prompt is kept as reported.
    """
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
    """The usage row to write for a stream the client abandoned."""

    usage: CompletionUsage | None
    incomplete: bool
    error: str | None


def settle_abandoned_stream(
    *,
    policy: str,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage | None,
    usage_is_final: bool,
    has_tool_work: bool,
    per_request: bool = False,
    held: EstimateInputs | None = None,
) -> AbandonedStreamRow | None:
    """The row an abandoned stream owes, or None when there is nothing to bill.

    A model priced ``per_request`` always gets a row: the provider was answering the request when the client
    left, so its rate is owed whatever usage was reported. Under the ``estimate`` policy, usage the provider
    reported only in part (an Anthropic stream's input) is topped up as :func:`settle_cut_stream` tops up a
    provider cut, so leaving early never costs less.

    ``held`` is the request's size where the stream may owe output it never streamed (a reasoning model, read
    on after the client left, or a gateway tool loop). Without the provider's final usage, the ``estimate`` and
    ``fail`` policies then bill what admission held: the prompt and the whole output limit, never less than the
    provider reported.
    """
    if held is not None and not (reported_usage is not None and usage_is_final) and policy != "allow_free":
        return AbandonedStreamRow(usage=_held_usage(held, reported_usage), incomplete=True, error=None)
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


def _held_usage(held: EstimateInputs, reported_usage: CompletionUsage | None) -> CompletionUsage:
    """The prompt and output limit ``held`` assumes, raised to whatever ``reported_usage`` counts."""
    prompt_tokens = estimate_prompt_tokens(held.held_prompt_chars())
    output_tokens = held.estimated_output_tokens()
    # Cache reads and writes a provider counts apart from the prompt are input too, kept in their own
    # buckets: only the input they and the prompt leave short of the hold is added, and the total counts them.
    apart_from_prompt = 0
    if reported_usage is not None:
        reported_prompt = reported_usage.prompt_tokens or 0
        if not cache_tokens_in_prompt_of(reported_usage):
            apart_from_prompt = cache_read_tokens_of(reported_usage) + cache_write_tokens_of(reported_usage)
        prompt_tokens = reported_prompt + max(prompt_tokens - reported_prompt - apart_from_prompt, 0)
        output_tokens = max(output_tokens, reported_usage.completion_tokens or 0)
    base = reported_usage or CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    if reported_usage is not None and (
        prompt_tokens > (reported_usage.prompt_tokens or 0) or output_tokens > (reported_usage.completion_tokens or 0)
    ):
        # A cost the provider stated (OpenRouter's) covers only the rounds it answered, and would settle in place
        # of the tokens raised to the hold, so it is dropped and they are priced at the model's rate.
        base = type(base).model_validate({k: v for k, v in base.model_dump().items() if k != "cost"})
    return base.model_copy(
        update={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + apart_from_prompt + output_tokens,
        }
    )


def settle_cut_stream(
    *,
    policy: str,
    prompt_chars: int | None,
    streamed_chars: int,
    reported_usage: CompletionUsage | None,
    usage_is_final: bool,
) -> CompletionUsage | None:
    """The usage a stream the provider cut owes, or None when the row keeps what the provider reported.

    Only the ``estimate`` policy bills one. The output is estimated from the text streamed to the client,
    never projected to a full completion, and is billed even when the request's size is unknown (a tool
    loop's), with the prompt then left at zero. Usage the provider reported is topped up by
    :func:`topped_up_partial_usage`.
    """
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
    """Estimate request cost up front for budget pre-debit.

    There is no tokenizer in the gateway, so prompt tokens are approximated as
    ``chars / 4`` (a common rough heuristic), rounded up to a whole token.
    Output tokens default to the
    request's declared max, falling back to ``default_output_tokens`` when the
    caller leaves the output unbounded. When Anthropic cache creation is
    requested, the input is conservatively reserved at the rate a write on the
    requested TTL bills at (a ``1h`` request also covers its 5m writes), since
    any prompt token could become a cache write. The estimate is reconciled to
    actual usage on completion. A rate in a unit no completion meter reads
    settles unpriced, so it holds nothing. The rate is priced at the rules
    ``facts`` meet, its context the estimated prompt. ``output_token_limit`` caps
    the assumed output at what the model serves, where the catalog knows it: a
    client that asks for a million tokens of a model that writes eight thousand
    cannot cost a million tokens.
    """
    if pricing is None or not has_completion_meter(pricing):
        return ZERO
    # Whole tokens, rounded up: a fraction of a token is not billable, and the
    # estimate is an upper bound, so the fraction rounds towards the gateway.
    prompt_tokens = (max(prompt_chars, 0) + 3) // 4
    pricing = apply_rules(pricing, replace(facts, context=prompt_tokens)).rate
    # `is None` rather than falsy: max_output_tokens == 0 is an explicit "no
    # output" bound and must not fall through to the default cap. Clamp negatives
    # so a hostile max_output_tokens can't produce a negative estimate.
    output_tokens = max_output_tokens if max_output_tokens is not None else default_output_tokens
    output_tokens = clamp_output_tokens(output_tokens, output_token_limit)
    # Stays ``Decimal``: the estimate is an upper bound reconciled against an
    # exact settlement and so *could* be narrowed here, but on an answer the
    # provider returned without usage it is what the row settles at
    # (:func:`missing_usage_settlement`), which makes it accounting after
    # all. Keeping it exact also means the amount released is the amount held
    # (mozilla-ai/otari#691).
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
    """Upper bound a rerank request holds against its budgets before dispatch.

    A per-request rate holds the search units the documents imply, so a request
    over many or long documents cannot settle at several times what it held. A
    per-token rate holds the input tokens estimated from the query and documents.
    """
    if pricing is not None and priced_per_request(pricing):
        chunks = sum(max(1, ceil((query_chars + chars) / 4 / _SEARCH_CHUNK_TOKENS)) for chars in document_chars)
        units = max(1, ceil(chunks / _DOCUMENTS_PER_SEARCH_UNIT))
        return search_unit_cost(units, apply_rules(pricing, facts).rate)
    prompt_chars = query_chars + sum(document_chars)
    return estimate_cost(
        pricing, prompt_chars=prompt_chars, max_output_tokens=None, default_output_tokens=0, facts=facts
    )


def count_estimate(pricing: ModelPricing | None, *, meter: str, count: int, facts: PriceFacts = NO_FACTS) -> Decimal:
    """What a request billed by ``count`` under ``meter`` holds: exactly what that count settles at."""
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
    """What a request holds for what it says it will report: exactly what that report settles at.

    ``quantities`` is what the request measures in each unit, ``units`` the
    counts it reports, and ``slot`` the slot of the rate it bills under. A
    quantity the rate prices nothing of holds nothing, as an unpriced
    request does.
    """
    clamped = {meter: min(max(count, 0), MAX_REPORTED_UNITS) for meter, count in units.items()}
    measured = {unit: max(Decimal(quantity), ZERO) for unit, quantity in quantities.items()}
    charge = price_usage(pricing, tokens=None, units=clamped, quantities=measured, slot=slot, facts=facts)
    return charge.cost if charge is not None else ZERO


def _ceiling_held(scoped: tuple[ApplicableBudget, ...], usd: Decimal | None, tokens: int, requests: int) -> HeldAmounts:
    """Return what each of ``scoped`` holds, which is nothing when the request holds no ceiling."""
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
    """Build the handle for a hold that has been taken, and ledger it.

    The row is written here, after every conditional UPDATE has landed, so the
    ledger never claims a hold the counters do not have. The reverse window (a
    hold with no row) is the leak the sweep already bounds; this one would have
    the sweep hand back an amount nobody holds.

    A ledger write that fails does not fail the request. The hold is already live
    at this point, so raising would leave the caller with no handle to reconcile
    or refund and guarantee the very leak the ledger exists to prevent. Degrading
    to an unledgered hold keeps the caller's normal settlement path working,
    which is exactly the behavior every reservation had before this table existed.

    ``user_hold_uncommitted`` says the per-user hold is still in this transaction,
    so it commits with its ledger row, one commit where there were two. A failure
    then takes the hold with it, and the ceilings' holds, committed already, are
    given back before the error is raised, so the request is refused holding
    nothing rather than served on a hold that is not there.
    """
    reservation_id: str | None = None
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
            )
        except SQLAlchemyError:
            # Leave the session usable for the caller's own settlement writes; a
            # failed commit otherwise poisons it for the rest of the request.
            with contextlib.suppress(SQLAlchemyError):
                await db.rollback()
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
        reservation_ttl_sec=ttl_seconds,
        scope_ceilings=scope_ceilings,
    )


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
    """Atomically pre-debit an estimated cost against every budget that applies.

    Raises ``HTTPException`` 404 for an unknown user and 403 when the user is blocked or a budget has no room.
    No row lock is held across the provider call.
    ``organization_id`` selects the rate overrides that decide whether ``model`` is free.
    Without it the deployment price list decides.
    ``model_is_free`` is that answer from a caller that already priced ``model``, and skips the lookup.
    A caller that passes no token estimate holds no tokens, so a token ceiling binds it at settlement.
    ``requests`` is 1 for a request that takes its own hold and 0 for a top-up.
    ``new_request=False`` marks a top-up, which is checked only for whether the delta fits.
    ``scope`` adds the tenancy-scoped ceilings, and every one of them must also admit the estimate.
    The scoped ceilings are held first and released if the per-user gate refuses, so a refused request leaves no hold.
    ``record_reservation=False`` writes no ledger row, for a top-up whose request already has one.
    ``reserved_output_tokens`` is the output allowance ``estimate`` was priced at, for a refusal to name.
    ``key_refusal_hint`` is how a refusal by the calling key's own limit tells its holder to raise it.

    NOTE: The caller must pass the returned handle to :func:`reconcile_reservation` or :func:`refund_reservation`.
    """
    # Widened once, here, so every expression below is exact whatever the caller
    # handed in: a route that estimates a flat dollar amount still passes a float,
    # and in PostgreSQL a float added to a NUMERIC column resolves the whole
    # expression as double precision.
    #
    # Defense-in-depth: estimates derive from client-controlled fields (max
    # tokens, image count). A negative estimate would *reduce* users.reserved and
    # weaken the budget gate, so never let one reach the DB.
    held = max(to_usd(estimate), ZERO)
    # Clamped at both ends for the same reason ``held`` is floored: both derive
    # from client-controlled request fields. A negative would *reduce* a hold and
    # weaken the gate; an enormous one is worse than useless, because the gate
    # adds it to the counters in BIGINT and a sum past the type answers with a 500
    # instead of the 403 the request had earned. Nothing else bounds the output
    # token count a caller can ask for.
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

    # Budget-exempt request (e.g. a key flagged exclude_from_budget): the user is
    # still validated and a block still rejects, but no estimate is reserved and
    # reconciliation will not write spend. The handle carries the decision so every
    # downstream reconcile/refund site inherits it.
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
            # Always reset via the atomic CAS path: reserve_budget never holds a
            # row lock (see for_update=False above), so a non-atomic
            # read-modify-write reset would let concurrent requests at the reset
            # boundary double-reset (duplicate reset logs, clobbered spend).
            user = await _cas_reset_user_budget(db, user, budget, now)

    # Resolved after the per-user lookup so a caller that passes no scope keeps
    # the original fast path exactly, and skipped entirely when there is nothing
    # to hold against on either mechanism.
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

    # A free model spends no dollars, so the dollar axis is neither held nor
    # gated: ``usd`` goes to None below and reconciliation adds its (zero) cost to
    # spend. Priced at the caller's organization's rate, so "free" means free at
    # what this request will settle at rather than at the deployment's list price.
    #
    # It still takes a hold wherever anything is capped, dollars included. A budget
    # capping tokens or requests gates them here as for any other request, and a
    # dollar cap needs the hold for the gateway-run tools: each priced call grows it
    # through the dollar gate, and settlement records their spend on the ceilings
    # the hold names. The model call itself is never refused on dollars.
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

    # Reclaim this user's leaked holds, the same idiom as the period roll above: a
    # hold an earlier request left behind keeps shrinking this user's headroom
    # with nothing ever releasing it: the reset zeroes spend and leaves the hold
    # where it is.
    #
    # Deliberately here rather than earlier, so it costs a query only on a request
    # that is actually about to take a hold. Everything above this line returns a
    # handle holding nothing (no budget and no ceiling, an uncapped free model, a disabled
    # strategy, an exempt key), and none of those can be refused by a leak, so
    # sweeping for one would be a read per request bought for nothing. Skipped on
    # a top-up too, which runs inside a request whose own hold is live.
    #
    # Skipped as well when the row just read holds nothing: with a per-user budget
    # every hold of this user, leaked or live, holds a request on the row, so a row
    # holding none has nothing of this user's to reclaim. A user with no budget
    # holds on the ceilings alone, which the row does not show, so it still looks.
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
        # Reachable only with scoped ceilings held (the no-budget, no-scope case
        # returned above), so the user leg of the handle is deliberately empty.
        return await _held_handle(
            db,
            user_id=user_id,
            user_reserved=False,
            # Reachable only with ceilings held and no per-user budget, so the
            # user leg holds nothing on any axis and the ceilings hold everything.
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
        # No cap on any axis, but still reserve so reconciliation math is uniform
        # and concurrent spend is reflected immediately.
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

    # Clauses per capped axis, and none for an axis the budget leaves NULL. Each
    # axis rejects a hold that would push committed usage past its cap, and an
    # arrival is additionally rejected when the axis is already at or over it,
    # which is the pre-reservation ``spend >= max_budget`` semantics and also
    # catches zero-estimate requests like audio for a maxed-out user. A top-up is
    # asked only whether the delta fits (``new_request``). Every axis must admit
    # the hold, so they are ANDed, and a request refused on any takes none.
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
        # The scoped ceilings admitted this request and are already holding it, so
        # give every axis back before rejecting. Without this the holds would leak
        # on every per-user refusal and permanently shrink each ceiling.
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
    """Settle a reservation: record actual usage and release the held estimate.

    ``actual_tokens`` is the measured total for the token ceiling, the way
    ``actual_cost`` is for the dollar one. A settlement site with no token count
    to hand (a tool charge, a batch create) leaves it zero, which is exact for
    those: they consume no provider tokens. The request count needs no argument,
    because a reservation is one request and the handle already says so.

    Note: if this UPDATE/commit fails (e.g. a transient DB error after the
    provider call succeeded), the held estimate is not released and stays in
    ``users.reserved``. The claim and the writes below are one transaction, so a
    failure rolls the row back to active rather than leaving it terminal with its
    hold still held, and the TTL sweep reclaims it. Before the ledger nothing did:
    the budget reset zeroes ``spend`` and leaves ``reserved`` untouched, so such a
    hold was never given back.

    Idempotent by reservation identity: the first caller to claim the ledger row
    does the work and any later one is a no-op, so two settlement sites firing for
    one request cannot release the hold twice. A request that outlived its own TTL
    is the one exception: the sweep has already returned its hold, so this records
    the spend it still owes and releases nothing.

    This is the single authority for writing ``users.spend`` on the billable
    path: the usage-log writer no longer touches spend, so reconciliation must
    run for every served request (even when ``actual_cost`` is 0, to release the
    reservation). Runs inline in the request, not in the (possibly batched) log
    writer, so the next request's reservation sees fresh totals.
    """
    await _stage_settlement(db, handle, actual_cost, actual_tokens=actual_tokens)
    # One commit for the claim, the ceilings and the user row: a claim committed
    # alone could leave the row terminal with its hold held and its spend
    # unrecorded, which no sweep revisits. A lost claim commits its empty
    # transaction too, since ``rollback()`` expires every ORM instance in the
    # session and the caller's next attribute read would then be sync IO.
    await db.commit()


async def _stage_settlement(
    db: AsyncSession, handle: ReservationHandle, actual_cost: Decimal | float, *, actual_tokens: int
) -> None:
    """Write what :func:`reconcile_reservation` settles, in the caller's transaction, without committing it."""
    # Claim the terminal transition first: whoever wins it is the only caller that releases the hold
    # and records the spend. A request that holds nothing has no row to win, so its settlement writes
    # the claim, and a claim an earlier settlement of it already terminated makes this one its retry.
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
        # Losing that claim has two causes and they settle differently. Another
        # settlement site for this request already ran, and there is nothing left
        # to do; or the TTL sweep reclaimed the hold while the request was still
        # alive, in which case the hold is gone but the spend it went on to incur
        # is still owed. Dropping it would leave ``users.spend`` permanently short
        # of the sum of that user's rows, which is the counter a 403 is decided
        # against.
        if not await ledger.try_settle_reclaimed(db, row):
            return
        reclaimed_early = True
        logger.warning(
            "Reservation %s was reclaimed as leaked before its request settled; recording the spend "
            "without releasing a hold. Raise budget_reservation_ttl_sec above the slowest request served.",
            row,
        )
    # The settled cost reaches ``users.spend`` unchanged: both are exact to the
    # micro-dollar, so the sum of a user's rows is the counter a 403 is decided
    # against. A caller still holding a float (an imported amount, a platform
    # report) is widened rather than the counter narrowed. Never let a negative
    # cost reduce recorded spend.
    spent = max(to_usd(actual_cost), ZERO)
    settled_tokens = max(actual_tokens, 0)
    values: dict[str, object] = {}
    # Budget-exempt rows are recorded (their cost still lands on the usage row) but
    # never fold into users.spend, so they cannot gate a later request. Gating the
    # spend write here (not merely skipping the reserve) is what makes an empty
    # handle safe at every reconcile site.
    if spent and handle.counts_toward_budget:
        values["spend"] = User.spend + spent
    # The window counters are recorded only on a leg that held, unlike ``spend``,
    # which is this user's lifetime ledger and has an external-spend writer. A
    # user with no budget has no window to count over, so counting there would
    # accumulate against whatever budget was attached next.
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
    # The user's row before the ceilings, here and in every transaction that writes
    # both, so they always lock in one order; the ceilings last because a key's
    # requests all share its ceiling's row, which is then locked only until the commit.
    #
    # A soft-deleted user is written too: reviving one keeps its counters, and a
    # deleted user of a service key is revived by its next request, so skipping
    # the row here would lose this request's spend and leave its hold outstanding.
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
    """Fold already-incurred cost into ``users.spend`` outside the reservation flow.

    Used by asynchronous billable paths (batch results) where the create-time
    reservation has already been reconciled and no live hold exists at the point
    the cost becomes known. This deliberately does not enforce the budget: the
    spend has already happened upstream at the provider, so it is recorded, not
    gated. Writing goes through :func:`reconcile_reservation`'s settlement (with
    an empty handle) so ``users.spend`` still has a single writer.

    **Never commits**: its callers fold the spend inside a Unit of Work block
    beside the charge and the usage rows it pays for, which commits them once.

    Scoped ceilings are deliberately not touched here. The handle that held them
    was reconciled when the batch was created, and this path has no request scope
    to resolve a workspace or a provider from, so folding the cost in would have
    to guess which ceilings it belonged to.

    Dollars only, for the same reason: the handle is unreserved, so the window
    counters are not its to move (see :func:`reconcile_reservation`), and a batch
    of ten thousand prompts therefore contributes nothing to a token cap however
    many tokens it used. ``docs/budgets.md`` says so, and says to cap
    batch-heavy workloads in dollars. Moving that boundary means giving this path
    a window to count over, not passing a token count through it.
    """
    handle = ReservationHandle(user_id=user_id, estimate=ZERO, reserved=False, strategy="disabled", scope_ceilings=())
    await _stage_settlement(db, handle, cost, actual_tokens=0)


async def refund_reservation(db: AsyncSession, handle: ReservationHandle) -> None:
    """Release a reservation without recording spend (e.g. provider failure).

    Idempotent by reservation identity, for the same reason as
    :func:`reconcile_reservation`: ``release_reservation`` in ``_pipeline`` is
    reachable from roughly seven sites, and only control flow (a ``raise`` after
    each) has kept two of them from firing for one request.
    """
    if not await ledger.try_terminate(db, handle.reservation_id, RESERVATION_RELEASED):
        # Commit rather than roll back the empty transaction: the guarded UPDATE
        # matched nothing, so there is nothing to undo, and ``rollback()`` expires
        # every ORM instance in the session regardless of ``expire_on_commit``,
        # turning the caller's next attribute read into sync IO on an async session.
        await db.commit()
        return
    # The user's row first, the ceilings last; see :func:`reconcile_reservation`.
    # A soft-deleted user is written too, for the reason given there.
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
    # One commit, for the reason given in :func:`reconcile_reservation`.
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
    """Grow an existing reservation atomically when the request size increases.

    Used when the billable size grows after the initial reservation, e.g. the
    content normalizer expands an attachment into extracted prompt text.
    ``estimate`` and ``tokens`` are the request's new size.
    Each leg grows by what it lacks of that size, because the two legs can hold different amounts.
    The delta is reserved with the same atomic conditional UPDATE as
    :func:`reserve_budget` (so the budget gate stays effective on the true
    size), then folded into ``handle`` so the existing reconcile/refund path
    releases the full held amount.

    Like :func:`reserve_budget`, this raises on budget rejection and does *not*
    clean up the prior hold: the caller owns refunding ``handle`` on failure (the
    request routes wrap the whole post-reservation setup in a refund-on-error
    block). No-op when no leg lacks any of the new size.

    The scoped ceilings are grown on exactly the rows the original reservation
    took, not re-resolved: the request scope has not changed, and re-resolving
    would risk holding twice against a ceiling that appeared in between.

    The request axis is deliberately not grown, here or in the ledger: this is
    the same request the original reserve already counted, and holding a second
    one would spend a request cap twice on it.
    """
    # Clamped here, not only inside the per-user call below: the scoped hold is
    # taken first, so a size bounded after it has already gone out is one the
    # ceilings added to a BIGINT unbounded. Same overflow that turns a 403 into a
    # 500 as the admission estimate's clamp prevents.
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
    # A budget-exempt request never grows a reservation: there is nothing to hold and
    # nothing to gate. Without this, the top-up path would silently re-enter the
    # enforced flow and reserve against the user's budget.
    if not handle.counts_toward_budget:
        return
    if additional > ZERO or grown_tokens > 0:
        # A free model's growth adds no dollars, so the dollar axis is not asked, as at admission.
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
    # No scope is passed through: the scoped ceilings were just grown above, and
    # letting the inner call resolve them again would hold the delta twice.
    # ``record_reservation=False`` for the same reason in the ledger: this request
    # already has a row, and a second one would carry its own TTL and could be
    # reclaimed on its own, handing back part of a live hold.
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
    # A per-user leg with no budget takes no hold, so the row has nothing to record when the ceilings took none either.
    if delta is None and additional <= ZERO and grown_tokens == 0:
        return

    # Fold both deltas into the row under one guard, after both holds have landed,
    # for the same reason the original reserve writes its row last: the ledger must
    # never claim more than the counters hold.
    #
    # Losing the guard means the sweep reclaimed this hold while the request was
    # still running. The row is terminal and nothing will look at it again, so the
    # deltas just taken would be held by something with no owner. Give them back,
    # and unwind the handle, so the request carries on against the amount it
    # actually holds: nothing. It will still settle, and the late-settlement path
    # in :func:`reconcile_reservation` records what it spent.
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
    """Grow every leg of ``handle`` by ``amount`` and ``tokens`` for each of ``calls`` calls, and commit.

    A gateway tool call holds dollars; a tool loop's next model round holds its
    prompt's tokens too, and on a ``model_is_free`` model only its tokens.

    One hold for all of them, all or nothing: the amount held, or ``None`` where
    a budget or a ceiling has no room for it, with the ceilings that had room
    given their growth back, so refused calls hold nothing and the ledger still
    matches the counters. The commit ends the transaction either way, so no
    budget row stays locked across the next provider call. Work pending on
    ``db`` lands in that commit too.

    Raises:
        DATABASE_ERRORS: with ``handle`` restored to what it held before; the
            caller rolls ``db`` back.
    """
    held = max(to_usd(amount), ZERO) * calls
    held_tokens = max(tokens, 0) * calls
    before = replace(handle)
    try:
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
            handle.scoped_estimate = before.scoped_estimate
            handle.scoped_token_estimate = before.scoped_token_estimate
            await db.commit()
            return None
        await db.commit()
    except DATABASE_ERRORS:
        for item in fields(handle):
            setattr(handle, item.name, getattr(before, item.name))
        raise
    return held
