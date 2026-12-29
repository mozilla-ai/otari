"""No hold takes a row lock, so a refusal releases the holds already taken. Each ceiling is
independent, so children may sum to more than their parent.
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import and_, select
from sqlmodel import col

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.budgets import (
    SCOPE_API_TOKEN,
    SCOPE_ORG_MEMBER,
    SCOPE_ORGANIZATION,
    SCOPE_WORKSPACE,
    SCOPE_WORKSPACE_MEMBER,
    ScopeType,
)
from gateway.models.tenancy import OrganizationMember, Workspace, WorkspaceMember
from gateway.repositories.budgets import ApplicableCeiling, CeilingUsage, ScopedBudgetRepository, ScopeIdSets
from gateway.services.budgets._periods import period_window
from gateway.services.budgets._refusals import BlockedAxis, blocked_on
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

ZERO = Decimal(0)

# asyncpg raises a refused or reset connection as a bare OSError, which SQLAlchemy does not wrap.
HOLD_ERRORS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, OSError)

# Most specific first, so the closest ceiling refuses when several are exhausted. This is also the
# reservation order, so it must be total to keep lock order consistent.
SCOPE_PRECEDENCE: dict[str, int] = {
    SCOPE_WORKSPACE_MEMBER: 0,
    SCOPE_ORG_MEMBER: 1,
    SCOPE_API_TOKEN: 2,
    SCOPE_WORKSPACE: 3,
    SCOPE_ORGANIZATION: 4,
}

_SCOPE_SUBJECT: dict[str, str] = {
    SCOPE_ORGANIZATION: "Organization",
    SCOPE_WORKSPACE: "Workspace",
    SCOPE_WORKSPACE_MEMBER: "Member",
    SCOPE_ORG_MEMBER: "Member",
    SCOPE_API_TOKEN: "API key",
}


@dataclass(frozen=True)
class BudgetScopeRequest:
    api_key: APIKey | None
    provider_instance: str | None = None
    workspace_id: uuid.UUID | None = None


@dataclass(frozen=True)
class ApplicableBudget:
    budget_id: str
    scope_type: ScopeType
    provider_key_id: str | None
    token_limit: int | None = None
    request_limit: int | None = None

    @property
    def subject(self) -> str:
        return _SCOPE_SUBJECT.get(self.scope_type, "Budget")


def identity_uuid(user_id: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(user_id)
    except ValueError:
        return None


async def _resolve_identities(
    db: AsyncSession,
    *,
    user_id: str,
    scope: BudgetScopeRequest,
) -> ScopeIdSets:
    workspace_id = scope.workspace_id or await resolve_workspace_id(db, scope.api_key)
    owner = scope.api_key.user_id if scope.api_key is not None and scope.api_key.user_id else user_id
    identity = identity_uuid(owner)
    workspace_member_id: uuid.UUID | None = None
    org_member_id: uuid.UUID | None = None

    if identity is None:
        organization_id = await organization_for_workspace_id(db, workspace_id)
    else:
        # One query rather than three: the workspace names its organization, and
        # both membership rows hang off those two ids for this identity.
        row = (
            await db.execute(
                select(col(Workspace.organization_id), col(WorkspaceMember.id), col(OrganizationMember.id))
                .outerjoin(
                    WorkspaceMember,
                    and_(
                        col(WorkspaceMember.workspace_id) == col(Workspace.id),
                        col(WorkspaceMember.user_id) == identity,
                    ),
                )
                .outerjoin(
                    OrganizationMember,
                    and_(
                        col(OrganizationMember.organization_id) == col(Workspace.organization_id),
                        col(OrganizationMember.user_id) == identity,
                    ),
                )
                .where(col(Workspace.id) == workspace_id)
            )
        ).first()
        organization_id = None if row is None else row[0]
        if row is not None:
            workspace_member_id = row[1]
            org_member_id = row[2]

    return ScopeIdSets(
        organization_ids=() if organization_id is None else (str(organization_id),),
        workspace_ids=(str(workspace_id),),
        organization_member_ids=() if org_member_id is None else (str(org_member_id),),
        workspace_member_ids=() if workspace_member_id is None else (str(workspace_member_id),),
        api_key_ids=() if scope.api_key is None else (scope.api_key.id,),
    )


async def roll_ended_windows(
    ceilings_repository: ScopedBudgetRepository,
    ceilings: Sequence[ApplicableCeiling],
    now: datetime,
) -> None:
    """Guarded on period_end as a lock-free CAS: concurrent requests at the boundary all issue it,
    one wins. No hold is zeroed, so earlier holds release against the right counter; no backfill
    of slept-through windows.
    """
    for ceiling in ceilings:
        if ceiling.period_end is None or now < ceiling.period_end:
            continue
        budget_id, alignment = ceiling.scoped_budget_id, ceiling.reset_alignment
        try:
            window = period_window(now, duration=ceiling.budget_duration_sec, alignment=alignment)
        except ValueError:
            # Only reachable by a write that went around the API, and the safe
            # direction is to leave the exhausted window in place: not resetting
            # refuses requests, while guessing a cadence would admit them.
            logger.warning(
                "Scoped budget %s has an unrecognized reset_alignment %r; leaving its period in place",
                budget_id,
                alignment,
            )
            continue
        period_start, next_period_end = window if window is not None else (now, None)
        await ceilings_repository.roll_period(budget_id, now=now, period_start=period_start, period_end=next_period_end)


async def roll_and_list_applicable(
    db: AsyncSession, ceilings: Sequence[ApplicableCeiling]
) -> tuple[ApplicableBudget, ...]:
    now = datetime.now(UTC)
    if any(ceiling.period_end is not None and now >= ceiling.period_end for ceiling in ceilings):
        await roll_ended_windows(ScopedBudgetRepository(db), ceilings, now)
        await db.commit()
    return tuple(to_applicable_budget(ceiling) for ceiling in ceilings)


def get_provider_ceilings(
    ceilings: Sequence[ApplicableCeiling], provider_instance: str | None
) -> tuple[ApplicableCeiling, ...]:
    bound = [
        ceiling
        for ceiling in ceilings
        if ceiling.provider_key_id is None or ceiling.provider_key_id == provider_instance
    ]
    bound.sort(
        key=lambda ceiling: (
            SCOPE_PRECEDENCE.get(ceiling.scope_type, len(SCOPE_PRECEDENCE)),
            0 if ceiling.provider_key_id is not None else 1,
            ceiling.scoped_budget_id,
        )
    )
    return tuple(bound)


def to_applicable_budget(ceiling: ApplicableCeiling) -> ApplicableBudget:
    return ApplicableBudget(
        budget_id=ceiling.scoped_budget_id,
        scope_type=ceiling.scope_type,
        provider_key_id=ceiling.provider_key_id,
        token_limit=ceiling.token_limit,
        request_limit=ceiling.request_limit,
    )


async def get_scope_ceilings(
    db: AsyncSession, *, user_id: str, scope: BudgetScopeRequest
) -> tuple[ApplicableCeiling, ...]:
    scopes = await _resolve_identities(db, user_id=user_id, scope=scope)
    return tuple(await ScopedBudgetRepository(db).list_applicable(scopes))


async def release(
    db: AsyncSession,
    budget_ids: Sequence[str],
    amount: Decimal,
    *,
    tokens: int = 0,
    requests: int = 0,
    commit: bool = True,
) -> None:
    """``commit=False`` folds this into a surrounding unit of work, so the reservation ledger lands
    a hold's terminal status and the release it authorizes in one transaction. Each axis is
    released only when the reservation held something on it.
    """
    if not budget_ids or not (amount > ZERO or tokens > 0 or requests > 0):
        return
    await ScopedBudgetRepository(db).release_holds(budget_ids, amount, tokens=tokens, requests=requests)
    if commit:
        await db.commit()


async def give_back(
    db: AsyncSession, budget_ids: Sequence[str], amount: Decimal, *, tokens: int, requests: int
) -> None:
    """Release committed holds after a database error, which the caller then raises: a release that fails too is
    logged rather than raised in its place.
    """
    # PostgreSQL refuses every statement after a failed one until the rollback.
    with contextlib.suppress(*HOLD_ERRORS):
        await db.rollback()
    try:
        await release(db, budget_ids, amount, tokens=tokens, requests=requests)
    except HOLD_ERRORS as exc:
        with contextlib.suppress(*HOLD_ERRORS):
            await db.rollback()
        logger.error(
            "Could not give back a failed reservation's holds on scoped budgets %s; they may stay held: %s",
            ", ".join(budget_ids),
            describe_database_error(exc),
        )


async def release_refused(
    db: AsyncSession, budget_ids: Sequence[str], amount: Decimal, *, tokens: int, requests: int
) -> None:
    """``release``, tried again before its error is raised, unless it was the commit that failed: it may have landed."""
    if not budget_ids:
        return
    try:
        await release(db, budget_ids, amount, tokens=tokens, requests=requests, commit=False)
    except HOLD_ERRORS:
        await give_back(db, budget_ids, amount, tokens=tokens, requests=requests)
        raise
    await db.commit()


async def reserve(
    db: AsyncSession,
    budgets: Sequence[ApplicableBudget],
    amount: Decimal | None,
    *,
    tokens: int = 0,
    requests: int = 1,
    new_request: bool = True,
) -> ApplicableBudget | None:
    """One conditional UPDATE per ceiling, each committed before the next, so no lock spans two
    rows; on a refusal or a database error the holds already taken are released. new_request=False asks only whether a
    top-up delta fits, since the request's own hold already took the slot.
    """
    ceilings = ScopedBudgetRepository(db)
    held_amount = amount if amount is not None else ZERO
    taken: list[str] = []
    refused: ApplicableBudget | None = None
    try:
        for budget in budgets:
            held = await ceilings.hold(
                budget.budget_id, amount, tokens=tokens, requests=requests, new_request=new_request
            )
            # A commit that reports failure may have landed. Its ceiling is not in ``taken`` then, since a release
            # of a hold that never landed would take another request's.
            await db.commit()
            if not held:
                refused = budget
                break
            taken.append(budget.budget_id)
    except HOLD_ERRORS:
        await give_back(db, taken, held_amount, tokens=tokens, requests=requests)
        raise
    if refused is not None:
        await release_refused(db, taken, held_amount, tokens=tokens, requests=requests)
    return refused


async def blocked_axis(
    db: AsyncSession,
    budget: ApplicableBudget,
    *,
    amount: Decimal | None,
    tokens: int,
    requests: int,
    new_request: bool,
) -> BlockedAxis:
    """Return the capped axis that left this ceiling no room.

    The test must mirror both clauses of the admission test in ``ScopedBudgetRepository.hold``,
    or a refusal names the wrong axis.
    ``amount=None`` skips the dollar axis, which is named "budget".
    """
    usage = await ScopedBudgetRepository(db).get_usage(budget.budget_id)
    return refused_axis(usage, amount=amount, tokens=tokens, requests=requests, new_request=new_request)


def refused_axis(
    usage: CeilingUsage | None,
    *,
    amount: Decimal | None,
    tokens: int,
    requests: int,
    new_request: bool,
) -> BlockedAxis:
    if usage is None:
        return BlockedAxis("budget")
    axes = (
        (
            "budget",
            usage.max_budget if amount is not None else None,
            usage.current_spend,
            usage.reserved_spend,
            amount or ZERO,
        ),
        ("token", usage.token_limit, usage.current_tokens, usage.reserved_tokens, tokens),
        ("request", usage.request_limit, usage.current_requests, usage.reserved_requests, requests),
    )
    for name, cap, spent, reserved, wanted in axes:
        if cap is None:
            continue
        # Compared as Decimals whatever the driver handed back: a NUMERIC column
        # arrives as Decimal on PostgreSQL and can arrive as a float on SQLite,
        # and adding one of each raises rather than comparing.
        blocked = blocked_on(
            name,
            committed=Decimal(str(spent)) + Decimal(str(reserved)),
            cap=Decimal(str(cap)),
            wanted=Decimal(str(wanted)),
            new_request=new_request,
        )
        if blocked is not None:
            return replace(blocked, resets_at=usage.period_end)
    return BlockedAxis("budget")


async def settle(
    db: AsyncSession,
    budget_ids: Sequence[str],
    *,
    actual_cost: Decimal,
    held: Decimal,
    actual_tokens: int = 0,
    held_tokens: int = 0,
    requests: int = 0,
    held_requests: int = 0,
    counts_toward_budget: bool = True,
    commit: bool = True,
) -> None:
    """Recorded and released are separate arguments because an estimate is released while the
    measured figure is recorded, and a reservation the sweep reclaimed has a figure to record and
    nothing to release.
    """
    spend = actual_cost if counts_toward_budget else ZERO
    tokens = actual_tokens if counts_toward_budget else 0
    counted_requests = requests if counts_toward_budget else 0
    if not budget_ids or not (
        spend > ZERO or held > ZERO or tokens > 0 or held_tokens > 0 or counted_requests > 0 or held_requests > 0
    ):
        return
    await ScopedBudgetRepository(db).settle(
        budget_ids,
        spend=spend,
        held=held,
        tokens=tokens,
        held_tokens=held_tokens,
        requests=counted_requests,
        held_requests=held_requests,
    )
    if commit:
        await db.commit()


__all__ = [
    "ApplicableBudget",
    "BudgetScopeRequest",
    "blocked_axis",
    "get_provider_ceilings",
    "get_scope_ceilings",
    "identity_uuid",
    "refused_axis",
    "release",
    "reserve",
    "roll_and_list_applicable",
    "roll_ended_windows",
    "settle",
    "to_applicable_budget",
]
