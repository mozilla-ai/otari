"""A row is written after the holds it records, and a claim commits with its release, so the sweep
never releases an unheld amount and a terminal row never has an outstanding hold. The sweep takes
no row lock; try_terminate's conditional UPDATE decides between sweepers.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING

from sqlalchemy import case, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped

from gateway.core.database import create_session
from gateway.log_config import logger
from gateway.models.budgets import RESERVATION_EXPIRED, RESERVATION_SETTLED, ReservationStatus
from gateway.models.users import User
from gateway.repositories.budgets import HeldAmounts, ReservationRepository
from gateway.services.budgets._scoped_enforcement import release as release_scoped

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from gateway.models.budgets import BudgetReservation
    from gateway.services.budgets._scoped_enforcement import ApplicableBudget

ZERO = Decimal(0)


def release_reserved_expression(estimate: Decimal) -> object:
    """Uses CASE rather than GREATEST for SQLite, and Decimal arms because a float arm makes
    PostgreSQL type the expression double precision.
    """
    return case(
        (User.reserved - estimate < ZERO, ZERO),
        else_=User.reserved - estimate,
    )


def release_reserved_count_expression(column: Mapped[int], amount: int) -> object:
    return case((column - amount < 0, 0), else_=column - amount)


async def record(
    db: AsyncSession,
    *,
    user_id: str,
    user_reserved: bool,
    user_held: HeldAmounts,
    scoped_budgets: Sequence[ApplicableBudget],
    ceiling_held: HeldAmounts,
    ttl_seconds: int,
    commit: bool = True,
) -> str | None:
    """Returns None when the request holds nothing (free model, exempt key, no budget row); its
    settlement is then claimed by claim_request, since without it a retried settle would record
    spend twice.
    """
    if not user_reserved and not scoped_budgets:
        return None

    reservation_id = str(uuid.uuid4())
    await ReservationRepository(db).add(
        reservation_id,
        user_id=user_id,
        user_reserved=user_reserved,
        user_held=user_held if user_reserved else replace(user_held, requests=0),
        ceiling_held=ceiling_held,
        scoped_budget_ids=[applicable.budget_id for applicable in scoped_budgets],
        expires_at=datetime.now(UTC) + timedelta(seconds=ttl_seconds),
    )
    if commit:
        await db.commit()
    return reservation_id


async def landed(db: AsyncSession, reservation_id: str, *, user_id: str) -> bool:
    """For a row whose commit reported failure: True when it landed. Otherwise a released row
    under the same id takes its place, so the original can never land later. Never commits.
    """
    return await ReservationRepository(db).fence_unless_landed(reservation_id, user_id=user_id)


async def recorded(db: AsyncSession, reservation_id: str, *, user_id: str) -> bool:
    found = await landed(db, reservation_id, user_id=user_id)
    await db.commit()
    return found


async def release_unrecorded(
    db: AsyncSession,
    reservation_id: str,
    *,
    user_id: str,
    scoped_budget_ids: Sequence[str],
    held: HeldAmounts,
) -> bool:
    """A released row under the same id fences the outcomes: if the original row committed, this
    insert is a duplicate and the sweep owns the holds; otherwise it waits. The fence commits
    with the release, so holds are given back at most once.
    """
    try:
        await ReservationRepository(db).add_released(reservation_id, user_id=user_id)
        await release_scoped(
            db, scoped_budget_ids, held.amount, tokens=held.tokens, requests=held.requests, commit=False
        )
        await db.commit()
    except IntegrityError:
        await db.rollback()
        return False
    return True


async def grow(
    db: AsyncSession,
    reservation_id: str | None,
    *,
    user_delta: Decimal,
    user_grew: bool,
    scoped_delta: Decimal,
    token_delta: int = 0,
    scoped_token_delta: int = 0,
) -> bool:
    """Both legs are guarded on the row still being active: a row the sweep reclaimed is never
    revisited, so the caller must give the delta back. Grows the same row, never a second with
    its own TTL. True when no row exists.
    """
    if reservation_id is None:
        return True
    # The row and its lines grow in one transaction, so the lines cannot grow against a row that turned terminal.
    if not await ReservationRepository(db).grow(
        reservation_id,
        user_delta=user_delta,
        user_grew=user_grew,
        scoped_delta=scoped_delta,
        token_delta=token_delta,
        scoped_token_delta=scoped_token_delta,
    ):
        # A rollback here would expire every ORM instance in the session and force sync IO on the caller's next read.
        return False
    await db.commit()
    return True


class RequestClaim(Enum):
    HELD = "held"
    SETTLED = "settled"
    # The user's row is gone, and a claim cannot be written without it.
    UNWRITABLE = "unwritable"


async def claim_request(
    db: AsyncSession, reservation_id: str, *, user_id: str, ttl_seconds: int, counts_toward_budget: bool
) -> RequestClaim:
    """Claims a request with no ledger row, so a retry after a commit that landed but reported failure
    neither records spend nor releases a hold twice. Never commits, so claim and spend land together;
    no claim when spend does not count toward a budget.
    """
    if not counts_toward_budget:
        # An exempt key moves no counter, so there is no spend for a claim to make land once and the
        # ledger keeps no row for it.
        return RequestClaim.HELD
    repository = ReservationRepository(db)
    if await repository.add_claim(
        reservation_id, user_id=user_id, expires_at=datetime.now(UTC) + timedelta(seconds=ttl_seconds)
    ):
        return RequestClaim.HELD
    status = await repository.status(reservation_id)
    if status is None:
        return RequestClaim.UNWRITABLE
    # Its id is taken, so this settlement is a retry of one that wrote the claim. A claim still
    # active one wrote but never settled is this one's to finish instead.
    return RequestClaim.SETTLED if status == RESERVATION_SETTLED else RequestClaim.HELD


async def try_terminate(db: AsyncSession, reservation_id: str | None, status: ReservationStatus) -> bool:
    """The WHERE status = ACTIVE guard makes reconcile, refund and the sweep safe against each
    other. Never commits: the claim must land with its release, or a terminal row could keep a
    live hold that no sweep revisits.
    """
    if reservation_id is None:
        return True
    return await ReservationRepository(db).try_terminate(reservation_id, status)


async def try_settle_reclaimed(db: AsyncSession, reservation_id: str | None) -> bool:
    """Claims EXPIRED -> SETTLED for a request that outlived the sweep's reclaim: the hold is
    already back but the spend is still owed, or users.spend stays short. Same CAS as
    try_terminate and never commits.
    """
    if reservation_id is None:
        return False
    return await ReservationRepository(db).try_settle_reclaimed(reservation_id)


async def _release_holds(db: AsyncSession, reservation: BudgetReservation) -> None:
    """Only the winner of try_terminate calls this, so it subtracts unconditionally. Does not
    commit, so the claim and releases land together.
    """
    by_amounts: dict[HeldAmounts, list[str]] = {}
    for line in await ReservationRepository(db).list_lines(reservation.id):
        if line.held.amount > ZERO or line.held.tokens > 0 or line.held.requests > 0:
            by_amounts.setdefault(line.held, []).append(line.scoped_budget_id)
    # The user's row first, the ceilings last, the order every settlement locks them in.
    if reservation.user_reserved:
        values: dict[str, object] = {}
        if reservation.estimate > ZERO:
            values["reserved"] = release_reserved_expression(reservation.estimate)
        if reservation.token_estimate > 0:
            values["reserved_tokens"] = release_reserved_count_expression(
                User.reserved_tokens, reservation.token_estimate
            )
        if reservation.request_estimate > 0:
            values["reserved_requests"] = release_reserved_count_expression(
                User.reserved_requests, reservation.request_estimate
            )
        if values:
            # A soft-deleted user is written too, as at settlement: its hold is a
            # counter revival keeps, and the sweep is the only thing that gives a leaked one back.
            await db.execute(
                update(User)
                .where(User.user_id == reservation.user_id)
                .values(**values)
                .execution_options(synchronize_session=False)
            )

    for held, budget_ids in by_amounts.items():
        await release_scoped(
            db,
            budget_ids,
            held.amount,
            tokens=held.tokens,
            requests=held.requests,
            commit=False,
        )


async def _reclaim(db: AsyncSession, expired: Sequence[BudgetReservation]) -> int:
    reclaimed = 0
    for reservation in expired:
        # Claim and release in one transaction. Committing the claim first would
        # mean a failure in the release left a row terminal with its hold still
        # held, and no later sweep would look at that row again.
        if not await try_terminate(db, reservation.id, RESERVATION_EXPIRED):
            # This commits the empty transaction, because a rollback would expire the rows this loop iterates over.
            await db.commit()
            continue
        await _release_holds(db, reservation)
        await db.commit()
        reclaimed += 1
    return reclaimed


async def reclaim_expired_for_user(db: AsyncSession, user_id: str, *, limit: int = 20) -> int:
    expired = await ReservationRepository(db).list_expired(limit=limit, user_id=user_id)
    if not expired:
        return 0
    reclaimed = await _reclaim(db, expired)
    if reclaimed:
        logger.info("Reclaimed %d leaked budget reservation(s) for user %s", reclaimed, user_id)
    return reclaimed


async def sweep_expired(db: AsyncSession, *, batch_size: int) -> int:
    expired = await ReservationRepository(db).list_expired(limit=batch_size)
    if not expired:
        return 0
    reclaimed = await _reclaim(db, expired)
    if reclaimed:
        logger.info("Reclaimed %d leaked budget reservation(s) via the global sweep", reclaimed)
    return reclaimed


async def prune_terminal(db: AsyncSession, *, older_than_sec: int, batch_size: int) -> int:
    """Deletes by id to keep the statement bounded, ages by expires_at and tests terminal statuses
    by equality so the predicate rides ix_budget_reservations_status_expires_at; updated_at would
    need a third index.
    """
    if older_than_sec <= 0:
        return 0
    reservations = ReservationRepository(db)
    ids = await reservations.list_terminal_ids(
        expired_before=datetime.now(UTC) - timedelta(seconds=older_than_sec), limit=batch_size
    )
    if not ids:
        return 0
    await reservations.delete_by_ids(ids)
    await db.commit()
    return len(ids)


# How many batches one tick will drain before yielding. A backlog larger than
# this is left for the next tick rather than letting one pass run unbounded and
# hold a session open behind it.
_MAX_SWEEP_PASSES = 10


async def run_reservation_sweeper(interval: float, *, batch_size: int, retention_sec: int) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            async with create_session() as db:
                for _ in range(_MAX_SWEEP_PASSES):
                    if await sweep_expired(db, batch_size=batch_size) < batch_size:
                        break
                # Retention runs on the same tick rather than a timer of its own:
                # it is the same bounded, best-effort maintenance against the same
                # table, and a second lifespan task would double the machinery for
                # work that is never urgent.
                for _ in range(_MAX_SWEEP_PASSES):
                    if await prune_terminal(db, older_than_sec=retention_sec, batch_size=batch_size) < batch_size:
                        break
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Budget reservation sweep failed; retrying in %ss",
                interval,
                exc_info=True,
            )


__all__ = [
    "grow",
    "reclaim_expired_for_user",
    "prune_terminal",
    "record",
    "run_reservation_sweeper",
    "release_reserved_expression",
    "sweep_expired",
    "try_settle_reclaimed",
    "try_terminate",
]
