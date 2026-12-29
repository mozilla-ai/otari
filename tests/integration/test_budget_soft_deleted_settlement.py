"""Settling, refunding and reclaiming a hold whose user is soft-deleted still writes the counters.

End users are soft-deleted and revived with the counters they had, so a request
that finishes while its user is deleted must still record its spend and give its
hold back. Otherwise the revived user keeps the hold and never receives the
spend, and the budget is enforced against the wrong total.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, TypeVar

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.models.budgets import RESERVATION_SETTLED, Budget, BudgetReservation
from gateway.models.users import User
from gateway.repositories.budgets import reservation_repository
from gateway.services.budgets import increase_reservation, reconcile_reservation, refund_reservation, reserve_budget
from gateway.services.budgets._ledger import reclaim_expired_for_user, sweep_expired

T = TypeVar("T")


def _run(scenario: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Create the schema on a fresh in-memory SQLite database and run one scenario."""

    async def main() -> T:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            session_factory = async_sessionmaker(engine, expire_on_commit=False)
            async with session_factory() as session:
                return await scenario(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


async def _seed(session: AsyncSession) -> None:
    session.add(Budget(budget_id="cap", max_budget=Decimal(10), budget_duration_sec=3600))
    session.add(User(user_id="alice", budget_id="cap"))
    await session.commit()


async def _soft_delete(session: AsyncSession) -> None:
    await session.execute(update(User).where(User.user_id == "alice").values(deleted_at=datetime.now(UTC)))
    await session.commit()


async def _revive(session: AsyncSession) -> User:
    await session.execute(update(User).where(User.user_id == "alice").values(deleted_at=None))
    await session.commit()
    session.expunge_all()
    return (await session.execute(select(User).where(User.user_id == "alice"))).scalar_one()


def test_settling_while_soft_deleted_records_spend_and_releases_the_hold() -> None:
    """A $6 charge held at $1 leaves $6 spent, so a further $5 no longer fits a $10 cap."""

    async def scenario(session: AsyncSession) -> tuple[Decimal, Decimal]:
        await _seed(session)
        handle = await reserve_budget(session, "alice", Decimal(1))
        assert handle.reserved is True

        # The request outlives the deletion, which is what deleting an end user
        # during an in-flight completion does.
        await _soft_delete(session)
        await reconcile_reservation(session, handle, Decimal(6))

        user = await _revive(session)
        with pytest.raises(Exception) as refused:
            await reserve_budget(session, "alice", Decimal(5))
        assert getattr(refused.value, "status_code", None) == 403, (
            f"a $5 hold was admitted after a $6 charge on a $10 cap: {refused.value}"
        )
        return user.spend, user.reserved

    assert _run(scenario) == (Decimal(6), Decimal(0))


def test_refunding_while_soft_deleted_releases_the_hold() -> None:
    """A failed request on a deleted user gives its hold back, so nothing sticks to the revival."""

    async def scenario(session: AsyncSession) -> Decimal:
        await _seed(session)
        handle = await reserve_budget(session, "alice", Decimal(4))
        assert handle.reserved is True

        await _soft_delete(session)
        await refund_reservation(session, handle)

        user = await _revive(session)
        assert user.spend == Decimal(0)
        return user.reserved

    assert _run(scenario) == Decimal(0)


@pytest.mark.parametrize("sweep", ["user", "all"], ids=["opportunistic", "scheduled"])
def test_a_sweep_releases_a_leaked_hold_of_a_soft_deleted_user(sweep: str) -> None:
    """A hold abandoned by a deleted user is given back by whichever sweep reaches it."""

    async def scenario(session: AsyncSession, sweep: str) -> Decimal:
        await _seed(session)
        handle = await reserve_budget(session, "alice", Decimal(3))
        assert handle.reserved is True

        await _soft_delete(session)
        # Age the row past its TTL, which is all the sweep reads.
        await session.execute(
            update(BudgetReservation)
            .where(BudgetReservation.id == handle.reservation_id)
            .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
        await session.commit()

        if sweep == "user":
            assert await reclaim_expired_for_user(session, "alice") == 1
        else:
            assert await sweep_expired(session, batch_size=10) == 1

        user = await _revive(session)
        assert user.spend == Decimal(0)
        return user.reserved

    assert _run(lambda session: scenario(session, sweep)) == Decimal(0)


def test_a_reclaimed_hold_gives_its_growth_back_after_a_soft_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    """The growth a top-up takes after its hold was reclaimed is released, deleted user or not.

    The per-user delta is held and committed before the ledger row is asked to
    record it, so a user deleted in that window is a user whose delta the cleanup
    still has to give back. Skipping a deleted row there leaves the growth on the
    counter for good, and the revived user keeps a hold no request owns.
    """

    async def scenario(session: AsyncSession) -> Decimal:
        await _seed(session)
        handle = await reserve_budget(session, "alice", Decimal(1))
        assert handle.reserved is True

        # The hold was reclaimed while the request ran.
        # Grow by $2, with the deletion landing in the window a request outliving
        # its user leaves open: after the delta is committed, before the row is grown.
        await session.execute(
            update(BudgetReservation)
            .where(BudgetReservation.id == handle.reservation_id)
            .values(status=RESERVATION_SETTLED)
        )
        await session.commit()

        original_grow = reservation_repository.ReservationRepository.grow

        async def grow_after_deletion(self: Any, reservation_id: str, **kwargs: Any) -> bool:
            await _soft_delete(session)
            return await original_grow(self, reservation_id, **kwargs)

        monkeypatch.setattr(reservation_repository.ReservationRepository, "grow", grow_after_deletion)
        await increase_reservation(session, handle, estimate=Decimal(3))

        user = await _revive(session)
        return user.reserved

    assert _run(scenario) == Decimal(1)
