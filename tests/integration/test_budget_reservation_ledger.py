"""The reservation ledger: one row per in-flight hold, and what that row buys.

``users.reserved`` and ``scoped_budgets.reserved_spend`` were counters with no
identity behind them (mozilla-ai/otari#742), so two things the gateway is
supposed to guarantee were unreachable: a release could not tell whether it had
already run, and a leaked hold could be seen only in aggregate. These cover both,
plus the paths that deliberately write no row.

The counters themselves are covered by ``test_scoped_budgets.py`` and
``test_budget_race_condition.py``; nothing here re-asserts how a hold is taken.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import delete, event, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from gateway.api.routes import _pipeline as pipeline
from gateway.core import database
from gateway.core.config import GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.budgets import (
    RESERVATION_ACTIVE,
    RESERVATION_EXPIRED,
    RESERVATION_RELEASED,
    RESERVATION_SETTLED,
    Budget,
    BudgetReservation,
    BudgetReservationScope,
    ScopedBudget,
)
from gateway.models.pricing import ModelPricing
from gateway.models.users import User
from gateway.services.budgets import (
    EstimateInputs,
    ReservationHandle,
    _reservations,
    hold_tool_call,
    increase_reservation,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
)
from gateway.services.budgets import _ledger as ledger
from gateway.services.budgets._scoped_enforcement import release as scoped_release
from gateway.services.pricing import ToolCharges
from gateway.services.pricing_service import ResolvedPricing
from gateway.types.tool_charges import LabelCalls

from .conftest import _to_async_url
from .test_scoped_budgets import Fixture, _build_tenancy, _counters, _request_counters, _scoped, move

# asyncpg's refused and reset connections reach the caller unwrapped.
_GONE = pytest.mark.parametrize(
    "error",
    [OperationalError("COMMIT", None, Exception("gone")), ConnectionResetError("reset")],
    ids=["wrapped", "bare"],
)


@pytest_asyncio.fixture
async def tenancy(async_db: AsyncSession) -> Fixture:
    return await _build_tenancy(async_db, "ledger")


async def _rows(db: AsyncSession, user_id: str) -> list[BudgetReservation]:
    return list(
        (
            await db.execute(
                select(BudgetReservation)
                .where(BudgetReservation.user_id == user_id)
                .order_by(BudgetReservation.created_at)
            )
        )
        .scalars()
        .all()
    )


async def _lines(db: AsyncSession, reservation_id: str) -> list[BudgetReservationScope]:
    return list(
        (
            await db.execute(
                select(BudgetReservationScope).where(BudgetReservationScope.reservation_id == reservation_id)
            )
        )
        .scalars()
        .all()
    )


async def _status(db: AsyncSession, reservation_id: str) -> str:
    """Re-read a reservation's status from the database.

    ``try_terminate`` is a Core UPDATE with ``synchronize_session=False``, so a
    row this test already loaded still carries its pre-claim status in the
    identity map. Expire first, or the assertion tests the session rather than
    the database.
    """
    db.expire_all()
    return (await db.get_one(BudgetReservation, reservation_id)).status


async def _user(db: AsyncSession, user_id: str) -> User:
    await db.refresh(await db.get_one(User, user_id))
    return await db.get_one(User, user_id)


async def _with_budget(db: AsyncSession, tenancy: Fixture, *, max_budget: float | None = 20.0) -> None:
    """Give the billed user an enforced per-user budget."""
    budget_id = f"ledger-{uuid.uuid4()}"
    db.add(Budget(budget_id=budget_id, max_budget=max_budget))
    await db.flush()
    user = await db.get_one(User, tenancy.user_id)
    user.budget_id = budget_id
    await db.commit()


@pytest.mark.asyncio
async def test_a_hold_becomes_a_row_on_both_mechanisms(async_db: AsyncSession, tenancy: Fixture) -> None:
    """One reservation, one row, and one line per ceiling it holds against."""
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 2.0, scope=tenancy.scope())

    assert handle.reservation_id is not None
    rows = await _rows(async_db, tenancy.user_id)
    assert len(rows) == 1
    assert rows[0].id == handle.reservation_id
    assert rows[0].status == RESERVATION_ACTIVE
    assert rows[0].user_reserved is True
    assert rows[0].estimate == Decimal("2.000000")
    assert rows[0].expires_at > datetime.now(UTC)

    lines = await _lines(async_db, handle.reservation_id)
    assert [line.scoped_budget_id for line in lines] == [cap.id]
    assert (lines[0].amount, lines[0].request_amount) == (Decimal("2.000000"), 1)
    assert rows[0].request_estimate == 1


@pytest.mark.asyncio
async def test_reconcile_is_idempotent_by_reservation_identity(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A second reconcile records no second spend and returns no second hold.

    Without the row this passed silently in the worst possible direction: the
    release expression clamps at zero, so the double subtraction showed up as an
    under-count of live holds rather than as an error, weakening the very cap the
    reserve gate enforces.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 4.0, scope=tenancy.scope())
    await reconcile_reservation(async_db, handle, 1.0)
    await reconcile_reservation(async_db, handle, 1.0)

    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("1.000000")
    assert user.reserved == Decimal("0.000000")
    current, reserved = await _counters(async_db, cap.id)
    assert current == pytest.approx(1.0)
    assert reserved == pytest.approx(0.0)

    rows = await _rows(async_db, tenancy.user_id)
    assert rows[0].status == RESERVATION_SETTLED


@pytest.mark.asyncio
async def test_refund_is_idempotent_and_records_no_spend(async_db: AsyncSession, tenancy: Fixture) -> None:
    """Two refunds for one request return the hold once and never write spend.

    ``release_reservation`` in ``_pipeline`` is reachable from roughly seven
    sites; only a ``raise`` after each has kept two of them from firing.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 3.0, scope=tenancy.scope())
    await refund_reservation(async_db, handle)
    await refund_reservation(async_db, handle)

    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("0.000000")
    assert user.reserved == Decimal("0.000000")
    current, reserved = await _counters(async_db, cap.id)
    assert current == pytest.approx(0.0)
    assert reserved == pytest.approx(0.0)
    rows = await _rows(async_db, tenancy.user_id)
    assert rows[0].status == RESERVATION_RELEASED


@pytest.mark.asyncio
async def test_reconcile_after_a_refund_writes_nothing(async_db: AsyncSession, tenancy: Fixture) -> None:
    """The two settlement verbs race each other too, not just themselves."""
    await _with_budget(async_db, tenancy)
    handle = await reserve_budget(async_db, tenancy.user_id, 5.0)
    await refund_reservation(async_db, handle)
    await reconcile_reservation(async_db, handle, 5.0)

    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("0.000000")
    assert user.reserved == Decimal("0.000000")


@pytest.mark.asyncio
async def test_a_second_hold_survives_the_first_being_reclaimed(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A leaked hold is reclaimed on its own, and a live one beside it is untouched.

    This is the guarantee a counter could not give: before the ledger the only
    visible fact was a total, so the leaked amount could be cleared only by the
    budget's next reset, which for a budget with no reset period never came.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    leaked = await reserve_budget(async_db, tenancy.user_id, 3.0, scope=tenancy.scope())
    live = await reserve_budget(async_db, tenancy.user_id, 2.0, scope=tenancy.scope())

    # Age only the first one past its TTL.
    assert leaked.reservation_id is not None
    row = await async_db.get_one(BudgetReservation, leaked.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()

    reclaimed = await ledger.reclaim_expired_for_user(async_db, tenancy.user_id)
    assert reclaimed == 1

    user = await _user(async_db, tenancy.user_id)
    assert user.reserved == Decimal("2.000000")  # only the live hold remains
    _, reserved = await _counters(async_db, cap.id)
    assert reserved == pytest.approx(2.0)

    assert await _status(async_db, leaked.reservation_id) == RESERVATION_EXPIRED
    assert live.reservation_id is not None
    assert await _status(async_db, live.reservation_id) == RESERVATION_ACTIVE


@pytest.mark.asyncio
async def test_settling_a_reclaimed_hold_does_not_release_it_twice(async_db: AsyncSession, tenancy: Fixture) -> None:
    """The sweep and the request's own settlement contend; only one releases.

    The request that leaked may still be alive and finish after the sweep has
    given its hold back. Its reconcile must then record the spend it owes but not
    subtract the hold a second time.
    """
    await _with_budget(async_db, tenancy)
    handle = await reserve_budget(async_db, tenancy.user_id, 4.0)
    assert handle.reservation_id is not None
    row = await async_db.get_one(BudgetReservation, handle.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()

    assert await ledger.sweep_expired(async_db, batch_size=10) == 1
    user = await _user(async_db, tenancy.user_id)
    assert user.reserved == Decimal("0.000000")

    # The late reconcile records the spend it owes (users.spend is the sum of that
    # user's rows, and the request really did cost this) but releases nothing: the
    # sweep already gave the hold back.
    await reconcile_reservation(async_db, handle, 1.0)
    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("1.000000")
    assert user.reserved == Decimal("0.000000")
    assert await _status(async_db, handle.reservation_id) == RESERVATION_SETTLED

    # And a second late settlement is still a no-op.
    await reconcile_reservation(async_db, handle, 1.0)
    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("1.000000")
    assert user.reserved == Decimal("0.000000")


@pytest.mark.asyncio
async def test_two_concurrent_settlements_release_the_hold_once(
    async_db: AsyncSession, postgres_url: str, tenancy: Fixture
) -> None:
    """Six simultaneous reconciles of one reservation: exactly one lands.

    The sequential cases above are the shape this actually takes in production (a
    streaming callback and an error path both firing), but the claim has to hold
    under real contention too, which is the DoD line this issue was filed on.
    """
    await _with_budget(async_db, tenancy)
    handle = await reserve_budget(async_db, tenancy.user_id, 6.0)

    engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def settle() -> None:
        async with factory() as session:
            await reconcile_reservation(session, handle, 1.5)

    try:
        await asyncio.gather(*(settle() for _ in range(6)))
    finally:
        await engine.dispose()

    user = await _user(async_db, tenancy.user_id)
    assert user.spend == Decimal("1.500000")
    assert user.reserved == Decimal("0.000000")


@pytest.mark.asyncio
async def test_a_top_up_grows_the_row_it_already_has(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A grown reservation stays one row.

    Two rows for one request would each carry their own TTL and could be
    reclaimed independently, handing back part of a hold that is still live.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 1.0, scope=tenancy.scope())
    await increase_reservation(async_db, handle, estimate=3.0)

    rows = await _rows(async_db, tenancy.user_id)
    assert len(rows) == 1
    assert rows[0].estimate == Decimal("3.000000")
    assert handle.reservation_id is not None
    lines = await _lines(async_db, handle.reservation_id)
    assert lines[0].amount == Decimal("3.000000")

    # And the grown hold is released in full, not just the original estimate.
    await refund_reservation(async_db, handle)
    user = await _user(async_db, tenancy.user_id)
    assert user.reserved == Decimal("0.000000")
    _, reserved = await _counters(async_db, cap.id)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_top_up_after_a_reclaim_returns_the_delta(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A top-up that loses the row gives its delta back on both counters.

    The sweep reclaims a hold on the assumption its request is gone. When it is
    wrong, a top-up would otherwise leave the delta held by a terminal row that
    no later sweep will look at again, which is a leak the ledger cannot see.
    Both legs of the grow are guarded on that, not just the per-user one.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 1.0, scope=tenancy.scope())
    assert handle.reservation_id is not None
    row = await async_db.get_one(BudgetReservation, handle.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()
    assert await ledger.sweep_expired(async_db, batch_size=10) == 1

    await increase_reservation(async_db, handle, estimate=3.0)

    # The delta is back on both counters, and the row was not resurrected.
    assert (await _user(async_db, tenancy.user_id)).reserved == Decimal("0.000000")
    _, reserved = await _counters(async_db, cap.id)
    assert reserved == pytest.approx(0.0)
    assert await _status(async_db, handle.reservation_id) == RESERVATION_EXPIRED
    async_db.expire_all()
    assert (await async_db.get_one(BudgetReservation, handle.reservation_id)).estimate == Decimal("1.000000")
    lines = await _lines(async_db, handle.reservation_id)
    assert lines[0].amount == Decimal("1.000000")
    # The handle no longer claims to hold what it gave back.
    assert handle.estimate == Decimal("1.000000")
    assert handle.scoped_estimate == Decimal("1.000000")


@pytest.mark.asyncio
async def test_terminal_rows_are_pruned_past_the_retention_window(async_db: AsyncSession, tenancy: Fixture) -> None:
    """Retention deletes finished rows and never touches a live one.

    The table gains a row per billable request and nothing else removes one. What
    a request cost lives durably in ``usage_logs``; this row only ever existed to
    make an in-flight hold reclaimable.
    """
    await _with_budget(async_db, tenancy)
    settled = await reserve_budget(async_db, tenancy.user_id, 1.0)
    await reconcile_reservation(async_db, settled, 1.0)
    live = await reserve_budget(async_db, tenancy.user_id, 1.0)

    # Nothing is old enough yet.
    assert await ledger.prune_terminal(async_db, older_than_sec=3600, batch_size=10) == 0

    assert settled.reservation_id is not None
    async_db.expire_all()
    row = await async_db.get_one(BudgetReservation, settled.reservation_id)
    # Retention ages a row by ``expires_at``, not ``updated_at``, so the whole
    # predicate rides ix_budget_reservations_status_expires_at.
    row.expires_at = datetime.now(UTC) - timedelta(days=8)
    await async_db.commit()

    assert await ledger.prune_terminal(async_db, older_than_sec=604800, batch_size=10) == 1
    remaining = {row.id for row in await _rows(async_db, tenancy.user_id)}
    assert settled.reservation_id not in remaining
    assert live.reservation_id in remaining
    # The lines went with it.
    assert await _lines(async_db, settled.reservation_id) == []

    # A retention of 0 is "keep forever", not "delete everything".
    assert await ledger.prune_terminal(async_db, older_than_sec=0, batch_size=10) == 0


@pytest.mark.asyncio
async def test_a_request_that_holds_nothing_writes_no_row(async_db: AsyncSession, tenancy: Fixture) -> None:
    """No budget and no ceiling means nothing to reclaim, so admission writes no row.

    The ledger is on the hot path of every billable request; a row for a hold
    that does not exist would be pure write amplification. The request's
    settlement writes its own claim instead, which is what makes a retried settle
    a no-op (``test_passthrough_settle.py``): a savepoint, an insert and a kept
    row per settle are the price of that.
    """
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0)

    assert handle.reservation_id is None
    assert await _rows(async_db, tenancy.user_id) == []


@pytest.mark.asyncio
async def test_a_budget_exempt_request_writes_no_row(async_db: AsyncSession, tenancy: Fixture) -> None:
    """An exempt key reserves nothing on either mechanism, so it ledgers nothing.

    Its settlement writes no claim either: it moves no counter, so there is no
    spend a retried settle could record twice.
    """
    await _with_budget(async_db, tenancy)
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0, counts_toward_budget=False)

    assert handle.reservation_id is None
    assert await _rows(async_db, tenancy.user_id) == []

    await reconcile_reservation(async_db, handle, Decimal("0.5"))
    await reconcile_reservation(async_db, handle, Decimal("0.5"))

    assert await _rows(async_db, tenancy.user_id) == []
    async_db.expire_all()
    user = await async_db.get_one(User, tenancy.user_id)
    assert user.spend == Decimal(0)


@pytest.mark.asyncio
async def test_the_sweep_reclaims_across_users(async_db: AsyncSession) -> None:
    """The global sweep is what covers a user who never reserves again.

    ``reclaim_expired_for_user`` only fires when that user's next request
    reserves, so a user whose single request leaked would hold against their
    budget indefinitely.
    """
    first = await _build_tenancy(async_db, "sweep-one")
    second = await _build_tenancy(async_db, "sweep-two")
    for fixture in (first, second):
        await _with_budget(async_db, fixture)
        handle = await reserve_budget(async_db, fixture.user_id, 2.0)
        assert handle.reservation_id is not None
        row = await async_db.get_one(BudgetReservation, handle.reservation_id)
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()

    assert await ledger.sweep_expired(async_db, batch_size=10) == 2
    for fixture in (first, second):
        assert (await _user(async_db, fixture.user_id)).reserved == Decimal("0.000000")


@pytest.mark.asyncio
async def test_a_failed_settlement_leaves_the_row_reclaimable(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A settlement that fails mid-flight rolls the claim back with it.

    The claim and the writes it authorizes are one transaction precisely so this
    cannot happen: committing the claim first would leave the row terminal with
    its hold still held and its spend unrecorded, and no later sweep would look
    at that row again, which is strictly worse than the pre-ledger behavior.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    # Captured before the rollback below, which expires every ORM instance in the
    # session, so reading ``cap.id`` afterwards would be sync IO on an async session.
    cap_id = cap.id
    handle = await reserve_budget(async_db, tenancy.user_id, 3.0, scope=tenancy.scope())
    assert handle.reservation_id is not None

    # Fail the user-row UPDATE that lands after the claim, the way a transient
    # database error would.
    original = AsyncSession.execute
    calls = {"n": 0}

    async def failing_execute(self: AsyncSession, statement: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:  # claim, scoped settle, then the user row
            raise SQLAlchemyError("transient failure")
        return await original(self, statement, *args, **kwargs)

    with patch.object(AsyncSession, "execute", failing_execute), pytest.raises(SQLAlchemyError):
        await reconcile_reservation(async_db, handle, 1.0)
    await async_db.rollback()

    # The row is still claimable, so the sweep can still return the hold.
    assert await _status(async_db, handle.reservation_id) == RESERVATION_ACTIVE
    row = await async_db.get_one(BudgetReservation, handle.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()
    assert await ledger.sweep_expired(async_db, batch_size=10) == 1
    assert (await _user(async_db, tenancy.user_id)).reserved == Decimal("0.000000")
    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_an_orphan_scope_line_does_not_block_the_release(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A ceiling deleted mid-flight leaves a line the release skips.

    ``scoped_budget_id`` is deliberately FK-less for this: a delete must not have
    to cascade into live holds.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    handle = await reserve_budget(async_db, tenancy.user_id, 2.0, scope=tenancy.scope())
    await async_db.delete(await async_db.get_one(ScopedBudget, cap.id))
    await async_db.commit()

    await refund_reservation(async_db, handle)
    assert (await _user(async_db, tenancy.user_id)).reserved == Decimal("0.000000")


@pytest.mark.asyncio
@_GONE
async def test_a_failed_ledger_write_refuses_the_request_holding_nothing(
    async_db: AsyncSession, tenancy: Fixture, error: Exception
) -> None:
    """The per-user hold commits with its row, so a failed write takes the hold with it.

    The ceilings' holds were committed before it and are given back, so nothing is
    left held that no row could ever reclaim.
    """
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    # The failure rolls the session back, which expires everything loaded in it.
    cap_id, user_id, scope = cap.id, tenancy.user_id, tenancy.scope()

    with (
        patch.object(ledger, "record", side_effect=error),
        pytest.raises(type(error)),
    ):
        await reserve_budget(async_db, user_id, 2.0, scope=scope)

    user = await _user(async_db, user_id)
    assert (user.reserved, user.reserved_tokens, user.reserved_requests) == (Decimal(0), 0, 0)
    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(0.0)
    assert await _rows(async_db, user_id) == []


@pytest.mark.asyncio
@_GONE
async def test_a_failed_ledger_write_on_ceilings_alone_keeps_the_hold_unledgered(
    async_db: AsyncSession, tenancy: Fixture, error: Exception
) -> None:
    """With no per-user budget the ceilings' holds are already committed, so the request keeps them."""
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()

    with patch.object(ledger, "record", side_effect=error):
        handle = await reserve_budget(async_db, tenancy.user_id, 2.0, scope=tenancy.scope())

    assert handle.reservation_id is None
    _, reserved = await _counters(async_db, cap.id)
    assert reserved == pytest.approx(2.0)


@pytest.mark.asyncio
@_GONE
async def test_a_hold_whose_commit_fails_gives_the_ceilings_back(
    async_db: AsyncSession, tenancy: Fixture, error: Exception
) -> None:
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id, user_id, scope = cap.id, tenancy.user_id, tenancy.scope()
    real_commit, real_rollback = async_db.commit, async_db.rollback
    commits = 0

    async def hold_commit_fails() -> None:
        nonlocal commits
        commits += 1
        # The first commit is the ceiling's hold, the second the user's hold and its row.
        if commits == 2:
            await real_rollback()
            raise error
        await real_commit()

    with patch.object(async_db, "commit", side_effect=hold_commit_fails), pytest.raises(type(error)):
        await reserve_budget(async_db, user_id, 2.0, scope=scope)

    user = await _user(async_db, user_id)
    assert user.reserved == Decimal(0)
    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_user_holding_nothing_is_not_swept_for_leaks(async_db: AsyncSession, tenancy: Fixture) -> None:
    await _with_budget(async_db, tenancy)

    with patch.object(ledger, "reclaim_expired_for_user", wraps=ledger.reclaim_expired_for_user) as reclaim:
        await reserve_budget(async_db, tenancy.user_id, 1.0)

    reclaim.assert_not_called()


@pytest.mark.asyncio
async def test_a_leaked_hold_is_still_reclaimed_by_the_next_request(async_db: AsyncSession, tenancy: Fixture) -> None:
    await _with_budget(async_db, tenancy)
    leaked = await reserve_budget(async_db, tenancy.user_id, 3.0)
    assert leaked.reservation_id is not None
    row = await async_db.get_one(BudgetReservation, leaked.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()

    await reserve_budget(async_db, tenancy.user_id, 1.0)

    assert await _status(async_db, leaked.reservation_id) == RESERVATION_EXPIRED
    user = await _user(async_db, tenancy.user_id)
    assert user.reserved == Decimal("1.000000")


@pytest.mark.asyncio
async def test_a_hold_another_session_leaked_is_reclaimed_past_a_stale_identity_map(
    async_db: AsyncSession, postgres_url: str, tenancy: Fixture
) -> None:
    """The sweep is skipped for a user row holding nothing, so that row must be read fresh.

    This session loaded the user while it held nothing; the leaked hold was taken
    through another one, as a concurrent request's would be. Read from the
    identity map, the row still shows nothing held and the leak is never swept.
    """
    await _with_budget(async_db, tenancy)
    # Held for the whole test: the identity map is weak, and an unreferenced user
    # would be loaded afresh whether or not the read asks for it.
    loaded = await async_db.get_one(User, tenancy.user_id)
    assert loaded.reserved == Decimal(0)

    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as other:
            leaked = await reserve_budget(other, tenancy.user_id, 3.0)
            assert leaked.reservation_id is not None
            row = await other.get_one(BudgetReservation, leaked.reservation_id)
            row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
            await other.commit()
    finally:
        await engine.dispose()

    await reserve_budget(async_db, tenancy.user_id, 1.0)

    assert await _status(async_db, leaked.reservation_id) == RESERVATION_EXPIRED
    user = await _user(async_db, tenancy.user_id)
    assert user.reserved == Decimal("1.000000")


def _updated_tables(statements: list[str]) -> list[str]:
    tables = []
    for statement in statements:
        words = statement.split()
        if len(words) > 1 and words[0].upper() == "UPDATE" and words[1] in {"users", "scoped_budgets"}:
            tables.append(words[1])
    return tables


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["settle", "refund", "reclaim"])
async def test_every_ending_writes_the_user_before_the_ceiling(
    async_db: AsyncSession, tenancy: Fixture, ending: str
) -> None:
    """One lock order everywhere, so two endings can never deadlock on a user and a ceiling."""
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    handle = await reserve_budget(async_db, tenancy.user_id, 2.0, scope=tenancy.scope())
    if ending == "reclaim":
        assert handle.reservation_id is not None
        row = await async_db.get_one(BudgetReservation, handle.reservation_id)
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        await async_db.commit()

    statements: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        statements.append(statement)

    assert async_db.bind is not None
    sync_engine = async_db.bind.sync_engine
    event.listen(sync_engine, "before_cursor_execute", record)
    try:
        if ending == "settle":
            await reconcile_reservation(async_db, handle, 1.0)
        elif ending == "refund":
            await refund_reservation(async_db, handle)
        else:
            assert await ledger.reclaim_expired_for_user(async_db, tenancy.user_id) == 1
    finally:
        event.remove(sync_engine, "before_cursor_execute", record)

    assert _updated_tables(statements) == ["users", "scoped_budgets"]


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", [False, True])
async def test_a_commit_that_reports_failure_gives_the_ceilings_back_only_if_it_did_not_land(
    async_db: AsyncSession, tenancy: Fixture, landed: bool
) -> None:
    """A commit can land and still report failure. Landed, the sweep returns the ceilings
    through the ledger row, so they stay held; not landed, nothing ever would, so they
    are given back here."""
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id, user_id, scope = cap.id, tenancy.user_id, tenancy.scope()
    real_commit = async_db.commit
    commits = 0

    async def commit_failing_the_hold() -> None:
        nonlocal commits
        commits += 1
        # The first commit is the ceiling's own hold; the second is the user's hold with its row.
        if commits == 2:
            if landed:
                await real_commit()
            raise OperationalError("COMMIT", None, Exception("connection lost"))
        await real_commit()

    with (
        patch.object(async_db, "commit", side_effect=commit_failing_the_hold),
        pytest.raises(OperationalError),
    ):
        await reserve_budget(async_db, user_id, 2.0, scope=scope)

    _, reserved = await _counters(async_db, cap_id)
    rows = await _rows(async_db, user_id)
    assert len(rows) == 1
    if landed:
        assert reserved == pytest.approx(2.0)
        assert rows[0].status == RESERVATION_ACTIVE
    else:
        assert reserved == pytest.approx(0.0)
        assert rows[0].status == RESERVATION_RELEASED
        user = await _user(async_db, user_id)
        assert (user.reserved, user.reserved_requests) == (Decimal(0), 0)


@pytest.mark.asyncio
async def test_the_sweep_returns_what_a_move_took(async_db: AsyncSession, tenancy: Fixture) -> None:
    openai_cap = await _scoped(
        async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=5.0, provider_key_id="openai"
    )
    anthropic = await _scoped(
        async_db,
        scope_type="workspace",
        scope_id=str(tenancy.workspace_id),
        max_budget=5.0,
        provider_key_id="anthropic",
    )
    async_db.add_all([openai_cap, anthropic])
    await async_db.commit()
    handle = await reserve_budget(async_db, tenancy.user_id, 3.0, scope=tenancy.scope("openai"))
    await move(async_db, handle, "anthropic", cost=2.0)
    assert handle.reservation_id is not None
    row = await async_db.get_one(BudgetReservation, handle.reservation_id)
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()

    assert await ledger.sweep_expired(async_db, batch_size=10) == 1

    assert await _counters(async_db, openai_cap.id) == (0.0, 0.0)
    assert await _counters(async_db, anthropic.id) == (0.0, 0.0)


@pytest.mark.asyncio
async def test_a_top_up_that_first_holds_the_user_leg_marks_its_row(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A move writes the row of a request that held nothing, and the sweep must release what a top-up adds to it."""
    await _with_budget(async_db, tenancy, max_budget=None)
    anthropic = await _scoped(
        async_db,
        scope_type="workspace",
        scope_id=str(tenancy.workspace_id),
        max_budget=5.0,
        provider_key_id="anthropic",
    )
    async_db.add(anthropic)
    await async_db.commit()
    handle = await reserve_budget(async_db, tenancy.user_id, 0.0, model_is_free=True, scope=tenancy.scope("openai"))
    assert handle.reservation_id is None
    await move(async_db, handle, "anthropic", cost=2.0)
    assert handle.reservation_id is not None

    await increase_reservation(async_db, handle, estimate=2.0, tokens=100)

    row = await async_db.get_one(BudgetReservation, handle.reservation_id)
    await async_db.refresh(row)
    assert (row.user_reserved, row.estimate, row.token_estimate) == (True, Decimal(2), 100)


@pytest.mark.asyncio
async def test_a_tool_hold_whose_ledger_grow_fails_is_still_given_back_by_the_refund(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    """Both legs commit their growth before the row is grown, so a failed grow leaves them held."""
    await _with_budget(async_db, tenancy)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id, user_id = cap.id, tenancy.user_id
    handle = await reserve_budget(async_db, user_id, 1.0, scope=tenancy.scope())

    with (
        patch.object(ledger, "grow", side_effect=OperationalError("UPDATE", None, Exception("connection lost"))),
        pytest.raises(OperationalError),
    ):
        await hold_tool_call(async_db, handle, Decimal("0.5"), strategy="for_update")
    await async_db.rollback()

    await refund_reservation(async_db, handle)
    assert (await _user(async_db, user_id)).reserved == Decimal("0.000000")
    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_ledger_row_whose_commit_landed_but_failed_is_not_released_twice_by_the_sweep(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    """With no per-user budget the row commits on its own, after the ceiling's hold."""
    cap = await _scoped(async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id, user_id, scope = cap.id, tenancy.user_id, tenancy.scope()
    real_commit = async_db.commit
    commits = 0

    async def commit_landing_then_failing() -> None:
        nonlocal commits
        commits += 1
        await real_commit()
        # The first commit is the ceiling's hold; the second is the ledger row.
        if commits == 2:
            raise OperationalError("COMMIT", None, Exception("connection lost"))

    with patch.object(async_db, "commit", side_effect=commit_landing_then_failing):
        handle = await reserve_budget(async_db, user_id, 2.0, scope=scope)
    (row,) = await _rows(async_db, user_id)
    assert row.status == RESERVATION_ACTIVE

    await reconcile_reservation(async_db, handle, 1.0)
    later = await reserve_budget(async_db, user_id, 4.0, scope=scope)
    assert later.reservation_id is not None
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()
    await ledger.sweep_expired(async_db, batch_size=10)

    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(4.0)
    assert await _request_counters(async_db, cap_id) == (1, 1)


async def _reserve_with_lost_row_ack(
    db: AsyncSession, tenancy: Fixture, amount: float, *, lands: bool
) -> ReservationHandle:
    """The ledger row's commit reports failure, and so does the fence that would tell whether it landed."""
    real_commit, real_rollback = db.commit, db.rollback
    commits = 0

    async def row_commit_fails() -> None:
        nonlocal commits
        commits += 1
        # The first commit is the ceiling's hold; the second is the ledger row.
        if commits != 2:
            await real_commit()
            return
        await (real_commit() if lands else real_rollback())
        raise OperationalError("COMMIT", None, Exception("connection lost"))

    lost = OperationalError("INSERT", None, Exception("connection lost"))
    with patch.object(db, "commit", side_effect=row_commit_fails), patch.object(ledger, "recorded", side_effect=lost):
        return await reserve_budget(db, tenancy.user_id, amount, scope=tenancy.scope())


@pytest.mark.asyncio
async def test_a_refund_of_a_row_that_landed_unconfirmed_does_not_race_the_sweep_to_a_double_release(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    cap = await _scoped(async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id = cap.id
    handle = await _reserve_with_lost_row_ack(async_db, tenancy, 2.0, lands=True)
    (row,) = await _rows(async_db, tenancy.user_id)

    await refund_reservation(async_db, handle)
    other = await reserve_budget(async_db, tenancy.user_id, 4.0, scope=tenancy.scope())
    assert other.reservation_id is not None
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await async_db.commit()
    await ledger.sweep_expired(async_db, batch_size=10)

    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_a_row_that_never_landed_unconfirmed_still_settles_its_hold_and_spend(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    cap = await _scoped(async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id = cap.id
    handle = await _reserve_with_lost_row_ack(async_db, tenancy, 2.0, lands=False)

    await reconcile_reservation(async_db, handle, 1.0)

    spent, reserved = await _counters(async_db, cap_id)
    assert spent == pytest.approx(1.0)
    assert reserved == pytest.approx(0.0)


async def _reserve_with_lost_fence_ack(
    db: AsyncSession, tenancy: Fixture, amount: float, provider: str = "openai"
) -> ReservationHandle:
    """The ledger row's commit rolls back and reports failure; the fence proving it lands but reports failure too."""
    real_commit, real_rollback = db.commit, db.rollback
    commits = 0

    async def row_and_fence_commits_fail() -> None:
        nonlocal commits
        commits += 1
        # The first commit is the ceiling's hold, the second the ledger row, the third the fence.
        if commits == 2:
            await real_rollback()
            raise OperationalError("COMMIT", None, Exception("connection lost"))
        await real_commit()
        if commits == 3:
            raise OperationalError("COMMIT", None, Exception("connection lost"))

    with patch.object(db, "commit", side_effect=row_and_fence_commits_fail):
        handle = await reserve_budget(db, tenancy.user_id, amount, scope=tenancy.scope(provider))
    assert handle.row_unconfirmed
    return handle


@pytest.mark.asyncio
async def test_a_refund_after_a_fence_that_landed_unconfirmed_gives_the_hold_back(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    cap = await _scoped(async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id = cap.id
    handle = await _reserve_with_lost_fence_ack(async_db, tenancy, 2.0)

    await refund_reservation(async_db, handle)

    spent, reserved = await _counters(async_db, cap_id)
    assert spent == pytest.approx(0.0)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_settlement_after_a_fence_that_landed_unconfirmed_records_its_spend(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    cap = await _scoped(async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id = cap.id
    handle = await _reserve_with_lost_fence_ack(async_db, tenancy, 2.0)

    await reconcile_reservation(async_db, handle, 1.0)

    spent, reserved = await _counters(async_db, cap_id)
    assert spent == pytest.approx(1.0)
    assert reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_move_after_a_fence_that_landed_unconfirmed_settles_on_its_new_ceiling(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    openai_cap = await _scoped(
        async_db, scope_type="workspace", scope_id=str(tenancy.workspace_id), max_budget=5.0, provider_key_id="openai"
    )
    anthropic = await _scoped(
        async_db,
        scope_type="workspace",
        scope_id=str(tenancy.workspace_id),
        max_budget=5.0,
        provider_key_id="anthropic",
    )
    async_db.add_all([openai_cap, anthropic])
    await async_db.commit()
    openai_id, anthropic_id = openai_cap.id, anthropic.id
    handle = await _reserve_with_lost_fence_ack(async_db, tenancy, 3.0, "openai")

    await move(async_db, handle, "anthropic", cost=2.0)
    await reconcile_reservation(async_db, handle, 1.0)

    openai_spent, openai_reserved = await _counters(async_db, openai_id)
    assert openai_spent == pytest.approx(0.0)
    assert openai_reserved == pytest.approx(0.0)
    anthropic_spent, anthropic_reserved = await _counters(async_db, anthropic_id)
    assert anthropic_spent == pytest.approx(1.0)
    assert anthropic_reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_refused_tool_hold_whose_release_commit_lands_but_fails_is_not_released_again(
    async_db: AsyncSession, tenancy: Fixture
) -> None:
    """The per-user leg refuses the top-up after the ceiling took it, so the ceiling's growth is released."""
    await _with_budget(async_db, tenancy, max_budget=5.2)
    cap = await _scoped(async_db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=10.0)
    async_db.add(cap)
    await async_db.commit()
    cap_id = cap.id
    other = await reserve_budget(async_db, tenancy.user_id, 4.0, scope=tenancy.scope())
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0, scope=tenancy.scope())
    assert other.reservation_id is not None and handle.reservation_id is not None

    real_commit = async_db.commit
    released = False

    async def mark_release(*args: Any, **kwargs: Any) -> None:
        nonlocal released
        await scoped_release(*args, **kwargs)
        released = True

    async def release_commit_lands_then_fails() -> None:
        nonlocal released
        await real_commit()
        if released:
            released = False
            raise OperationalError("COMMIT", None, Exception("connection lost"))

    with (
        patch.object(_reservations, "release_scoped", side_effect=mark_release),
        patch.object(async_db, "commit", side_effect=release_commit_lands_then_fails),
        pytest.raises(OperationalError),
    ):
        await hold_tool_call(async_db, handle, Decimal("0.5"), strategy="for_update")
    await async_db.rollback()

    await refund_reservation(async_db, handle)
    _, reserved = await _counters(async_db, cap_id)
    assert reserved == pytest.approx(4.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["tool", "round"])
@pytest.mark.parametrize(
    "first",
    [OperationalError("UPDATE", None, Exception("connection lost")), ConnectionResetError()],
    ids=["wrapped", "bare"],
)
async def test_a_gate_still_answers_when_undoing_a_failed_hold_finds_the_database_refusing_connections(
    async_db: AsyncSession, tenancy: Fixture, monkeypatch: pytest.MonkeyPatch, gate: str, first: Exception
) -> None:
    """The second ceiling fails after the first grew, and what gives the first back cannot connect."""
    await _with_budget(async_db, tenancy)
    for scope_type, scope_id in (("workspace", tenancy.workspace_id), ("organization", tenancy.organization_id)):
        async_db.add(await _scoped(async_db, scope_type=scope_type, scope_id=str(scope_id), max_budget=10.0))
    await async_db.commit()
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0, scope=tenancy.scope())
    assert len(handle.scoped_budgets) == 2
    execute = async_db.execute
    holds = 0

    async def failing(statement: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal holds
        if "UPDATE scoped_budgets" in str(statement):
            holds += 1
            if holds == 2:
                raise first
            if holds > 2:
                raise ConnectionRefusedError
        return await execute(statement, *args, **kwargs)

    call = LabelCalls("web_fetch", "fetch", ("fetch",), 1, 1, Decimal(0), True)
    charges = ToolCharges(Decimal(0), [], {call.tool: Decimal("0.5")}, [], Decimal(0), {})
    monkeypatch.setattr(pipeline, "price_tool_calls", AsyncMock(return_value=charges))
    pricing = ModelPricing(model_key="openai:gpt-4", input_price_per_million=10, output_price_per_million=10)
    ctx: Any = SimpleNamespace(
        db=async_db,
        reservation=handle,
        organization_id=tenancy.organization_id,
        config=GatewayConfig(),
        tool_hold=Decimal(0),
        estimate_inputs=EstimateInputs(prompt_chars=40, max_output_tokens=10, default_output_tokens=10),
        serving=("openai", "gpt-4", False, "openai"),
        prices=SimpleNamespace(resolve=AsyncMock(return_value=ResolvedPricing(pricing, "deployment"))),
    )
    with patch.object(async_db, "execute", side_effect=failing):
        if gate == "tool":
            admitted = await pipeline.ReservationToolGate(ctx).admit(call)
        else:
            admitted = await pipeline.ReservationRoundGate(ctx).admit(400_000, 0)

    assert admitted is False
    assert holds >= 2


@pytest.fixture(params=["postgresql", "sqlite"])
def either_url(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    if request.param == "postgresql":
        request.getfixturevalue("clean_database")
        return str(request.getfixturevalue("postgres_url"))
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    database._run_migrations(url)
    return url


@pytest_asyncio.fixture
async def either_db(either_url: str) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(_to_async_url(either_url))
    if either_url.startswith("sqlite"):
        database._begin_sqlite_transactions(engine)

        @event.listens_for(engine.sync_engine, "connect")
        def _enforce_foreign_keys(connection: Any, _record: Any) -> None:
            connection.execute("PRAGMA foreign_keys=ON")

    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            yield session
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("own_budget", [False, True], ids=["ceiling-only", "own-budget"])
@pytest.mark.parametrize("landed", [False, True], ids=["lost", "landed"])
@pytest.mark.parametrize("first", ["settle", "refund"])
@pytest.mark.parametrize("then", ["settle", "refund"])
async def test_a_hold_is_ended_once_when_the_commit_ending_it_reports_failure(
    either_db: AsyncSession, own_budget: bool, landed: bool, first: str, then: str
) -> None:
    """With no budget of the user's own, a failed ledger write leaves the hold with no row."""
    db = either_db
    tenancy = await _build_tenancy(db, "once")
    user_id, scope = tenancy.user_id, tenancy.scope()
    if own_budget:
        await _with_budget(db, tenancy)
    cap = await _scoped(db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=100.0)
    db.add(cap)
    await db.commit()
    cap_id = cap.id
    # Another request's hold, which a second release would eat into.
    await reserve_budget(db, user_id, 5.0, scope=scope)
    if own_budget:
        handle = await reserve_budget(db, user_id, 2.0, scope=scope)
    else:
        with patch.object(ledger, "record", side_effect=ConnectionResetError("reset")):
            handle = await reserve_budget(db, user_id, 2.0, scope=scope)
    assert (handle.reservation_id is None) is not own_budget

    async def end(how: str) -> None:
        if how == "settle":
            await reconcile_reservation(db, handle, 1.0)
        else:
            await refund_reservation(db, handle)

    real_commit = db.commit

    async def failing() -> None:
        if landed:
            await real_commit()
        raise ConnectionResetError("reset")

    with patch.object(db, "commit", failing), pytest.raises(ConnectionResetError):
        await end(first)
    await db.rollback()
    await end(then)

    charged = (first == "settle" and landed) or (then == "settle" and not (first == "refund" and landed))
    spend = 1.0 if charged else 0.0
    user = await _user(db, user_id)
    assert (float(user.spend), float(user.reserved)) == (spend, 5.0 if own_budget else 0.0)
    assert await _counters(db, cap_id) == (spend, 5.0)


@pytest.mark.asyncio
async def test_a_move_that_finds_the_database_refusing_connections_is_not_blamed_on_the_provider(
    async_db: AsyncSession, tenancy: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    moving = SimpleNamespace(move_reservation=AsyncMock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(pipeline, "get_budget_service", lambda *_: moving)
    ctx: Any = SimpleNamespace(
        db=async_db,
        uow=None,
        reservation=object(),
        estimate_inputs=None,
        prices=SimpleNamespace(resolve=AsyncMock()),
    )
    attempt: Any = SimpleNamespace(instance="openai", model="gpt-4")

    with pytest.raises(HTTPException) as refused:
        await pipeline.move_reservation_for_attempt(ctx, attempt)

    assert refused.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", [False, True], ids=["confirmed", "landed"])
@pytest.mark.parametrize("how", ["settle", "refund"])
async def test_a_hold_with_no_row_is_ended_after_its_user_is_deleted(
    either_db: AsyncSession, how: str, landed: bool
) -> None:
    """No claim can be written without the user, and the ceiling outlives them."""
    db = either_db
    tenancy = await _build_tenancy(db, "gone")
    cap = await _scoped(db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=100.0)
    db.add(cap)
    await db.commit()
    cap_id = cap.id
    with patch.object(ledger, "record", side_effect=ConnectionResetError("reset")):
        await reserve_budget(db, tenancy.user_id, 5.0, scope=tenancy.scope())
        handle = await reserve_budget(db, tenancy.user_id, 2.0, scope=tenancy.scope())
    await db.execute(delete(APIKey).where(APIKey.user_id == tenancy.user_id))
    await db.execute(delete(User).where(User.user_id == tenancy.user_id))
    await db.commit()

    async def end() -> None:
        if how == "settle":
            await reconcile_reservation(db, handle, 1.0)
        else:
            await refund_reservation(db, handle)

    if landed:
        real_commit = db.commit

        async def failing() -> None:
            await real_commit()
            raise ConnectionResetError("reset")

        with patch.object(db, "commit", failing), pytest.raises(ConnectionResetError):
            await end()
        await db.rollback()
    await end()
    await end()

    assert await _counters(db, cap_id) == (1.0 if how == "settle" else 0.0, 5.0)


@pytest.mark.asyncio
async def test_a_lost_release_of_a_hold_with_no_row_is_tried_again(
    either_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = either_db
    tenancy = await _build_tenancy(db, "again")
    cap = await _scoped(db, scope_type="organization", scope_id=str(tenancy.organization_id), max_budget=100.0)
    db.add(cap)
    await db.commit()
    cap_id = cap.id
    with patch.object(ledger, "record", side_effect=ConnectionResetError("reset")):
        handle = await reserve_budget(db, tenancy.user_id, 2.0, scope=tenancy.scope())
    monkeypatch.setattr("gateway.api.routes._pipeline_settlement._hand_back_sponsorship", AsyncMock())
    ctx: Any = SimpleNamespace(
        db=db,
        reservation=handle,
        reservation_released=False,
        rate_limit_grant=None,
        tool_charge=Decimal(0),
        tool_charge_tokens=0,
    )

    with (
        patch.object(db, "commit", side_effect=ConnectionResetError("reset")),
        pytest.raises(ConnectionResetError),
    ):
        await pipeline.release_reservation(ctx)
    await db.rollback()
    await pipeline.release_reservation(ctx)

    assert await _counters(db, cap_id) == (0.0, 0.0)
