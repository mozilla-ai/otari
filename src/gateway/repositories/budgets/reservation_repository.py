from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Never

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.budgets import (
    RESERVATION_ACTIVE,
    RESERVATION_EXPIRED,
    RESERVATION_RELEASED,
    RESERVATION_SETTLED,
    BudgetReservation,
    BudgetReservationScope,
    ReservationStatus,
)
from gateway.repositories.base_repository import BaseRepository

ZERO = Decimal(0)

# Matched by equality: ``status != ACTIVE`` cannot use the leading column of
# ``ix_budget_reservations_status_expires_at``.
_TERMINAL_STATUSES = (RESERVATION_SETTLED, RESERVATION_RELEASED, RESERVATION_EXPIRED)


@dataclass(frozen=True)
class HeldAmounts:
    amount: Decimal
    tokens: int
    requests: int


@dataclass(frozen=True)
class ReservationLine:
    scoped_budget_id: str
    held: HeldAmounts


class ReservationRepository(BaseRepository[BudgetReservation, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, BudgetReservation)

    async def add(
        self,
        reservation_id: str,
        *,
        user_id: str,
        user_reserved: bool,
        user_held: HeldAmounts,
        ceiling_held: HeldAmounts,
        scoped_budget_ids: Sequence[str],
        expires_at: datetime,
    ) -> None:
        self.db.add(
            BudgetReservation(
                id=reservation_id,
                user_id=user_id,
                estimate=user_held.amount,
                token_estimate=user_held.tokens,
                request_estimate=user_held.requests,
                user_reserved=user_reserved,
                status=RESERVATION_ACTIVE,
                expires_at=expires_at,
            )
        )
        for scoped_budget_id in scoped_budget_ids:
            self.db.add(
                BudgetReservationScope(
                    reservation_id=reservation_id,
                    scoped_budget_id=scoped_budget_id,
                    amount=ceiling_held.amount,
                    token_amount=ceiling_held.tokens,
                    request_amount=ceiling_held.requests,
                )
            )
        await self.db.flush()

    async def add_claim(self, reservation_id: str, *, user_id: str, expires_at: datetime) -> bool:
        """The savepoint makes False an answer: a duplicate key from another settlement's claim
        would otherwise kill the caller's transaction.
        """
        try:
            async with self.db.begin_nested():
                await self.add(
                    reservation_id,
                    user_id=user_id,
                    user_reserved=False,
                    user_held=HeldAmounts(amount=ZERO, tokens=0, requests=0),
                    ceiling_held=HeldAmounts(amount=ZERO, tokens=0, requests=0),
                    scoped_budget_ids=(),
                    expires_at=expires_at,
                )
        except IntegrityError:
            return False
        return True

    async def status(self, reservation_id: str) -> str | None:
        result = await self.db.execute(select(BudgetReservation.status).where(BudgetReservation.id == reservation_id))
        return result.scalar_one_or_none()

    async def add_released(self, reservation_id: str, *, user_id: str) -> None:
        self.db.add(
            BudgetReservation(
                id=reservation_id,
                user_id=user_id,
                status=RESERVATION_RELEASED,
                expires_at=datetime.now(UTC),
            )
        )
        await self.db.flush()

    async def add_released_unless_exists(self, reservation_id: str, *, user_id: str) -> bool:
        """The insert waits for a transaction inserting the same ID, so the answer reflects that
        transaction's outcome.
        """
        try:
            async with self.db.begin_nested():
                self.db.add(
                    BudgetReservation(
                        id=reservation_id,
                        user_id=user_id,
                        status=RESERVATION_RELEASED,
                        expires_at=datetime.now(UTC),
                    )
                )
                await self.db.flush()
        except IntegrityError:
            return False
        return True

    async def fence_unless_landed(self, reservation_id: str, *, user_id: str) -> bool:
        """True when the row a commit reported failing landed. A fence is inserted released with no
        hold, while a recorded row is inserted active and always holds the user or a line, so a
        fence an earlier confirmation committed is never taken for the recorded row.
        """
        if await self.add_released_unless_exists(reservation_id, user_id=user_id):
            return False
        row = await self.db.execute(
            select(BudgetReservation.status, BudgetReservation.user_reserved).where(
                BudgetReservation.id == reservation_id
            )
        )
        found = row.one_or_none()
        if found is None or found.status != RESERVATION_RELEASED or found.user_reserved:
            return True
        lines = await self.db.execute(
            select(BudgetReservationScope.scoped_budget_id)
            .where(BudgetReservationScope.reservation_id == reservation_id)
            .limit(1)
        )
        return lines.scalar_one_or_none() is not None

    async def delete_by_ids(self, reservation_ids: Sequence[str]) -> None:
        await self.db.execute(
            delete(BudgetReservation)
            .where(BudgetReservation.id.in_(list(reservation_ids)))
            .execution_options(synchronize_session=False)
        )

    async def grow(
        self,
        reservation_id: str,
        *,
        user_delta: Decimal,
        user_grew: bool,
        scoped_delta: Decimal,
        token_delta: int,
        scoped_token_delta: int,
    ) -> bool:
        values: dict[str, object] = {
            "estimate": BudgetReservation.estimate + user_delta,
            "token_estimate": BudgetReservation.token_estimate + token_delta,
        }
        if user_grew:
            values["user_reserved"] = True
        result = await self.db.execute(
            update(BudgetReservation)
            .where(
                BudgetReservation.id == reservation_id,
                BudgetReservation.status == RESERVATION_ACTIVE,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        if not getattr(result, "rowcount", 0):
            return False
        if scoped_delta > 0 or scoped_token_delta > 0:
            await self.db.execute(
                update(BudgetReservationScope)
                .where(BudgetReservationScope.reservation_id == reservation_id)
                .values(
                    amount=BudgetReservationScope.amount + scoped_delta,
                    token_amount=BudgetReservationScope.token_amount + scoped_token_delta,
                )
                .execution_options(synchronize_session=False)
            )
        return True

    async def list_expired(self, *, limit: int, user_id: str | None = None) -> list[BudgetReservation]:
        query = select(BudgetReservation).where(
            BudgetReservation.status == RESERVATION_ACTIVE,
            BudgetReservation.expires_at < datetime.now(UTC),
        )
        if user_id is not None:
            query = query.where(BudgetReservation.user_id == user_id)
        result = await self.db.execute(query.order_by(BudgetReservation.expires_at).limit(limit))
        return list(result.scalars().all())

    async def list_lines(self, reservation_id: str) -> list[ReservationLine]:
        result = await self.db.execute(
            select(
                BudgetReservationScope.scoped_budget_id,
                BudgetReservationScope.amount,
                BudgetReservationScope.token_amount,
                BudgetReservationScope.request_amount,
            ).where(BudgetReservationScope.reservation_id == reservation_id)
        )
        return [
            ReservationLine(scoped_budget_id, HeldAmounts(amount=amount, tokens=tokens, requests=requests))
            for scoped_budget_id, amount, tokens, requests in result.all()
        ]

    async def list_terminal_ids(self, *, expired_before: datetime, limit: int) -> list[str]:
        result = await self.db.execute(
            select(BudgetReservation.id)
            .where(
                BudgetReservation.status.in_(_TERMINAL_STATUSES),
                BudgetReservation.expires_at < expired_before,
            )
            .limit(limit)
        )
        return list(result.scalars().all())

    async def lock_active(self, reservation_id: str) -> bool:
        """The lock waits for a transaction holding the row, so the answer reflects that
        transaction's outcome.
        """
        result = await self.db.execute(
            select(BudgetReservation.id)
            .where(BudgetReservation.id == reservation_id, BudgetReservation.status == RESERVATION_ACTIVE)
            .with_for_update()
        )
        return result.scalar_one_or_none() is not None

    async def move_lines(
        self, reservation_id: str, *, dropped: Sequence[str], added: Sequence[str], held: HeldAmounts
    ) -> None:
        if dropped:
            await self.db.execute(
                delete(BudgetReservationScope)
                .where(
                    BudgetReservationScope.reservation_id == reservation_id,
                    BudgetReservationScope.scoped_budget_id.in_(list(dropped)),
                )
                .execution_options(synchronize_session=False)
            )
        await self.db.execute(
            update(BudgetReservationScope)
            .where(BudgetReservationScope.reservation_id == reservation_id)
            .values(amount=held.amount, token_amount=held.tokens, request_amount=held.requests)
            .execution_options(synchronize_session=False)
        )
        for scoped_budget_id in added:
            self.db.add(
                BudgetReservationScope(
                    reservation_id=reservation_id,
                    scoped_budget_id=scoped_budget_id,
                    amount=held.amount,
                    token_amount=held.tokens,
                    request_amount=held.requests,
                )
            )
        await self.db.flush()

    async def try_settle_reclaimed(self, reservation_id: str) -> bool:
        return await self._transition(reservation_id, RESERVATION_EXPIRED, RESERVATION_SETTLED)

    async def try_terminate(self, reservation_id: str, status: ReservationStatus) -> bool:
        return await self._transition(reservation_id, RESERVATION_ACTIVE, status)

    async def _transition(self, reservation_id: str, current: ReservationStatus, new: ReservationStatus) -> bool:
        result = await self.db.execute(
            update(BudgetReservation)
            .where(BudgetReservation.id == reservation_id, BudgetReservation.status == current)
            .values(status=new)
            .execution_options(synchronize_session=False)
        )
        return bool(getattr(result, "rowcount", 0))
