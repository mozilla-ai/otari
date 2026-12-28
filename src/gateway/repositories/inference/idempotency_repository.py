from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import delete, func, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import IdempotencyRecord, IdempotencyState
from gateway.models.users import User
from gateway.repositories.base_repository import BaseRepository


class IdempotencyRepository(BaseRepository[IdempotencyRecord, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, IdempotencyRecord)

    async def get_database_time(self) -> datetime:
        """Read when asked, not when the transaction began; SQLite serves one host, so its own clock
        is that clock.
        """
        if dialect_name(self.db) != "postgresql":
            return datetime.now(UTC)
        return cast("datetime", (await self.db.execute(select(func.clock_timestamp()))).scalar_one())

    async def get_caller(self, user_id: str) -> User | None:
        result = await self.db.execute(select(User).where(User.user_id == user_id, User.deleted_at.is_(None)))
        return result.scalar_one_or_none()

    async def insert_claim(self, values: dict[str, Any]) -> bool:
        """ON CONFLICT DO NOTHING rather than catching the unique violation, so losing the race
        leaves the transaction usable.
        """
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        statement = (
            insert(IdempotencyRecord)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[IdempotencyRecord.scope, IdempotencyRecord.idempotency_key])
        )
        result = cast("CursorResult[Any]", await self.db.execute(statement))
        await self.db.flush()
        return bool(result.rowcount)

    async def find(self, scope: str, idempotency_key: str) -> IdempotencyRecord | None:
        """Read fresh rather than from the session's identity map."""
        result = await self.db.execute(
            select(IdempotencyRecord)
            .where(IdempotencyRecord.scope == scope, IdempotencyRecord.idempotency_key == idempotency_key)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def take_over(self, seen: IdempotencyRecord, *, now: datetime, values: dict[str, Any]) -> bool:
        """The row the caller read is not evaluated in the session, which SQLite cannot do for a
        stored naive lease against an aware now.
        """
        unchanged = [
            IdempotencyRecord.scope == seen.scope,
            IdempotencyRecord.idempotency_key == seen.idempotency_key,
            IdempotencyRecord.claim_token == seen.claim_token,
            IdempotencyRecord.state == seen.state,
        ]
        if seen.state == IdempotencyState.IN_PROGRESS:
            unchanged.append(IdempotencyRecord.locked_until <= now)
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(IdempotencyRecord)
                .where(*unchanged)
                .values(**values)
                .execution_options(synchronize_session=False)
            ),
        )
        await self.db.flush()
        return bool(result.rowcount)

    async def extend_lease(self, scope: str, idempotency_key: str, *, claim_token: str, locked_until: datetime) -> bool:
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(IdempotencyRecord)
                .where(
                    IdempotencyRecord.scope == scope,
                    IdempotencyRecord.idempotency_key == idempotency_key,
                    IdempotencyRecord.claim_token == claim_token,
                    IdempotencyRecord.state == IdempotencyState.IN_PROGRESS,
                )
                .values(locked_until=locked_until)
            ),
        )
        await self.db.flush()
        return bool(result.rowcount)

    async def complete(
        self,
        scope: str,
        idempotency_key: str,
        *,
        claim_token: str,
        status_code: int,
        response_body: str,
        response_headers: dict[str, str],
        expires_at: datetime,
    ) -> bool:
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(IdempotencyRecord)
                .where(
                    IdempotencyRecord.scope == scope,
                    IdempotencyRecord.idempotency_key == idempotency_key,
                    IdempotencyRecord.claim_token == claim_token,
                    IdempotencyRecord.state == IdempotencyState.IN_PROGRESS,
                )
                .values(
                    state=IdempotencyState.COMPLETED,
                    status_code=status_code,
                    response_body=response_body,
                    response_headers=response_headers,
                    expires_at=expires_at,
                )
            ),
        )
        await self.db.flush()
        return bool(result.rowcount)

    async def release(self, scope: str, idempotency_key: str, *, claim_token: str) -> None:
        await self.db.execute(
            delete(IdempotencyRecord).where(
                IdempotencyRecord.scope == scope,
                IdempotencyRecord.idempotency_key == idempotency_key,
                IdempotencyRecord.claim_token == claim_token,
                IdempotencyRecord.state == IdempotencyState.IN_PROGRESS,
            )
        )
        await self.db.flush()

    async def delete_expired(self, now: datetime, *, limit: int) -> int:
        """Rows another sweep holds are skipped, so gateways sweeping at once delete different rows."""
        expired = (
            select(IdempotencyRecord.scope, IdempotencyRecord.idempotency_key)
            .where(
                IdempotencyRecord.expires_at <= now,
                or_(
                    IdempotencyRecord.state == IdempotencyState.COMPLETED,
                    IdempotencyRecord.locked_until <= now,
                ),
            )
            .order_by(IdempotencyRecord.expires_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                delete(IdempotencyRecord).where(
                    tuple_(IdempotencyRecord.scope, IdempotencyRecord.idempotency_key).in_(expired)
                )
            ),
        )
        await self.db.flush()
        return result.rowcount
