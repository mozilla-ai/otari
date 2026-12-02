import uuid
from collections.abc import Collection
from datetime import UTC, datetime
from typing import Never

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import DashboardSession
from gateway.repositories.base_repository import BaseRepository

_DELETE_CHUNK = 1000


class DashboardSessionRepository(BaseRepository[DashboardSession, Never, Never]):
    """Stage dashboard session rows."""

    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, DashboardSession)

    async def prune_expired(self, now: datetime) -> None:
        """Stage the deletion of every session that expired before ``now``."""
        await self.db.execute(delete(DashboardSession).where(DashboardSession.expires_at < now))

    async def delete_for_user(self, user_id: uuid.UUID) -> None:
        """Stage the deletion of every session one account holds."""
        await self.db.execute(delete(DashboardSession).where(DashboardSession.user_id == user_id))

    async def delete_for_users(self, user_ids: Collection[uuid.UUID]) -> None:
        """Stage the deletion of every session the accounts in ``user_ids`` hold.

        Chunked, so a domain matching many accounts stays under the driver's bind-parameter limit.
        """
        ids = list(user_ids)
        for start in range(0, len(ids), _DELETE_CHUNK):
            chunk = ids[start : start + _DELETE_CHUNK]
            await self.db.execute(delete(DashboardSession).where(col(DashboardSession.user_id).in_(chunk)))

    async def add(self, *, token_hash: str, user_id: uuid.UUID, created_at: datetime, expires_at: datetime) -> None:
        """Stage a session for an account."""
        self.db.add(
            DashboardSession(token_hash=token_hash, user_id=user_id, created_at=created_at, expires_at=expires_at)
        )

    async def delete_for_user_except(self, user_id: uuid.UUID, *, keep_token_hash: str | None) -> None:
        """Stage the deletion of every session one account holds but ``keep_token_hash``.

        ``None`` keeps nothing, which is what a caller authenticated by a header credential passes.
        """
        statement = delete(DashboardSession).where(col(DashboardSession.user_id) == user_id)
        if keep_token_hash is not None:
            statement = statement.where(col(DashboardSession.token_hash) != keep_token_hash)
        await self.db.execute(statement)

    async def last_proved_at(self, token_hash: str, user_id: uuid.UUID, now: datetime) -> datetime | None:
        """When the holder of this live session last proved who they are, or None.

        That is the later of the sign-in that minted it and its last re-authentication. None where
        the account holds no such session or it has expired, which a caller treats the same as a
        proof that is too old.
        """
        row = (
            await self.db.execute(
                select(
                    DashboardSession.created_at,
                    DashboardSession.reauthenticated_at,
                    DashboardSession.expires_at,
                ).where(
                    col(DashboardSession.token_hash) == token_hash,
                    col(DashboardSession.user_id) == user_id,
                )
            )
        ).first()
        if row is None:
            return None
        created_at, reauthenticated_at, expires_at = (_as_utc(row[0]), row[1], _as_utc(row[2]))
        if expires_at <= now:
            return None
        if reauthenticated_at is None:
            return created_at
        return max(created_at, _as_utc(reauthenticated_at))

    async def record_reauthentication(self, token_hash: str, user_id: uuid.UUID, now: datetime) -> bool:
        """Stage ``now`` as this session's latest proof of who holds it.

        Returns False, staging nothing, where the account holds no such session.
        """
        session = (
            await self.db.execute(
                select(DashboardSession).where(
                    col(DashboardSession.token_hash) == token_hash,
                    col(DashboardSession.user_id) == user_id,
                )
            )
        ).scalar_one_or_none()
        if session is None:
            return False
        session.reauthenticated_at = now
        self.db.add(session)
        return True

    async def is_live(self, token_hash: str, user_id: uuid.UUID, now: datetime) -> bool:
        """Whether the account still holds this session and it has not expired.

        Asked inside a transaction that is about to act on a session's authority, so that a
        cleanup which ends an account's sessions (a block, a proof, deactivation) cannot commit
        between the request that authenticated and the write that request makes.
        """
        expires_at = (
            await self.db.execute(
                select(DashboardSession.expires_at).where(
                    col(DashboardSession.token_hash) == token_hash,
                    col(DashboardSession.user_id) == user_id,
                )
            )
        ).scalar_one_or_none()
        if expires_at is None:
            return False
        return _as_utc(expires_at) > now


def _as_utc(value: datetime) -> datetime:
    """A stored timestamp as UTC. SQLite hands one back naive, and it was written as UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
