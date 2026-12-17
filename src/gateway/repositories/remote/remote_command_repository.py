from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Never

from sqlalchemy import delete, false, func, or_, select, update

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.remote import RemoteCommand, RemoteCommandStatus, RunnerCommandKind
from gateway.repositories.base_repository import BaseRepository


class RemoteCommandRepository(BaseRepository[RemoteCommand, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, RemoteCommand)

    async def get_in_session(self, session_id: str, command_id: str) -> RemoteCommand | None:
        result = await self.db.execute(
            select(RemoteCommand).where(RemoteCommand.session_id == session_id, RemoteCommand.command_id == command_id)
        )
        return result.scalar_one_or_none()

    async def add(
        self,
        *,
        session_id: str,
        command_id: str,
        kind: RunnerCommandKind,
        sealed_text: bytes | None,
        now: datetime,
        approval_id: str | None = None,
        mode: str | None = None,
    ) -> RemoteCommand:
        """The caller holds the session's row lock, so two commands cannot take one ordinal."""
        last = await self.db.scalar(
            select(func.max(RemoteCommand.ordinal)).where(RemoteCommand.session_id == session_id)
        )
        command = RemoteCommand(
            session_id=session_id,
            command_id=command_id,
            ordinal=(last or 0) + 1,
            kind=kind,
            status=RemoteCommandStatus.QUEUED,
            sealed_text=sealed_text,
            approval_id=approval_id,
            mode=mode,
            created_at=now,
        )
        self.db.add(command)
        await self.db.flush()
        return command

    async def has_pending_message(self, session_id: str, *, claimed_since: datetime) -> bool:
        """A message the runner claimed before ``claimed_since`` and never answered no longer counts."""
        found = await self.db.scalar(
            select(RemoteCommand.command_id)
            .where(
                RemoteCommand.session_id == session_id,
                RemoteCommand.kind == RunnerCommandKind.MESSAGE,
                or_(
                    RemoteCommand.status == RemoteCommandStatus.QUEUED,
                    (RemoteCommand.status == RemoteCommandStatus.CLAIMED) & (RemoteCommand.claimed_at >= claimed_since),
                ),
            )
            .limit(1)
        )
        return found is not None

    async def has_queued(self, session_id: str, kind: RunnerCommandKind) -> bool:
        found = await self.db.scalar(
            select(RemoteCommand.command_id)
            .where(
                RemoteCommand.session_id == session_id,
                RemoteCommand.kind == kind,
                RemoteCommand.status == RemoteCommandStatus.QUEUED,
            )
            .limit(1)
        )
        return found is not None

    async def fail_unfinished(self, session_id: str, *, error: str, now: datetime) -> None:
        """Fails the session's queued and claimed commands, all but a close."""
        await self.db.execute(
            update(RemoteCommand)
            .where(
                RemoteCommand.session_id == session_id,
                RemoteCommand.status.in_([RemoteCommandStatus.QUEUED, RemoteCommandStatus.CLAIMED]),
                RemoteCommand.kind != RunnerCommandKind.CLOSE,
            )
            .values(status=RemoteCommandStatus.FAILED, error=error, finished_at=now)
        )

    async def claim_queued(self, session_ids: Collection[str], *, now: datetime, limit: int) -> Sequence[RemoteCommand]:
        """Two polls at once never claim the same command."""
        if not session_ids:
            return []
        if dialect_name(self.db) != "postgresql":
            # SQLite has no row lock: a write takes its database lock before the read below.
            await self.db.execute(delete(RemoteCommand).where(false()))
        result = await self.db.execute(
            select(RemoteCommand)
            .where(RemoteCommand.session_id.in_(list(session_ids)), RemoteCommand.status == RemoteCommandStatus.QUEUED)
            .order_by(RemoteCommand.session_id, RemoteCommand.ordinal)
            .limit(limit)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        commands = result.scalars().all()
        for command in commands:
            command.status = RemoteCommandStatus.CLAIMED
            command.claimed_at = now
        await self.db.flush()
        return commands
