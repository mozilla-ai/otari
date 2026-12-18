import uuid
from datetime import datetime
from typing import Never

from sqlalchemy import delete, false, select

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.remote import RemoteSession, RemoteSessionState
from gateway.repositories.base_repository import BaseRepository


class RemoteSessionRepository(BaseRepository[RemoteSession, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, RemoteSession)

    async def add(
        self,
        *,
        session_id: str,
        user_id: str,
        workspace_id: uuid.UUID,
        runner_id: str,
        project_id: str,
        agent: str,
        model: str | None,
        mode: str,
        content_key_wrapper: str,
        content_key_wrapped: bytes,
        now: datetime,
    ) -> RemoteSession:
        session = RemoteSession(
            id=session_id,
            user_id=user_id,
            workspace_id=workspace_id,
            runner_id=runner_id,
            project_id=project_id,
            agent=agent,
            model=model,
            mode=mode,
            state=RemoteSessionState.CREATED,
            content_key_wrapper=content_key_wrapper,
            content_key_wrapped=content_key_wrapped,
            created_at=now,
            updated_at=now,
        )
        self.db.add(session)
        await self.db.flush()
        return session

    async def get_owned(self, session_id: str, user_id: str) -> RemoteSession | None:
        result = await self.db.execute(
            select(RemoteSession).where(RemoteSession.id == session_id, RemoteSession.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def lock_owned(self, session_id: str, user_id: str) -> RemoteSession | None:
        """Held until the Unit of Work ends, so two appends to one session take turns."""
        if dialect_name(self.db) != "postgresql":
            # SQLite has no row lock: a write takes its database lock before the read below.
            await self.db.execute(delete(RemoteSession).where(false()))
        result = await self.db.execute(
            select(RemoteSession)
            .where(RemoteSession.id == session_id, RemoteSession.user_id == user_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def list_owned(self, user_id: str, *, limit: int) -> list[RemoteSession]:
        result = await self.db.execute(
            select(RemoteSession)
            .where(RemoteSession.user_id == user_id)
            .order_by(RemoteSession.updated_at.desc(), RemoteSession.id)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def open_ids_on_runner(self, runner_id: str) -> list[str]:
        result = await self.db.execute(
            select(RemoteSession.id).where(
                RemoteSession.runner_id == runner_id, RemoteSession.state != RemoteSessionState.CLOSED
            )
        )
        return list(result.scalars().all())

    async def open_on_runner(self, runner_id: str) -> list[RemoteSession]:
        """The runner's sessions that have neither failed nor closed."""
        result = await self.db.execute(
            select(RemoteSession).where(
                RemoteSession.runner_id == runner_id,
                RemoteSession.state.not_in([RemoteSessionState.FAILED, RemoteSessionState.CLOSED]),
            )
        )
        return list(result.scalars().all())

    async def in_turn(self) -> list[tuple[str, str, str]]:
        """(session id, owner, runner id) of each session in the middle of a turn."""
        result = await self.db.execute(
            select(RemoteSession.id, RemoteSession.user_id, RemoteSession.runner_id).where(
                RemoteSession.state.in_([RemoteSessionState.RUNNING, RemoteSessionState.WAITING_APPROVAL])
            )
        )
        return [(session_id, user_id, runner_id) for session_id, user_id, runner_id in result.all()]

    async def delete_idle_since(self, cutoff: datetime) -> int:
        result = await self.db.execute(delete(RemoteSession).where(RemoteSession.updated_at < cutoff))
        return int(getattr(result, "rowcount", 0) or 0)
