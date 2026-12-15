"""Data access for each workspace's vector database connection. Flushes, never commits."""

import uuid
from collections.abc import Collection
from datetime import datetime
from typing import Any, Never

from sqlalchemy import delete, false, select, update
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorDatabaseConnection
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_file_repository import FOREIGN_KEY_VIOLATION, UNIQUE_VIOLATION


class ConnectionAlreadyStored(Exception):
    """Another writer stored the workspace's connection first; raised so the service needs no database import."""


class WorkspaceGone(Exception):
    """The workspace was deleted between its read and this write."""


class VectorDatabaseConnectionRepository(BaseRepository[VectorDatabaseConnection, Never, Never]):
    """Repository for ``vector_database_connections`` rows."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorDatabaseConnection)

    async def for_workspace(self, workspace_id: uuid.UUID) -> VectorDatabaseConnection | None:
        """The workspace's connection, or None."""
        result = await self.db.execute(
            select(VectorDatabaseConnection).where(VectorDatabaseConnection.workspace_id == workspace_id)
        )
        return result.scalar_one_or_none()

    async def for_workspace_locked(self, workspace_id: uuid.UUID) -> VectorDatabaseConnection | None:
        """The workspace's connection read fresh, or None, and a hold until the transaction ends.

        The hold is what keeps a change to the connection, a store recorded on
        it and a test's result from deciding on the same state at once. On
        PostgreSQL it is the row's own lock. SQLite has no row locks, so a write
        that matches no row takes the engine's one write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorDatabaseConnection).where(false()))
        result = await self.db.execute(
            select(VectorDatabaseConnection)
            .where(VectorDatabaseConnection.workspace_id == workspace_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def in_workspace(self, connection_id: uuid.UUID, workspace_id: uuid.UUID) -> VectorDatabaseConnection | None:
        """A connection by id, only when it belongs to ``workspace_id``."""
        result = await self.db.execute(
            select(VectorDatabaseConnection).where(
                VectorDatabaseConnection.id == connection_id,
                VectorDatabaseConnection.workspace_id == workspace_id,
            )
        )
        return result.scalar_one_or_none()

    async def add(self, *, workspace_id: uuid.UUID, **values: Any) -> VectorDatabaseConnection:
        """Stage the workspace's connection.

        Raises:
            ConnectionAlreadyStored: the workspace has one already.
            WorkspaceGone: the workspace was deleted meanwhile.
        """
        row = VectorDatabaseConnection(workspace_id=workspace_id, **values)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, _ = database_refusal(exc)
            if code in UNIQUE_VIOLATION:
                raise ConnectionAlreadyStored from exc
            if code in FOREIGN_KEY_VIOLATION:
                raise WorkspaceGone from exc
            raise
        await self.db.refresh(row)
        return row

    async def change(self, row: VectorDatabaseConnection, values: dict[str, Any]) -> VectorDatabaseConnection:
        """Stage new values on the connection and read it back."""
        return await self.update(row, values)

    async def record_probe(
        self,
        row: VectorDatabaseConnection,
        *,
        at: datetime,
        ok: bool,
        error: str | None,
        capabilities: list[str] | None,
    ) -> VectorDatabaseConnection:
        """Stage what a connection test found."""
        return await self.change(
            row,
            {"last_probe_at": at, "last_probe_ok": ok, "last_probe_error": error, "capabilities": capabilities},
        )

    async def remove(self, row: VectorDatabaseConnection) -> None:
        """Stage the connection's deletion."""
        await self.delete(row)

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        """Stage clearing the key, its suffix and the last test of these workspaces' connections, keeping each row.

        The connection stays, as the stores recorded on it do; whoever manages
        the workspace next can send a key again.
        """
        if not workspace_ids:
            return
        await self.db.execute(
            update(VectorDatabaseConnection)
            .where(VectorDatabaseConnection.workspace_id.in_(list(workspace_ids)))
            .values(
                encrypted_api_key=None,
                last4=None,
                last_probe_at=None,
                last_probe_ok=None,
                last_probe_error=None,
                capabilities=None,
                revision=VectorDatabaseConnection.revision + 1,
            )
            .execution_options(synchronize_session=False)
        )
