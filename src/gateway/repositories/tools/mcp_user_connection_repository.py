import uuid
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, case, delete, event, func, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, SessionTransaction

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import McpSharedConnection, McpUserConnection
from gateway.repositories.base_repository import BaseRepository

REVOCABLE_PAGE = 500
_MOVE_BATCH = 1000


class McpUserConnectionRepository(BaseRepository[McpUserConnection, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, McpUserConnection)

    async def find(self, server_id: uuid.UUID, user_id: str, *, lock: bool = False) -> McpUserConnection | None:
        """Read as committed, not as this session loaded it, so a caller that waited on another's
        refresh sees the tokens it stored.
        """
        query = (
            select(McpUserConnection)
            .where(McpUserConnection.server_id == server_id, McpUserConnection.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        if lock:
            query = query.with_for_update()
        return (await self.db.execute(query)).scalar_one_or_none()

    async def connected_server_ids(self, user_id: str, server_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        if not server_ids:
            return set()
        rows = await self.db.execute(
            select(McpUserConnection.server_id).where(
                McpUserConnection.user_id == user_id, McpUserConnection.server_id.in_(list(server_ids))
            )
        )
        return set(rows.scalars().all())

    async def for_user(
        self, user_id: str, server_ids: Collection[uuid.UUID], *, skip: int, limit: int
    ) -> list[McpUserConnection]:
        if not server_ids:
            return []
        rows = await self.db.execute(
            select(McpUserConnection)
            .where(McpUserConnection.user_id == user_id, McpUserConnection.server_id.in_(list(server_ids)))
            .order_by(McpUserConnection.created_at, McpUserConnection.id)
            .offset(skip)
            .limit(limit)
        )
        return list(rows.scalars().all())

    async def count_for_user(self, user_id: str, server_ids: Collection[uuid.UUID]) -> int:
        if not server_ids:
            return 0
        counted = (
            select(func.count())
            .select_from(McpUserConnection)
            .where(McpUserConnection.user_id == user_id, McpUserConnection.server_id.in_(list(server_ids)))
        )
        return (await self.db.execute(counted)).scalar_one()

    async def for_server(
        self, server_id: uuid.UUID, *, skip: int, limit: int, first_user_id: str | None = None
    ) -> list[McpUserConnection]:
        rows = await self.db.execute(
            select(McpUserConnection)
            .where(McpUserConnection.server_id == server_id)
            .order_by(
                case((McpUserConnection.user_id == first_user_id, 0), else_=1),
                McpUserConnection.created_at,
                McpUserConnection.id,
            )
            .offset(skip)
            .limit(limit)
        )
        return list(rows.scalars().all())

    async def every_for_server(self, server_id: uuid.UUID, *, lock: bool = False) -> list[McpUserConnection]:
        query = (
            select(McpUserConnection)
            .where(McpUserConnection.server_id == server_id)
            .order_by(McpUserConnection.created_at, McpUserConnection.id)
        )
        if lock:
            query = query.with_for_update().execution_options(populate_existing=True)
        return list((await self.db.execute(query)).scalars().all())

    async def every_for_servers(self, server_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, list[McpUserConnection]]:
        if not server_ids:
            return {}
        rows = await self.db.execute(
            select(McpUserConnection)
            .where(McpUserConnection.server_id.in_(list(server_ids)))
            .order_by(McpUserConnection.created_at, McpUserConnection.id)
        )
        grouped: dict[uuid.UUID, list[McpUserConnection]] = {}
        for connection in rows.scalars().all():
            grouped.setdefault(connection.server_id, []).append(connection)
        return grouped

    async def signed_in_users(self, server_id: uuid.UUID) -> set[str]:
        rows = await self.db.execute(select(McpUserConnection.user_id).where(McpUserConnection.server_id == server_id))
        return set(rows.scalars().all())

    async def move(self, connection_ids: Collection[uuid.UUID], server_id: uuid.UUID) -> None:
        ids = list(connection_ids)
        for start in range(0, len(ids), _MOVE_BATCH):
            await self.db.execute(
                update(McpUserConnection)
                .where(McpUserConnection.id.in_(ids[start : start + _MOVE_BATCH]))
                .values(server_id=server_id)
            )

    async def revocable(
        self,
        *,
        server_ids: Collection[uuid.UUID] | None = None,
        user_id: str | None = None,
        user_ids: Collection[str] | None = None,
        limit: int | None = None,
    ) -> tuple[list[McpUserConnection], int]:
        if (server_ids is not None and not server_ids) or (user_ids is not None and not user_ids):
            return [], 0
        if limit is None:
            limit = REVOCABLE_PAGE
        conditions: list[ColumnElement[bool]] = [McpUserConnection.revocation_endpoint.is_not(None)]
        if server_ids is not None:
            conditions.append(McpUserConnection.server_id.in_(list(server_ids)))
        if user_id is not None:
            conditions.append(McpUserConnection.user_id == user_id)
        if user_ids is not None:
            conditions.append(McpUserConnection.user_id.in_(list(user_ids)))
        found: list[McpUserConnection] = []
        if limit > 0:
            rows = await self.db.execute(
                select(McpUserConnection)
                .where(*conditions)
                .order_by(McpUserConnection.created_at, McpUserConnection.id)
                .limit(limit)
            )
            found = list(rows.scalars().all())
        if len(found) < limit:
            return found, len(found)
        total = (
            await self.db.execute(select(func.count()).select_from(McpUserConnection).where(*conditions))
        ).scalar_one()
        return found, total

    def after_commit(self, callback: Callable[[], None]) -> None:
        """SQLAlchemy fires commit and rollback events for savepoints too, so each is narrowed to
        the outermost transaction the callback was registered in.
        """
        session = self.db.sync_session
        scope = session.get_nested_transaction() or session.get_transaction()
        settled = False

        def committed(committing: Session) -> None:
            nonlocal settled
            if settled or committing.get_nested_transaction() is not None:
                return
            settled = True
            callback()

        def rolled_back(_session: Session, previous: SessionTransaction) -> None:
            nonlocal settled
            transaction = scope
            while transaction is not None:
                if transaction is previous:
                    settled = True
                    return
                transaction = transaction.parent

        event.listen(session, "after_commit", committed)
        event.listen(session, "after_soft_rollback", rolled_back)

    async def count_for_server(self, server_id: uuid.UUID) -> int:
        counted = select(func.count()).select_from(McpUserConnection).where(McpUserConnection.server_id == server_id)
        return (await self.db.execute(counted)).scalar_one()

    async def counts_for_servers(self, server_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, int]:
        if not server_ids:
            return {}
        rows = await self.db.execute(
            select(McpUserConnection.server_id, func.count())
            .where(McpUserConnection.server_id.in_(list(server_ids)))
            .group_by(McpUserConnection.server_id)
        )
        return {server_id: count for server_id, count in rows.all()}

    async def put(
        self,
        server_id: uuid.UUID,
        user_id: str,
        *,
        encrypted_access_token: str,
        encrypted_refresh_token: str | None,
        expires_at: datetime | None,
        scope: str | None,
        client_id: str,
        client_auth_method: str,
        token_endpoint: str,
        revocation_endpoint: str | None,
        resource: str | None,
        server_url: str,
    ) -> McpUserConnection:
        """Two sign-ins by one user can finish together; the insert becomes an update on (server_id,
        user_id), so the later sign-in is kept.
        """
        fields = {
            "encrypted_access_token": encrypted_access_token,
            "encrypted_refresh_token": encrypted_refresh_token,
            "expires_at": expires_at,
            "scope": scope,
            "client_id": client_id,
            "client_auth_method": client_auth_method,
            "token_endpoint": token_endpoint,
            "revocation_endpoint": revocation_endpoint,
            "resource": resource,
            "server_url": server_url,
        }
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        await self.db.execute(
            insert(McpUserConnection)
            .values(server_id=server_id, user_id=user_id, **fields)
            .on_conflict_do_update(
                index_elements=[McpUserConnection.server_id, McpUserConnection.user_id],
                set_={**fields, "updated_at": datetime.now(UTC)},
            )
        )
        await self.db.flush()
        stored = await self.find(server_id, user_id, lock=True)
        if stored is None:
            raise RuntimeError("an upserted MCP connection could not be read back")
        return stored

    async def find_shared(self, server_id: uuid.UUID, *, lock: bool = False) -> McpSharedConnection | None:
        query = (
            select(McpSharedConnection)
            .where(McpSharedConnection.server_id == server_id)
            .execution_options(populate_existing=True)
        )
        if lock:
            query = query.with_for_update()
        return (await self.db.execute(query)).scalar_one_or_none()

    async def shared_for_servers(self, server_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, McpSharedConnection]:
        if not server_ids:
            return {}
        rows = await self.db.execute(
            select(McpSharedConnection).where(McpSharedConnection.server_id.in_(list(server_ids)))
        )
        return {row.server_id: row for row in rows.scalars().all()}

    async def put_shared(
        self,
        server_id: uuid.UUID,
        *,
        connected_by: uuid.UUID | None,
        encrypted_access_token: str,
        encrypted_refresh_token: str | None,
        expires_at: datetime | None,
        scope: str | None,
        client_id: str,
        client_auth_method: str,
        token_endpoint: str,
        revocation_endpoint: str | None,
        resource: str | None,
        server_url: str,
    ) -> McpSharedConnection:
        """The caller holds the server's row lock, so two sign-ins for one server store one after
        the other.
        """
        existing = await self.find_shared(server_id, lock=True)
        if existing is not None:
            await self.db.delete(existing)
            await self.db.flush()
        created = McpSharedConnection(
            server_id=server_id,
            connected_by=connected_by,
            encrypted_access_token=encrypted_access_token,
            encrypted_refresh_token=encrypted_refresh_token,
            expires_at=expires_at,
            scope=scope,
            client_id=client_id,
            client_auth_method=client_auth_method,
            token_endpoint=token_endpoint,
            revocation_endpoint=revocation_endpoint,
            resource=resource,
            server_url=server_url,
        )
        self.db.add(created)
        await self.db.flush()
        return created

    async def remove_shared_for_server(self, server_id: uuid.UUID) -> None:
        await self.db.execute(delete(McpSharedConnection).where(McpSharedConnection.server_id == server_id))

    async def store_tokens(
        self,
        connection: McpUserConnection | McpSharedConnection,
        *,
        encrypted_access_token: str,
        encrypted_refresh_token: str | None,
        expires_at: datetime | None,
        scope: str | None,
    ) -> None:
        connection.encrypted_access_token = encrypted_access_token
        connection.encrypted_refresh_token = encrypted_refresh_token
        connection.expires_at = expires_at
        connection.scope = scope
        await self.db.flush()

    async def remove(self, connection: McpUserConnection | McpSharedConnection) -> None:
        await self.db.delete(connection)
        await self.db.flush()

    async def remove_for_user(self, user_id: str) -> None:
        """A user is soft-deleted, so the foreign key's cascade never fires; a user recreated under
        the same ID must not find the old sign-ins.
        """
        await self.db.execute(delete(McpUserConnection).where(McpUserConnection.user_id == user_id))

    async def remove_for_user_on_servers(self, user_id: str, server_ids: Collection[uuid.UUID]) -> None:
        await self.remove_for_users_on_servers([user_id], server_ids)

    async def remove_for_users_on_servers(self, user_ids: Collection[str], server_ids: Collection[uuid.UUID]) -> None:
        if not user_ids or not server_ids:
            return
        await self.db.execute(
            delete(McpUserConnection).where(
                McpUserConnection.user_id.in_(list(user_ids)), McpUserConnection.server_id.in_(list(server_ids))
            )
        )

    async def remove_for_server(self, server_id: uuid.UUID) -> None:
        await self.db.execute(delete(McpUserConnection).where(McpUserConnection.server_id == server_id))

    async def remove_all_for_every_server(self, server_ids: Select[Any]) -> None:
        await self.db.execute(delete(McpUserConnection).where(McpUserConnection.server_id.in_(server_ids)))
        await self.db.execute(delete(McpSharedConnection).where(McpSharedConnection.server_id.in_(server_ids)))
