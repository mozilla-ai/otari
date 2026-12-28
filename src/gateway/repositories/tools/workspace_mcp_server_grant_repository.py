import uuid
from collections.abc import Collection
from typing import Never

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import WorkspaceMcpServer, WorkspaceMcpServerGrant
from gateway.repositories.base_repository import BaseRepository


class WorkspaceMcpServerGrantRepository(BaseRepository[WorkspaceMcpServerGrant, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, WorkspaceMcpServerGrant)

    async def for_caller(
        self,
        api_key_id: str | None,
        user_id: str | None,
        server_ids: Collection[uuid.UUID] | None,
        *,
        workspace_id: uuid.UUID | None = None,
    ) -> list[WorkspaceMcpServerGrant]:
        """A request passes its workspace's servers so a user shared by every keyless key (default)
        costs only that workspace's grants.
        """
        subjects = []
        if api_key_id is not None:
            subjects.append(WorkspaceMcpServerGrant.api_key_id == api_key_id)
        if user_id is not None:
            subjects.append(WorkspaceMcpServerGrant.user_id == user_id)
        if not subjects or (server_ids is not None and not server_ids):
            return []
        query = select(WorkspaceMcpServerGrant).where(or_(*subjects))
        if server_ids is not None:
            query = query.where(WorkspaceMcpServerGrant.server_id.in_(list(server_ids)))
        if workspace_id is not None:
            query = query.where(WorkspaceMcpServerGrant.workspace_id == workspace_id)
        return list((await self.db.execute(query)).scalars().all())

    async def for_server(
        self, server_id: uuid.UUID, workspace_id: uuid.UUID | None = None
    ) -> list[WorkspaceMcpServerGrant]:
        query = select(WorkspaceMcpServerGrant).where(WorkspaceMcpServerGrant.server_id == server_id)
        if workspace_id is not None:
            query = query.where(WorkspaceMcpServerGrant.workspace_id == workspace_id)
        query = query.order_by(WorkspaceMcpServerGrant.created_at, WorkspaceMcpServerGrant.id)
        return list((await self.db.execute(query)).scalars().all())

    async def get_on_server(
        self, server_id: uuid.UUID, grant_id: uuid.UUID, workspace_id: uuid.UUID | None = None
    ) -> WorkspaceMcpServerGrant | None:
        query = select(WorkspaceMcpServerGrant).where(
            WorkspaceMcpServerGrant.id == grant_id, WorkspaceMcpServerGrant.server_id == server_id
        )
        if workspace_id is not None:
            query = query.where(WorkspaceMcpServerGrant.workspace_id == workspace_id)
        return (await self.db.execute(query)).scalar_one_or_none()

    async def put(
        self,
        server: WorkspaceMcpServer,
        *,
        workspace_id: uuid.UUID,
        api_key_ids: Collection[str],
        user_ids: Collection[str],
        tools: list[str],
    ) -> None:
        """Where nothing locks the server (SQLite), a concurrent put can race the insert; a
        SAVEPOINT rolls back the loser, which retries as an update.
        """
        if server.workspace_id is not None and server.workspace_id != workspace_id:
            raise ValueError(f"MCP server {server.id} takes grants in its own workspace only")
        server_id = server.id
        try:
            async with self.db.begin_nested():
                await self._put(
                    server_id, workspace_id=workspace_id, api_key_ids=api_key_ids, user_ids=user_ids, tools=tools
                )
        except IntegrityError:
            await self._put(
                server_id, workspace_id=workspace_id, api_key_ids=api_key_ids, user_ids=user_ids, tools=tools
            )

    async def _existing(
        self, server_id: uuid.UUID, workspace_id: uuid.UUID, api_key_ids: Collection[str], user_ids: Collection[str]
    ) -> dict[tuple[str | None, str | None], WorkspaceMcpServerGrant]:
        subjects = []
        if api_key_ids:
            subjects.append(WorkspaceMcpServerGrant.api_key_id.in_(list(api_key_ids)))
        if user_ids:
            subjects.append(WorkspaceMcpServerGrant.user_id.in_(list(user_ids)))
        if not subjects:
            return {}
        rows = await self.db.execute(
            select(WorkspaceMcpServerGrant).where(
                WorkspaceMcpServerGrant.server_id == server_id,
                WorkspaceMcpServerGrant.workspace_id == workspace_id,
                or_(*subjects),
            )
        )
        return {(grant.api_key_id, grant.user_id): grant for grant in rows.scalars().all()}

    async def _put(
        self,
        server_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        api_key_ids: Collection[str],
        user_ids: Collection[str],
        tools: list[str],
    ) -> None:
        existing = await self._existing(server_id, workspace_id, api_key_ids, user_ids)
        subjects = [(key_id, None) for key_id in api_key_ids] + [(None, user_id) for user_id in user_ids]
        for subject in subjects:
            grant = existing.get(subject)
            if grant is None:
                self.db.add(
                    WorkspaceMcpServerGrant(
                        server_id=server_id,
                        workspace_id=workspace_id,
                        api_key_id=subject[0],
                        user_id=subject[1],
                        tools=tools,
                    )
                )
            else:
                grant.tools = tools
        await self.db.flush()

    async def set_tools(self, grant: WorkspaceMcpServerGrant, tools: list[str]) -> None:
        grant.tools = tools
        await self.db.flush()

    async def remove(self, grant: WorkspaceMcpServerGrant) -> None:
        await self.db.delete(grant)
        await self.db.flush()

    async def remove_for_user(self, user_id: str) -> None:
        """A user is soft-deleted, so the foreign key's cascade never fires; a user recreated under
        the same ID must not find the old grants.
        """
        await self.db.execute(delete(WorkspaceMcpServerGrant).where(WorkspaceMcpServerGrant.user_id == user_id))

    async def remove_for_user_in_workspaces(self, user_id: str, workspace_ids: Collection[uuid.UUID]) -> None:
        if not workspace_ids:
            return
        await self.db.execute(
            delete(WorkspaceMcpServerGrant).where(
                WorkspaceMcpServerGrant.user_id == user_id,
                WorkspaceMcpServerGrant.workspace_id.in_(list(workspace_ids)),
            )
        )
