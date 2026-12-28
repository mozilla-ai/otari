import uuid
from collections.abc import Collection
from typing import Never

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import McpServerAlias, WorkspaceMcpServer
from gateway.repositories.base_repository import BaseRepository


class McpServerAliasRepository(BaseRepository[McpServerAlias, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, McpServerAlias)

    async def add(self, old_id: uuid.UUID, *, workspace_id: uuid.UUID, server: WorkspaceMcpServer) -> None:
        """The keys refuse a workspace of another organization than the server's."""
        if server.workspace_id is not None:
            raise ValueError(f"MCP server {server.id} is a workspace's own; an alias names an organization's")
        self.db.add(
            McpServerAlias(
                old_id=old_id, organization_id=server.organization_id, workspace_id=workspace_id, server_id=server.id
            )
        )
        await self.db.flush()

    async def targets(self, workspace_id: uuid.UUID, ids: Collection[uuid.UUID]) -> dict[uuid.UUID, uuid.UUID]:
        if not ids:
            return {}
        rows = await self.db.execute(
            select(McpServerAlias.old_id, McpServerAlias.server_id).where(
                McpServerAlias.workspace_id == workspace_id, McpServerAlias.old_id.in_(list(ids))
            )
        )
        return {row.old_id: row.server_id for row in rows}
