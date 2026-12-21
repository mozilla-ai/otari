import uuid
from collections.abc import Collection
from dataclasses import dataclass
from typing import Never

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import WorkspaceMcpServerLogo
from gateway.repositories.base_repository import BaseRepository


@dataclass(frozen=True, slots=True)
class WorkspaceMcpServerLogoFacts:
    tile: str
    etag: str | None
    luminance: float | None
    has_content: bool


class WorkspaceMcpServerLogoRepository(BaseRepository[WorkspaceMcpServerLogo, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, WorkspaceMcpServerLogo)

    async def find(self, server_id: uuid.UUID) -> WorkspaceMcpServerLogo | None:
        return await self.db.get(WorkspaceMcpServerLogo, server_id, populate_existing=True)

    async def facts_for_servers(
        self, server_ids: Collection[uuid.UUID]
    ) -> dict[uuid.UUID, WorkspaceMcpServerLogoFacts]:
        if not server_ids:
            return {}
        rows = await self.db.execute(
            select(
                WorkspaceMcpServerLogo.server_id,
                WorkspaceMcpServerLogo.tile,
                WorkspaceMcpServerLogo.etag,
                WorkspaceMcpServerLogo.luminance,
                WorkspaceMcpServerLogo.content.is_not(None),
            ).where(WorkspaceMcpServerLogo.server_id.in_(list(server_ids)))
        )
        return {
            server_id: WorkspaceMcpServerLogoFacts(tile=tile, etag=etag, luminance=luminance, has_content=bool(held))
            for server_id, tile, etag, luminance, held in rows.all()
        }

    async def save(
        self,
        server_id: uuid.UUID,
        *,
        tile: str,
        content: bytes | None,
        etag: str | None,
        luminance: float | None,
        replace_content: bool,
    ) -> WorkspaceMcpServerLogo:
        row = await self.find(server_id)
        if row is None:
            row = WorkspaceMcpServerLogo(server_id=server_id)
            self.db.add(row)
        row.tile = tile
        if replace_content:
            row.content = content
            row.etag = etag
            row.luminance = luminance
        await self.db.flush()
        return row
