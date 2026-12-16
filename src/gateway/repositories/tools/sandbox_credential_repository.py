from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import SandboxCredential
from gateway.repositories.base_repository import BaseRepository


class SandboxCredentialRepository(BaseRepository[SandboxCredential, BaseModel, BaseModel]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, SandboxCredential)

    async def get_committed(self, provider: str) -> SandboxCredential | None:
        stmt = (
            select(SandboxCredential)
            .where(SandboxCredential.provider == provider)
            .execution_options(populate_existing=True)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def put(self, provider: str, *, encrypted_api_key: str, last4: str) -> SandboxCredential:
        row = await self.get(provider)
        if row is None:
            row = SandboxCredential(provider=provider)
            self.db.add(row)
        row.encrypted_api_key = encrypted_api_key
        row.last4 = last4
        row.updated_at = datetime.now(UTC)
        await self.db.flush()
        return row

    async def remove(self, provider: str) -> bool:
        row = await self.get(provider)
        if row is None:
            return False
        await self.delete(row)
        return True
