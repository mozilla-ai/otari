"""Data access for the passkeys an identity has registered."""

import uuid
from typing import Never

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import WebAuthnCredential
from gateway.repositories.base_repository import BaseRepository


class WebAuthnCredentialRepository(BaseRepository[WebAuthnCredential, Never, Never]):
    """Query and stage passkeys. Writes flush and never commit."""

    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, WebAuthnCredential)

    async def exists_for_user(self, user_id: uuid.UUID, *, rp_id: str) -> bool:
        """Whether this identity holds a passkey usable under ``rp_id``.

        Scoped to one relying party, because an authenticator will not offer a credential
        registered under a different one.
        """
        result = await self.db.execute(
            select(col(WebAuthnCredential.id))
            .where(col(WebAuthnCredential.user_id) == user_id, col(WebAuthnCredential.rp_id) == rp_id)
            .limit(1)
        )
        return result.first() is not None

    async def get_for_user(self, user_id: uuid.UUID, credential_id: uuid.UUID) -> WebAuthnCredential | None:
        """One passkey, if this identity holds it; None for somebody else's as well as a missing one."""
        result = await self.db.execute(
            select(WebAuthnCredential).where(
                col(WebAuthnCredential.id) == credential_id,
                col(WebAuthnCredential.user_id) == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def exists_other_for_user(self, user_id: uuid.UUID, *, rp_id: str, excluding: uuid.UUID) -> bool:
        """Whether this identity holds a passkey usable under ``rp_id`` besides ``excluding``."""
        result = await self.db.execute(
            select(col(WebAuthnCredential.id))
            .where(
                col(WebAuthnCredential.user_id) == user_id,
                col(WebAuthnCredential.rp_id) == rp_id,
                col(WebAuthnCredential.id) != excluding,
            )
            .limit(1)
        )
        return result.first() is not None

    async def remove(self, credential: WebAuthnCredential) -> None:
        """Stage the removal of one passkey."""
        await self.db.delete(credential)

    async def delete_for_user(self, user_id: uuid.UUID) -> int:
        """Stage the removal of every passkey one identity holds, on every relying party; how many it held."""
        result = await self.db.execute(delete(WebAuthnCredential).where(col(WebAuthnCredential.user_id) == user_id))
        return int(getattr(result, "rowcount", 0) or 0)
