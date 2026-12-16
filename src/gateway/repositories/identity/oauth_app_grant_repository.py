import uuid
from datetime import datetime
from decimal import Decimal
from typing import Never

from sqlalchemy import delete, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.identity import APP_CREDENTIAL_API_KEY, OAuthAppGrant
from gateway.repositories.base_repository import BaseRepository
from gateway.types.key_scope import KeyScopeSet


class OAuthAppGrantRepository(BaseRepository[OAuthAppGrant, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, OAuthAppGrant)

    async def issue(
        self,
        *,
        code_hash: str,
        client_id: str,
        redirect_uri: str,
        challenge: str,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        scopes: KeyScopeSet,
        expires_at: datetime,
        spend_limit: Decimal | None = None,
        key_lifetime_sec: int | None = None,
        credential: str = APP_CREDENTIAL_API_KEY,
        organization_id: uuid.UUID | None = None,
    ) -> None:
        self.db.add(
            OAuthAppGrant(
                code_hash=code_hash,
                client_id=client_id,
                redirect_uri=redirect_uri,
                challenge=challenge,
                user_id=user_id,
                workspace_id=workspace_id,
                scopes=scopes,
                expires_at=expires_at,
                spend_limit=spend_limit,
                key_lifetime_sec=key_lifetime_sec,
                credential=credential,
                organization_id=organization_id,
            )
        )
        await self.db.flush()

    async def prune_expired(self, now: datetime) -> None:
        await self.db.execute(delete(OAuthAppGrant).where(OAuthAppGrant.expires_at <= now))

    async def find_bound(
        self, *, code_hash: str, client_id: str, redirect_uri: str, challenge: str, now: datetime
    ) -> OAuthAppGrant | None:
        result = await self.db.execute(
            select(OAuthAppGrant).where(
                OAuthAppGrant.code_hash == code_hash,
                OAuthAppGrant.client_id == client_id,
                OAuthAppGrant.redirect_uri == redirect_uri,
                OAuthAppGrant.challenge == challenge,
                OAuthAppGrant.expires_at > now,
            )
        )
        return result.scalar_one_or_none()

    async def consume(self, code_hash: str, now: datetime) -> bool:
        """Consume only once, after authority locks, without reversing parent/cascade lock order."""
        result = await self.db.execute(
            delete(OAuthAppGrant)
            .where(OAuthAppGrant.code_hash == code_hash, OAuthAppGrant.expires_at > now)
            .returning(OAuthAppGrant.code_hash)
        )
        return result.scalar_one_or_none() is not None
