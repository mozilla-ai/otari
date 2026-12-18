import uuid
from collections.abc import Collection
from typing import Never

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import OAuthIdentityLinkConflictError
from gateway.models.identity import OAuthIdentityLink, ProviderIdentity
from gateway.repositories.base_repository import BaseRepository


class OAuthIdentityLinkRepository(BaseRepository[OAuthIdentityLink, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, OAuthIdentityLink)

    async def get_by_identity(self, *, provider: str, subject: str) -> OAuthIdentityLink | None:
        return await self.get((provider, subject))

    async def get_other_providers_for_user(self, *, provider: str, user_id: uuid.UUID) -> set[str]:
        result = await self.db.execute(
            select(OAuthIdentityLink.provider).where(
                OAuthIdentityLink.user_id == user_id, OAuthIdentityLink.provider != provider
            )
        )
        return set(result.scalars().all())

    async def get_for_user(self, *, provider: str, user_id: uuid.UUID) -> OAuthIdentityLink | None:
        result = await self.db.execute(
            select(OAuthIdentityLink).where(
                OAuthIdentityLink.user_id == user_id, OAuthIdentityLink.provider == provider
            )
        )
        return result.scalar_one_or_none()

    async def linked_user_ids(self, *, provider: str, user_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        if not user_ids:
            return set()
        result = await self.db.execute(
            select(OAuthIdentityLink.user_id).where(
                OAuthIdentityLink.user_id.in_(user_ids), OAuthIdentityLink.provider == provider
            )
        )
        return set(result.scalars().all())

    async def list_with_email_at(
        self, domains: Collection[str], *, include_subdomains: bool
    ) -> list[tuple[uuid.UUID, str]]:
        """Matched case-insensitively; domains are plain host names, so they hold no LIKE wildcard
        to escape.
        """
        lowered = func.lower(OAuthIdentityLink.asserted_email)
        conditions = [lowered.like(f"%@{domain.lower()}") for domain in domains]
        if include_subdomains:
            conditions.extend(lowered.like(f"%@%.{domain.lower()}") for domain in domains)
        if not conditions:
            return []
        result = await self.db.execute(
            select(OAuthIdentityLink.user_id, OAuthIdentityLink.asserted_email).where(or_(*conditions))
        )
        return [(user_id, email) for user_id, email in result.tuples().all() if email is not None]

    async def asserted_addresses_of(self, user_id: uuid.UUID) -> list[str]:
        """An account reached through an organization's own connection stores no address of its own;
        these are its only addresses.
        """
        result = await self.db.execute(
            select(OAuthIdentityLink.asserted_email).where(
                OAuthIdentityLink.user_id == user_id, OAuthIdentityLink.asserted_email.is_not(None)
            )
        )
        return [email for email in result.scalars().all() if email is not None]

    def record_asserted_address(self, link: OAuthIdentityLink, external: ProviderIdentity) -> None:
        link.asserted_email = external.email
        link.email_assertion = external.email_verified
        self.db.add(link)

    async def add(self, external: ProviderIdentity, *, user_id: uuid.UUID) -> OAuthIdentityLink:
        link = OAuthIdentityLink(
            provider=external.provider,
            subject=external.subject,
            user_id=user_id,
            asserted_email=external.email,
            email_assertion=external.email_verified,
        )
        self.db.add(link)
        try:
            await self.db.flush()
        except IntegrityError as error:
            raise OAuthIdentityLinkConflictError(external.provider) from error
        return link
