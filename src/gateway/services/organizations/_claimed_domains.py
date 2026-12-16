import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from gateway.models.tenancy import DOMAIN_PROOF_TTL, OrganizationDomain
from gateway.repositories.tenancy import OrganizationDomainRepository


@dataclass(frozen=True)
class ClaimedDomain:
    """``verified_at`` is when the DNS proof was last seen; whether it is young enough to admit
    anyone is the reader's rule.
    """

    domain: str
    verified_at: datetime | None
    enabled: bool


class ClaimedDomains(Protocol):
    """An implementation reads through the request's Unit of Work, so call it before staging any
    write or inside an open block.
    """

    async def for_organization(self, organization_id: uuid.UUID) -> list[ClaimedDomain]: ...

    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None: ...


class OrganizationClaimedDomains:
    def __init__(self, domains: OrganizationDomainRepository) -> None:
        self._domains = domains

    async def for_organization(self, organization_id: uuid.UUID) -> list[ClaimedDomain]:
        claimed = await self._domains.list_by_organization(organization_id)
        return [ClaimedDomain(domain=row.domain, verified_at=row.verified_at, enabled=row.enabled) for row in claimed]

    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None:
        return await self._domains.get_verified_by_domain(domain)


def proven_domains(claims: Iterable[ClaimedDomain], *, now: datetime) -> tuple[str, ...]:
    """A claim never verified is left out; a disabled claim is returned like an enabled one."""
    return tuple(
        claim.domain
        for claim in claims
        if claim.verified_at is not None and now - claim.verified_at <= DOMAIN_PROOF_TTL
    )
