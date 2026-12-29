import uuid
from datetime import datetime
from typing import Protocol

from gateway.core.email_domains import email_domain
from gateway.models.identity import OIDC_PROVIDER_PREFIX, OIDCConnection, ProviderIdentity
from gateway.models.tenancy import OrganizationDomain


class IssuerConnections(Protocol):
    async def list_enabled_by_resolved_issuer(self, issuer: str) -> list[OIDCConnection]: ...


class OrganizationConnections(Protocol):
    async def get_for_organization(self, organization_id: uuid.UUID) -> OIDCConnection | None: ...


class VerifiedDomainClaims(Protocol):
    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None: ...


async def organization_for_sso_identity(
    external: ProviderIdentity,
    *,
    connections: IssuerConnections,
    domains: VerifiedDomainClaims,
    now: datetime,
) -> OIDCConnection | None:
    """Either half alone admits nobody: nothing proves an organization controls the issuer it names,
    so a connection alone would collect strangers' users.
    """
    if external.email is None:
        return None
    domain = email_domain(external.email)
    if domain is None:
        return None
    claim = await domains.get_verified_by_domain(domain)
    if claim is None or not claim.enabled or claim.proof_expired(now=now):
        return None

    issuer = external.provider.removeprefix(OIDC_PROVIDER_PREFIX)
    for connection in await connections.list_enabled_by_resolved_issuer(issuer):
        if connection.organization_id == claim.organization_id:
            return connection
    return None


async def organization_for_email_domain(
    email: str, *, connections: OrganizationConnections, domains: VerifiedDomainClaims, now: datetime
) -> uuid.UUID | None:
    domain = email_domain(email)
    if domain is None:
        return None
    claim = await domains.get_verified_by_domain(domain)
    if claim is None or not claim.enabled or claim.proof_expired(now=now):
        return None
    connection = await connections.get_for_organization(claim.organization_id)
    if connection is None or not connection.enabled:
        return None
    return claim.organization_id


__all__ = [
    "IssuerConnections",
    "OrganizationConnections",
    "VerifiedDomainClaims",
    "organization_for_email_domain",
    "organization_for_sso_identity",
]
