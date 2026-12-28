import uuid

from gateway.models.identity import (
    OIDC_PROVIDER_PREFIX,
    is_organization_connection_provider,
    oidc_identity_provider,
)
from gateway.models.tenancy import Organization, User
from gateway.repositories.identity.identity_repositories import IdentityRepositories
from gateway.repositories.identity.oauth_identity_link_repository import OAuthIdentityLinkRepository
from gateway.repositories.identity.oidc_connection_repository import OIDCConnectionRepository
from gateway.services.tenancy import OrganizationService, sso_blocks_membership


async def has_link_to_organization(
    organization: Organization,
    user_id: uuid.UUID,
    *,
    connections: OIDCConnectionRepository,
    links: OAuthIdentityLinkRepository,
) -> bool:
    connection = await connections.get_for_organization(organization.id)
    if connection is None:
        return False
    provider = oidc_identity_provider(connection.resolved_issuer)
    return await links.get_for_user(provider=provider, user_id=user_id) is not None


async def has_route_without(
    user: User,
    *,
    provider: str,
    passkey_rp_id: str | None,
    offered_providers: frozenset[str],
    repositories: IdentityRepositories,
) -> bool:
    """passkey_rp_id is the relying party this deployment serves, or None; a passkey registered
    under another is one no authenticator will offer.
    """
    if user.hashed_password is not None:
        return True
    if passkey_rp_id is not None and await repositories.passkeys.exists_for_user(user.id, rp_id=passkey_rp_id):
        return True
    others = await repositories.links.get_other_providers_for_user(provider=provider, user_id=user.id)
    for other in others:
        if is_organization_connection_provider(other):
            issuer = other.removeprefix(OIDC_PROVIDER_PREFIX)
            if await repositories.connections.list_enabled_by_resolved_issuer(issuer):
                return True
        elif other in offered_providers:
            return True
    return False


async def sso_enforcement_refuses_every_membership(
    user: User,
    *,
    organizations: OrganizationService,
    connections: OIDCConnectionRepository,
    links: OAuthIdentityLinkRepository,
) -> bool:
    memberships = await organizations.members.get_by_user(user.id, active_only=True)
    if not memberships:
        return False
    # Resolved once: whether the deployment admits this caller does not vary by organization.
    is_operator = await organizations.is_deployment_operator(user)
    for membership in memberships:
        organization = await organizations.organizations.get(membership.organization_id)
        if organization is None or not organization.sso_required:
            return False
        linked = await has_link_to_organization(organization, user.id, connections=connections, links=links)
        if not sso_blocks_membership(
            organization=organization,
            membership=membership,
            is_linked=linked,
            is_deployment_operator=is_operator,
        ):
            return False
    return True


__all__ = ["has_link_to_organization", "has_route_without", "sso_enforcement_refuses_every_membership"]
