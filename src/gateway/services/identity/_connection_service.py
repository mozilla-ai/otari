import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from apron_auth import BrowserBoundAuthorization, StoredStateClient

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    OIDCConnectionConflictError,
    OIDCConnectionDisabledError,
    OIDCConnectionEnforcedError,
    OIDCConnectionNotFoundError,
    OIDCConnectionSecretRequiredError,
    OIDCConnectionUnprovenError,
    OIDCDiscoveryError,
    SsoBreakGlassRequiredError,
    SsoBreakGlassRouteRequiredError,
    SsoNotAddressableError,
)
from gateway.exceptions.organizations_exceptions import OrganizationNotFoundError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.log_config import logger
from gateway.models.identity import (
    MAX_OIDC_ISSUER_LENGTH,
    OIDC_PROVIDER_PREFIX,
    OIDCConnection,
    oidc_identity_provider,
)
from gateway.models.tenancy import (
    DOMAIN_PROOF_TTL,
    OWNER_ROLE,
    Organization,
    OrganizationMember,
    OrganizationMemberRole,
    User,
)
from gateway.repositories.identity import IdentityRepositories, OAuthPendingStateRepository
from gateway.schemas.identity import (
    OIDCConnectionDomain,
    OIDCConnectionPublic,
    OIDCConnectionRequest,
    OrganizationSsoEnforcementPublic,
    OrganizationSsoPreflightMemberPublic,
    OrganizationSsoPreflightPublic,
    OrganizationSsoPublic,
)
from gateway.services.identity._connection_clients import client_for, pending_flow_provider
from gateway.services.identity._discovery import DISCOVERY_TTL, DiscoveredProvider, discover_connection_metadata
from gateway.services.identity._enforcement import (
    has_link_to_organization,
    has_route_without,
    sso_enforcement_refuses_every_membership,
)
from gateway.services.identity._membership import organization_for_email_domain
from gateway.services.organizations import ClaimedDomain, ClaimedDomains
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
    secret_box_configured,
)
from gateway.services.tenancy import (
    OrganizationService,
    sso_blocks_membership,
    sso_would_block_membership,
)

# The preflight count is exact; the member list is a sample so the response stays bounded.
_PREFLIGHT_SAMPLE_LIMIT = 50


@dataclass(frozen=True)
class _StoredSecret:
    encrypted: str
    last4: str


def _secret_to_store(request: OIDCConnectionRequest, stored: OIDCConnection | None) -> _StoredSecret:
    """The stored secret is kept only where the submission still names the same issuer and client
    ID, else it would go to whoever controls the new one.
    """
    if request.client_secret is not None:
        return _StoredSecret(encrypted=encrypt_secret(request.client_secret), last4=request.client_secret[-4:])
    if stored is None or stored.issuer != request.issuer or stored.client_id != request.client_id:
        raise OIDCConnectionSecretRequiredError
    return _StoredSecret(encrypted=stored.encrypted_client_secret, last4=stored.client_secret_last4)


def _signs_in_as_stored(stored: OIDCConnection, request: OIDCConnectionRequest, discovered: DiscoveredProvider) -> bool:
    """Whether a sign-in proven against ``stored`` still proves the submitted settings."""
    if (stored.issuer, stored.resolved_issuer, stored.client_id) != (
        request.issuer,
        discovered.resolved_issuer,
        request.client_id,
    ):
        return False
    if request.client_secret is None:
        return True
    try:
        return request.client_secret == decrypt_secret(stored.encrypted_client_secret)
    except (SecretBoxUnavailableError, SecretDecryptionError):
        return False


def _sign_in_settings(connection: OIDCConnection) -> tuple[str, str, str, str]:
    return (connection.issuer, connection.resolved_issuer, connection.client_id, connection.encrypted_client_secret)


class OIDCConnectionService:
    """Each *_for_user method checks authority before any outbound discovery, so a caller who may
    not manage the organization cannot make it dial a host.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: IdentityRepositories,
        *,
        organizations: OrganizationService,
        domains: ClaimedDomains,
        sign_in_states: OAuthPendingStateRepository,
        allow_private_hosts: bool,
        passkey_rp_id: str | None,
        offered_providers: frozenset[str],
        sso_redirect_uri: str | None,
    ) -> None:
        self._uow = uow
        self._repositories = repositories
        self._connections = repositories.connections
        self._links = repositories.links
        self._pending_states = repositories.pending_states
        # On the request's session, not this service's Unit of Work: the library claims pending
        # state outside it, when a closed block refuses the read.
        self._sign_in_states = sign_in_states
        self._sessions = repositories.sessions
        self._access_tokens = repositories.access_tokens
        self._users = repositories.users
        self._organizations = organizations
        self._domains = domains
        self._allow_private_hosts = allow_private_hosts
        self._passkey_rp_id = passkey_rp_id
        self._offered_providers = offered_providers
        self._sso_redirect_uri = sso_redirect_uri

    async def _managed_organization(self, user: User) -> Organization:
        organization = await self._organizations.get_active_organization_for_user(user)
        await self._organizations.require_active_organization_management_access(user=user, organization=organization)
        return organization

    async def get_for_user(self, *, user: User) -> OIDCConnectionPublic | None:
        return await self._connection_for(await self._managed_organization(user))

    async def settings_for_user(self, *, user: User) -> OrganizationSsoPublic:
        organization = await self._managed_organization(user)
        return self._settings(organization, await self._connection_for(organization))

    def _settings(self, organization: Organization, connection: OIDCConnectionPublic | None) -> OrganizationSsoPublic:
        """Enforcement is reported as of the organization the request resolved; every decision taken
        on it is re-read under lock_settings.
        """
        return OrganizationSsoPublic(
            redirect_uri=self._sso_redirect_uri,
            connection=connection,
            enforcement=self._enforcement_of(organization),
        )

    async def _connection_for(self, organization: Organization) -> OIDCConnectionPublic | None:
        async with self._uow:
            connection = await self._connections.get_for_organization(organization.id)
            if connection is None:
                return None
            domains = await self._domains.for_organization(organization.id)
            return self._to_public(connection, domains)

    async def save_for_user(self, *, user: User, request: OIDCConnectionRequest) -> OrganizationSsoPublic:
        """Where the organization requires sign-in through this connection, storing it also revokes
        the live session of every member left with no link.
        """
        organization = await self._managed_organization(user)
        if not secret_box_configured():
            raise SecretBoxUnavailableTenancyError(stored="an organization's own sign-in connection")

        await self._uow.release()
        discovered = await discover_connection_metadata(request.issuer, allow_private_hosts=self._allow_private_hosts)
        if len(discovered.resolved_issuer) > MAX_OIDC_ISSUER_LENGTH:
            # Every sign-in names a provider derived from the stored issuer, so one too long to name
            # would refuse the whole organization.
            raise OIDCDiscoveryError

        async with self._uow:
            # Serialized against the enforcement switch, so an interleaved enforcement change cannot
            # answer who to sign out from a different pair.
            await self._organizations.organizations.lock_settings(organization.id)
            connection = await self._connections.get_for_organization(organization.id)
            secret = _secret_to_store(request, connection)
            if connection is None:
                connection = await self._store_first(
                    organization_id=organization.id,
                    request=request,
                    discovered=discovered,
                    secret=secret,
                )
            else:
                self._overwrite(connection, request=request, discovered=discovered, secret=secret)
            domains = await self._domains.for_organization(organization.id)
            await self._revoke_blocked_sessions(organization, connection)
            stored = self._to_public(connection, domains)

        return self._settings(organization, stored)

    async def set_enabled_for_user(self, *, user: User, enabled: bool) -> OrganizationSsoPublic:
        """Needs no credential and reaches no provider, so a connection can be paused while its
        provider is unreachable.
        """
        organization = await self._managed_organization(user)

        async with self._uow:
            # Serialized with the enforcement switch, which must not be turned on while this is
            # turning sign-in off.
            await self._organizations.organizations.lock_settings(organization.id)
            connection = await self._connections.get_for_organization(organization.id)
            if connection is None:
                raise OIDCConnectionNotFoundError
            if not enabled and await self._organizations.organizations.is_sso_enforced(organization.id):
                raise OIDCConnectionDisabledError
            connection.enabled = enabled
            self._connections.stage(connection)
            domains = await self._domains.for_organization(organization.id)
            stored = self._to_public(connection, domains)

        return self._settings(organization, stored)

    async def test_for_user(self, *, user: User) -> OrganizationSsoPublic:
        organization = await self._managed_organization(user)

        async with self._uow:
            connection = await self._connections.get_for_organization(organization.id)
        if connection is None:
            raise OIDCConnectionNotFoundError
        issuer, connection_id = connection.issuer, connection.id

        await self._uow.release()
        discovered = await discover_connection_metadata(issuer, allow_private_hosts=self._allow_private_hosts)

        async with self._uow:
            # Re-read rather than reuse the earlier row, which may have been edited or deleted while
            # discovery was out.
            current = await self._connections.get_by_id(connection_id)
            if current is None:
                raise OIDCConnectionNotFoundError
            if current.issuer != issuer:
                # The row now names an issuer this document did not come from, and sign-in dials the
                # endpoints in its document.
                raise OIDCConnectionConflictError
            current.resolved_issuer = discovered.resolved_issuer
            current.discovery_document = discovered.document
            current.discovered_at = discovered.discovered_at
            self._connections.stage(current)
            domains = await self._domains.for_organization(organization.id)
            stored = self._to_public(current, domains)

        return self._settings(organization, stored)

    async def delete_for_user(self, *, user: User) -> None:
        organization = await self._managed_organization(user)

        async with self._uow:
            # Without this lock, a delete that read the switch off and an enable that saw the
            # connection both commit, requiring a connection that does not exist.
            await self._organizations.organizations.lock_settings(organization.id)
            connection = await self._connections.get_for_organization(organization.id)
            if connection is None:
                raise OIDCConnectionNotFoundError
            if await self._organizations.organizations.is_sso_enforced(organization.id):
                raise OIDCConnectionEnforcedError
            await self._connections.delete(connection)

    async def metadata_for_sign_in(self, connection: OIDCConnection) -> DiscoveredProvider:
        """A failed refresh returns the stored document; re-discovery commits staged work, so the
        caller must hold no block open.
        """
        if datetime.now(UTC) - connection.discovered_at <= DISCOVERY_TTL:
            return _stored_metadata(connection)

        issuer, connection_id, organization_id = connection.issuer, connection.id, connection.organization_id

        # Past the TTL every sign-in discovers at once, so a held connection costs most here.
        await self._uow.release()
        try:
            discovered = await discover_connection_metadata(issuer, allow_private_hosts=self._allow_private_hosts)
        except OIDCDiscoveryError:
            logger.warning(
                "OIDC metadata refresh failed for organization %s; serving the stored document",
                organization_id,
            )
            return _stored_metadata(connection)

        async with self._uow:
            # Re-read rather than reuse the row above; a row now naming another issuer keeps what it
            # has, as this document did not come from it.
            current = await self._connections.get_by_id(connection_id)
            if current is not None and current.issuer == issuer:
                current.resolved_issuer = discovered.resolved_issuer
                current.discovery_document = discovered.document
                current.discovered_at = discovered.discovered_at
                self._connections.stage(current)
        return discovered

    async def connection_for_sign_in(self, *, slug: str) -> OIDCConnection | None:
        """None for a slug naming no organization or one with no enabled connection alike, so the
        answer does not reveal which.
        """
        async with self._uow:
            organization = await self._organizations.organizations.get_by_slug(slug)
            if organization is None:
                return None
            connection = await self._connections.get_for_organization(organization.id)
        return connection if connection is not None and connection.enabled else None

    async def organization_for_sign_in(self, *, email: str) -> Organization | None:
        """None where the domain carries no current proof or the organization has no enabled
        connection, so the two answer alike.
        """
        async with self._uow:
            organization_id = await organization_for_email_domain(
                email, connections=self._connections, domains=self._domains, now=datetime.now(UTC)
            )
            if organization_id is None:
                return None
            return await self._organizations.organizations.get(organization_id)

    async def connection_for_pending_state(self, state: str) -> OIDCConnection | None:
        async with self._uow:
            provider = await pending_flow_provider(self._pending_states, state)
            if provider is None or not provider.startswith(OIDC_PROVIDER_PREFIX):
                return None
            try:
                connection_id = uuid.UUID(provider.removeprefix(OIDC_PROVIDER_PREFIX))
            except ValueError:
                return None
            connection = await self._connections.get_by_id(connection_id)
        return connection if connection is not None and connection.enabled else None

    async def start_sign_in(
        self, connection: OIDCConnection, metadata: DiscoveredProvider
    ) -> BrowserBoundAuthorization:
        redirect_uri = self._registered_redirect_uri()
        async with self._uow:
            client = client_for(
                connection,
                metadata,
                pending=self._sign_in_states,
                redirect_uri=redirect_uri,
                allow_private_hosts=self._allow_private_hosts,
            )
            return await client.get_authorization_url(redirect_uri=redirect_uri)

    async def client_for_sign_in(self, connection: OIDCConnection, metadata: DiscoveredProvider) -> StoredStateClient:
        async with self._uow:
            return client_for(
                connection,
                metadata,
                pending=self._sign_in_states,
                redirect_uri=self._registered_redirect_uri(),
                allow_private_hosts=self._allow_private_hosts,
            )

    def _registered_redirect_uri(self) -> str:
        if self._sso_redirect_uri is None:
            raise SsoNotAddressableError
        return self._sso_redirect_uri

    async def record_first_sign_in(self, connection: OIDCConnection) -> None:
        """``connection`` holds the settings the sign-in used; one replaced since then proves nothing."""
        # Read before the reload below, which overwrites this same object.
        used, organization_id = _sign_in_settings(connection), connection.organization_id
        async with self._uow:
            current = await self._connections.get_by_id(connection.id)
            if current is None or current.first_sign_in_at is not None:
                return
            # Serialized against a save, which would otherwise commit new settings under this stamp.
            await self._organizations.organizations.lock_settings(organization_id)
            current = await self._connections.get_by_id(connection.id)
            if current is None or current.first_sign_in_at is not None or _sign_in_settings(current) != used:
                return
            current.first_sign_in_at = datetime.now(UTC)
            self._connections.stage(current)

    @staticmethod
    def _enforcement_of(organization: Organization) -> OrganizationSsoEnforcementPublic:
        return OrganizationSsoEnforcementPublic(
            required=organization.sso_required,
            break_glass_user_id=organization.sso_break_glass_user_id,
            break_glass_waived=organization.sso_break_glass_waived,
        )

    async def preflight_sso_enforcement_for_user(self, *, user: User) -> OrganizationSsoPreflightPublic:
        """Counted by the same rule that revokes sessions and admits a break-glass owner, so the
        report and a save cannot describe different people.
        """
        organization = await self._managed_organization(user)

        async with self._uow:
            connection = await self._connections.get_for_organization(organization.id)
            if connection is None:
                raise OIDCConnectionNotFoundError
            provider = oidc_identity_provider(connection.resolved_issuer)
            total = await self._organizations.members.count_active(organization.id)
            refused = await self.members_enforcement_would_refuse(organization, connection)
            sample = refused[:_PREFLIGHT_SAMPLE_LIMIT]
            candidates = await self._break_glass_candidates(organization, provider)

        affected_count = len(refused)
        return OrganizationSsoPreflightPublic(
            total_members=total,
            break_glass_candidates=candidates,
            affected_count=affected_count,
            affected_members=[
                OrganizationSsoPreflightMemberPublic(
                    user_id=member.user_id, email=member_user.email, full_name=member_user.full_name
                )
                for member, member_user in sample
            ],
            affected_members_truncated=affected_count > len(sample),
        )

    async def _break_glass_candidates(
        self, organization: Organization, provider: str
    ) -> list[OrganizationSsoPreflightMemberPublic]:
        """The exclusion is scoped to a deployment operator, so an organization on a deployment
        somebody else operates keeps its own owners as candidates.
        """
        memberships = await self._organizations.members.get_active_by_organization_with_users(organization.id)
        operator_ids = await self._organizations.deployment_operator_ids([account for _, account in memberships])
        candidates = []
        for member, account in memberships:
            if member.role != OWNER_ROLE or account.id in operator_ids:
                continue
            if not await has_route_without(
                account,
                provider=provider,
                passkey_rp_id=self._passkey_rp_id,
                offered_providers=self._offered_providers,
                repositories=self._repositories,
            ):
                continue
            candidates.append(
                OrganizationSsoPreflightMemberPublic(
                    user_id=account.id, email=account.email, full_name=account.full_name
                )
            )
        return candidates

    async def set_sso_enforcement_for_user(
        self,
        *,
        user: User,
        required: bool,
        break_glass_user_id: uuid.UUID | None,
        break_glass_waived: bool,
    ) -> None:
        """Turning enforcement off asks only that a named account exists, so an organization can
        always undo it.
        """
        organization = await self._managed_organization(user)

        async with self._uow:
            await self._organizations.organizations.lock_settings(organization.id)
            current = await self._organizations.organizations.get_as_stored(organization.id)
            if current is None:
                raise OrganizationNotFoundError(organization.id)
            connection: OIDCConnection | None = None
            if break_glass_user_id is not None:
                await self._require_break_glass_account(break_glass_user_id)
                if required:
                    await self._require_break_glass_owner(current, break_glass_user_id)
            if required:
                connection = await self._require_connection_ready_for_enforcement(
                    current, break_glass_user_id=break_glass_user_id, break_glass_waived=break_glass_waived
                )
            await self._organizations.organizations.update_organization(
                current,
                {
                    "sso_required": required,
                    "sso_break_glass_user_id": break_glass_user_id,
                    "sso_break_glass_waived": break_glass_waived,
                },
            )
            if connection is not None:
                await self._revoke_blocked_sessions(current, connection)

    async def _require_connection_ready_for_enforcement(
        self, organization: Organization, *, break_glass_user_id: uuid.UUID | None, break_glass_waived: bool
    ) -> OIDCConnection:
        connection = await self._connections.get_for_organization(organization.id)
        if connection is None:
            raise OIDCConnectionNotFoundError
        # Already required, the edit is to the exception, which must not wait on the route working.
        if connection.first_sign_in_at is None and not organization.sso_required:
            raise OIDCConnectionUnprovenError
        if not connection.enabled:
            raise OIDCConnectionDisabledError
        if break_glass_user_id is None and not break_glass_waived:
            raise SsoBreakGlassRequiredError
        if break_glass_user_id is not None:
            await self._require_a_route_without_the_connection(break_glass_user_id, connection)
        return connection

    async def _require_a_route_without_the_connection(self, user_id: uuid.UUID, connection: OIDCConnection) -> None:
        account = await self._users.get(user_id)
        if account is None or not await has_route_without(
            account,
            provider=oidc_identity_provider(connection.resolved_issuer),
            passkey_rp_id=self._passkey_rp_id,
            offered_providers=self._offered_providers,
            repositories=self._repositories,
        ):
            raise SsoBreakGlassRouteRequiredError

    async def _require_break_glass_account(self, user_id: uuid.UUID) -> None:
        """The column is a foreign key, so an id naming nobody would otherwise reach the database as
        an integrity error instead of a refusal.
        """
        if await self._users.get(user_id) is None:
            raise SsoBreakGlassRequiredError

    async def _require_break_glass_owner(self, organization: Organization, user_id: uuid.UUID) -> None:
        """Held only while enforcement is on; an owner demoted since they were named must not block
        turning enforcement off.
        """
        owner = await self._organizations.members.get_active_by_organization_and_user(organization.id, user_id)
        if owner is None or owner.role != OWNER_ROLE:
            raise SsoBreakGlassRequiredError

    async def members_enforcement_would_refuse(
        self, organization: Organization, connection: OIDCConnection
    ) -> list[tuple[OrganizationMember, User]]:
        """Answers the rule without the switch, since a preflight reports who would lose access
        before enforcement is on; the caller applies the switch.
        """
        memberships = await self._organizations.members.get_active_by_organization_with_users(organization.id)
        if not memberships:
            return []
        provider = oidc_identity_provider(connection.resolved_issuer)
        accounts = [account for _, account in memberships]
        linked_ids = await self._links.linked_user_ids(provider=provider, user_ids=[a.id for a in accounts])
        operator_ids = await self._organizations.deployment_operator_ids(accounts)
        return [
            (membership, account)
            for membership, account in memberships
            if sso_would_block_membership(
                organization=organization,
                membership=membership,
                is_linked=account.id in linked_ids,
                is_deployment_operator=account.id in operator_ids,
            )
        ]

    async def revoke_refused_sessions(self, *, organization: Organization) -> None:
        async with self._uow:
            connection = await self._connections.get_for_organization(organization.id)
            if connection is None:
                return
            await self._revoke_blocked_sessions(organization, connection)

    async def _revoke_blocked_sessions(self, organization: Organization, connection: OIDCConnection) -> None:
        """The switch is read from the row, since the organization's attribute holds whatever was
        true when the caller resolved it.
        """
        if not await self._organizations.organizations.is_sso_enforced(organization.id):
            return
        refused = await self.members_enforcement_would_refuse(organization, connection)
        if refused:
            refused_ids = {account.id for _, account in refused}
            await self._sessions.delete_for_users(refused_ids)
            await self._access_tokens.delete_all_for_users(refused_ids)

    async def blocks_membership(self, *, user: User, organization: Organization) -> bool:
        if not organization.sso_required:
            return False
        async with self._uow:
            membership = await self._organizations.members.get_active_by_organization_and_user(organization.id, user.id)
            if membership is None:
                return False
            linked = await has_link_to_organization(
                organization, user.id, connections=self._connections, links=self._links
            )
            is_operator = await self._organizations.is_deployment_operator(user)
        return sso_blocks_membership(
            organization=organization,
            membership=membership,
            is_linked=linked,
            is_deployment_operator=is_operator,
        )

    async def blocks_joining(
        self, *, organization_id: uuid.UUID, role: OrganizationMemberRole, user_id: uuid.UUID
    ) -> bool:
        """An account this deployment does not hold is refused, because it can hold no link either."""
        async with self._uow:
            organization = await self._organizations.organizations.get(organization_id)
            user = await self._users.get(user_id)
            if organization is None or user is None:
                return True
            linked = await has_link_to_organization(
                organization, user_id, connections=self._connections, links=self._links
            )
            return await self._organizations.sso_refuses_joining(
                organization_id=organization_id, is_linked=linked, role=role, user=user
            )

    async def refuses_every_membership(self, *, user: User) -> bool:
        async with self._uow:
            return await sso_enforcement_refuses_every_membership(
                user, organizations=self._organizations, connections=self._connections, links=self._links
            )

    async def _store_first(
        self,
        *,
        organization_id: uuid.UUID,
        request: OIDCConnectionRequest,
        discovered: DiscoveredProvider,
        secret: _StoredSecret,
    ) -> OIDCConnection:
        """Two first saves race because each reads no connection before spending seconds in
        discovery; the loser takes over the winner's row.
        """
        try:
            return await self._connections.add(
                organization_id=organization_id,
                issuer=request.issuer,
                resolved_issuer=discovered.resolved_issuer,
                client_id=request.client_id,
                encrypted_client_secret=secret.encrypted,
                client_secret_last4=secret.last4,
                display_name=request.display_name,
                discovery_document=discovered.document,
                discovered_at=discovered.discovered_at,
                default_role=request.default_role,
            )
        except OIDCConnectionConflictError:
            winner = await self._connections.get_for_organization(organization_id)
            if winner is None:
                raise
            self._overwrite(winner, request=request, discovered=discovered, secret=secret)
            return winner

    def _overwrite(
        self,
        connection: OIDCConnection,
        *,
        request: OIDCConnectionRequest,
        discovered: DiscoveredProvider,
        secret: _StoredSecret,
    ) -> None:
        if not _signs_in_as_stored(connection, request, discovered):
            connection.first_sign_in_at = None
        connection.issuer = request.issuer
        connection.resolved_issuer = discovered.resolved_issuer
        connection.client_id = request.client_id
        connection.encrypted_client_secret = secret.encrypted
        connection.client_secret_last4 = secret.last4
        connection.display_name = request.display_name
        connection.discovery_document = discovered.document
        connection.discovered_at = discovered.discovered_at
        connection.default_role = request.default_role
        self._connections.stage(connection)

    @staticmethod
    def _to_public(connection: OIDCConnection, domains: list[ClaimedDomain]) -> OIDCConnectionPublic:
        return OIDCConnectionPublic(
            id=connection.id,
            issuer=connection.issuer,
            resolved_issuer=connection.resolved_issuer,
            client_id=connection.client_id,
            client_secret_last4=connection.client_secret_last4,
            display_name=connection.display_name,
            default_role=connection.default_role,
            enabled=connection.enabled,
            discovered_at=connection.discovered_at,
            domains=[
                OIDCConnectionDomain(
                    domain=domain.domain,
                    proof_expires_at=None if domain.verified_at is None else domain.verified_at + DOMAIN_PROOF_TTL,
                    enabled=domain.enabled,
                )
                for domain in domains
            ],
        )


def _stored_metadata(connection: OIDCConnection) -> DiscoveredProvider:
    return DiscoveredProvider(
        resolved_issuer=connection.resolved_issuer,
        document=connection.discovery_document,
        discovered_at=connection.discovered_at,
    )


__all__ = ["OIDCConnectionService"]
