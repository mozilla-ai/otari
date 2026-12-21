from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, Request
from opentelemetry import trace
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    UnitOfWorkDep,
    get_config,
)
from gateway.api.deps._deployment_access import deployment_administration_access
from gateway.api.deps.api_keys import (
    ApiKeyFormatPortDep,
    get_api_key_service,
)
from gateway.api.deps.auth import (
    build_personal_access_token_service,
    get_session_identity,
    record_auth_failure,
    verify_master_key,
)
from gateway.api.deps.budgets import BudgetServiceDep
from gateway.api.deps.organizations import (
    MembershipListenerDep,
    OrganizationServiceDep,
    WorkspaceServiceDep,
)
from gateway.api.deps.ports import (
    IdentityProviderPortDep,
)
from gateway.core.change_audit import ChangeActor, set_change_actor
from gateway.core.config import (
    OAUTH_PROVIDERS,
    GatewayConfig,
)
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import DeploymentAdministrationUnavailableError
from gateway.models.audit import ACTOR_MASTER_KEY
from gateway.models.tenancy import User as TenancyUser
from gateway.repositories.api_keys import ApiKeyRepositories
from gateway.repositories.identity import (
    DashboardSessionRepository,
    IdentityRepositories,
    OAuthPendingStateRepository,
    PersonalAccessTokenRepository,
)
from gateway.repositories.identity.oauth_app_grant_repository import OAuthAppGrantRepository
from gateway.repositories.identity.oauth_dynamic_client_repository import OAuthDynamicClientRepository
from gateway.repositories.organizations import BootstrapMarkerRepository, OrganizationRepositories
from gateway.repositories.tenancy import (
    OrganizationDomainRepository,
    OrganizationMemberRepository,
    UserRepository,
)
from gateway.services.api_keys import ApiKeyDeactivationListener
from gateway.services.identity import (
    DeploymentAdministrationAccess,
    DeploymentUserService,
    IdentityPeople,
    IdentityService,
    OAuthAppService,
    OIDCConnectionService,
    PersonalAccessTokenService,
)
from gateway.services.mail import Mailer
from gateway.services.oauth_service import redirect_uri
from gateway.services.organizations import BootstrapOperatorMarker, OrganizationClaimedDomains
from gateway.services.tenancy import (
    DomainAutoJoinListener,
    OrganizationService,
    VerifiedDomainLookup,
)
from gateway.services.tenancy.provisioning_service import ensure_bootstrap_identity


async def get_current_identity(
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    _master_key: Annotated[str | None, Depends(verify_master_key)],
    uow: UnitOfWorkDep,
    membership_listener: MembershipListenerDep,
) -> TenancyUser:
    """A header master key names nobody, so it resolves to the bootstrap operator, provisioned on
    first use.
    """
    identity = session_identity
    if identity is None:
        identity = await ensure_bootstrap_identity(
            db,
            uow=uow,
            membership_listener=membership_listener,
        )
        set_change_actor(ChangeActor(ACTOR_MASTER_KEY, user_id=identity.id))
    trace.get_current_span().set_attribute("enduser.id", str(identity.id))
    return identity


CurrentIdentity = Annotated[TenancyUser, Depends(get_current_identity)]


async def require_deployment_operator_or_absent(
    db: Annotated[AsyncSession, Depends(get_db)],
    identity: Annotated[TenancyUser, Depends(get_current_identity)],
) -> None:
    """A non-operator gets the 404 /api/v1/admin answers so the surface does not confirm it exists;
    a header master key passes.
    """
    if not await deployment_administration_access(db).has_administration_access(identity):
        record_auth_failure("not_deployment_operator")
        raise DeploymentAdministrationUnavailableError


def get_deployment_user_service(
    db: Annotated[AsyncSession, Depends(get_db)], uow: UnitOfWorkDep
) -> DeploymentUserService:
    return DeploymentUserService(
        UserRepository(db),
        OrganizationMemberRepository(db),
        BootstrapOperatorMarker(BootstrapMarkerRepository(db)),
        uow=uow,
        sessions=DashboardSessionRepository(db),
        access_tokens=PersonalAccessTokenRepository(db),
        keys=ApiKeyDeactivationListener(ApiKeyRepositories.on(uow)),
    )


DeploymentUserServiceDep = Annotated[DeploymentUserService, Depends(get_deployment_user_service)]


def get_deployment_administration_access(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> DeploymentAdministrationAccess:
    return deployment_administration_access(db)


DeploymentAdministrationAccessDep = Annotated[
    DeploymentAdministrationAccess, Depends(get_deployment_administration_access)
]


def get_identity_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    identity_provider: IdentityProviderPortDep,
    membership_listener: MembershipListenerDep,
) -> IdentityService:
    """Its organization service is built on the same Unit of Work, not the read-only one, because
    SSO provisioning writes through it.
    """
    organizations = OrganizationService(db, membership_listener=membership_listener, uow=uow)
    return IdentityService(
        uow,
        IdentityRepositories.on(uow),
        identity_provider=identity_provider,
        domain_claims=VerifiedDomainLookup(OrganizationDomainRepository(uow)),
        organizations=organizations,
        bootstrap_operator=BootstrapOperatorMarker(OrganizationRepositories.on(uow).bootstrap_marker),
        sign_in_listener=DomainAutoJoinListener(
            OrganizationDomainRepository(uow), OrganizationMemberRepository(uow), organizations
        ),
        session_ttl_hours=config.dashboard_session_ttl_hours,
        terms_url=config.terms_url,
        mailer=Mailer(config),
        open_signup=config.open_signup,
        password_reset_expiry_hours=config.password_reset_expiry_hours,
    )


IdentityServiceDep = Annotated[IdentityService, Depends(get_identity_service)]


def get_oidc_connection_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    organizations: OrganizationServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> OIDCConnectionService:
    """sso_redirect_uri is None where the deployment has no public address, because a path alone is
    not registerable at a provider.
    """
    return OIDCConnectionService(
        uow,
        IdentityRepositories.on(uow),
        organizations=organizations,
        domains=OrganizationClaimedDomains(OrganizationDomainRepository(uow)),
        sign_in_states=OAuthPendingStateRepository(db),
        allow_private_hosts=config.oidc_allow_private_hosts,
        passkey_rp_id=config.webauthn_relying_party.rp_id if config.webauthn_relying_party else None,
        offered_providers=frozenset(
            provider for provider in OAUTH_PROVIDERS if config.oauth_client_credentials(provider) is not None
        ),
        sso_redirect_uri=redirect_uri(config, "sso") if config.public_base_url else None,
    )


OIDCConnectionServiceDep = Annotated[OIDCConnectionService, Depends(get_oidc_connection_service)]


def get_oauth_app_service(
    request: Request,
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    key_format: ApiKeyFormatPortDep,
    organizations: OrganizationServiceDep,
    workspaces: WorkspaceServiceDep,
    budgets: BudgetServiceDep,
) -> OAuthAppService:
    return OAuthAppService(
        uow,
        OAuthAppGrantRepository(uow),
        get_api_key_service(uow),
        key_format,
        organizations,
        workspaces,
        budgets,
        build_personal_access_token_service(uow),
        OAuthDynamicClientRepository(uow),
        apps=config.oauth_apps,
        open_apps=config.oauth_open_apps,
        dynamic_clients=config.mcp_server_enabled,
        spend_limits=config.budget_strategy.strip().lower() != "disabled",
        ui_link=config.ui_link,
        issuer=oauth_app_issuer(request, config),
    )


def oauth_app_issuer(request: Request, config: GatewayConfig) -> str:
    """A proxy can rewrite the host and terminate TLS, so the request alone would name the address
    behind it, which an app checking iss refuses.
    """
    public = urlsplit(config.public_base_url or "")
    if not (public.scheme and public.hostname):
        return str(request.base_url.replace(path="", query="", fragment="")).rstrip("/")
    scheme = public.scheme.lower()
    host = f"[{public.hostname}]" if ":" in public.hostname else public.hostname
    port = "" if public.port in (None, {"http": 80, "https": 443}.get(scheme)) else f":{public.port}"
    return f"{scheme}://{host}{port}"


OAuthAppServiceDep = Annotated[OAuthAppService, Depends(get_oauth_app_service)]


def get_personal_access_token_service(uow: UnitOfWorkDep) -> PersonalAccessTokenService:
    return build_personal_access_token_service(uow)


PersonalAccessTokenServiceDep = Annotated[PersonalAccessTokenService, Depends(get_personal_access_token_service)]


def build_identity_people(uow: UnitOfWork) -> IdentityPeople:
    return IdentityPeople(IdentityRepositories.on(uow))
