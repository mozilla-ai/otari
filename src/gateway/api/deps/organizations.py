from datetime import timedelta
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    ContainerDep,
    UnitOfWorkDep,
    get_config,
)
from gateway.api.deps.ports import ApiKeyFormatPortDep
from gateway.core.config import (
    GatewayConfig,
)
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.repositories.api_keys import ApiKeyRepositories
from gateway.repositories.budgets import BudgetRepositories
from gateway.repositories.identity import BlockedEmailRepository
from gateway.repositories.organizations import OrganizationRepositories
from gateway.repositories.tenancy import (
    OrganizationDomainRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.traces import TracesRepositories
from gateway.services.api_keys import ApiKeyMembershipListener
from gateway.services.budgets import BudgetMembershipListener
from gateway.services.identity import EmailBlocklist
from gateway.services.mail import Mailer
from gateway.services.oauth_service import provider_label
from gateway.services.organizations import (
    DeliveryRule,
    ExpiredInvitationCleanup,
    InvitationDelivery,
    InvitationFactsReader,
    InvitationMailLimit,
    InvitationPolicy,
    MembershipListener,
    MembershipListeners,
    OrganizationClaimedDomains,
    OrganizationReach,
    UserAccess,
)
from gateway.services.tenancy import (
    InvitationClaimSettings,
    OrganizationDomainService,
    OrganizationService,
)
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.workspace_activation_service import WorkspaceActivationService
from gateway.services.tenancy.workspace_service import WorkspaceService
from gateway.services.tools import McpGrantMembershipListener
from gateway.services.traces import TraceMembershipListener


def get_user_access(uow: UnitOfWorkDep) -> UserAccess:
    return UserAccess(OrganizationRepositories.on(uow))


def get_membership_listener(uow: UnitOfWorkDep) -> MembershipListener:
    return MembershipListeners(
        BudgetMembershipListener(BudgetRepositories.on(uow)),
        ApiKeyMembershipListener(ApiKeyRepositories.on(uow)),
        TraceMembershipListener(TracesRepositories.on(uow)),
        McpGrantMembershipListener(
            uow,
            OrganizationReach(
                WorkspaceRepository(uow), WorkspaceMemberRepository(uow), OrganizationMemberRepository(uow)
            ),
        ),
    )


MembershipListenerDep = Annotated[MembershipListener, Depends(get_membership_listener)]


def get_organization_service(db: Annotated[AsyncSession, Depends(get_db)]) -> OrganizationService:
    """It reads only; a membership write needs the listener this pairing leaves unset."""
    return OrganizationService(db, membership_listener=None)


OrganizationServiceDep = Annotated[OrganizationService, Depends(get_organization_service)]


def get_membership_organization_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    membership_listener: MembershipListenerDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> OrganizationService:
    return OrganizationService(
        db,
        membership_listener=membership_listener,
        uow=uow,
        max_api_key_lifetime_days=config.max_api_key_lifetime_days,
    )


MembershipOrganizationServiceDep = Annotated[OrganizationService, Depends(get_membership_organization_service)]


def get_organization_domain_service(db: Annotated[AsyncSession, Depends(get_db)]) -> OrganizationDomainService:
    return OrganizationDomainService(db)


OrganizationDomainServiceDep = Annotated[OrganizationDomainService, Depends(get_organization_domain_service)]


def get_invitation_claim_settings(config: Annotated[GatewayConfig, Depends(get_config)]) -> InvitationClaimSettings:
    return InvitationClaimSettings(
        terms_url=config.terms_url,
        sign_in_providers=tuple(provider_label(name) for name in config.oauth_providers),
        can_deliver_links=Mailer(config).can_deliver_links,
    )


InvitationClaimSettingsDep = Annotated[InvitationClaimSettings, Depends(get_invitation_claim_settings)]


def get_invitation_mail_limit(
    config: Annotated[GatewayConfig, Depends(get_config)], container: ContainerDep
) -> InvitationMailLimit:
    return InvitationMailLimit(
        container.resolve(RateLimitStorePort, None),
        per_organization=config.invitation_mail_limit_per_organization,
        per_address=config.invitation_mail_limit_per_address,
    )


InvitationMailLimitDep = Annotated[InvitationMailLimit, Depends(get_invitation_mail_limit)]


def invitation_policy_of(config: GatewayConfig) -> InvitationPolicy:
    return InvitationPolicy(
        expires_after=timedelta(hours=config.invitation_expiry_hours),
        per_address_everywhere_per_day=config.invitation_mail_limit_per_address,
        per_address_per_day=config.invitation_per_address_per_day,
        per_day=config.invitation_per_day,
        resend_limit=config.invitation_resend_limit,
        resend_wait=timedelta(minutes=config.invitation_resend_wait_minutes),
    )


def build_invitation_delivery(uow: UnitOfWork, config: GatewayConfig) -> InvitationDelivery:
    domains = OrganizationClaimedDomains(OrganizationDomainRepository(uow))
    return InvitationDelivery(
        uow,
        OrganizationRepositories.on(uow),
        rule=DeliveryRule(domains, EmailBlocklist(uow, BlockedEmailRepository(uow))),
        facts=InvitationFactsReader(
            domains=domains,
            organizations=OrganizationRepository(uow),
            users=UserRepository(uow),
            workspaces=WorkspaceRepository(uow),
        ),
        mailer=Mailer(config),
    )


def build_invitation_cleanup(uow: UnitOfWork) -> ExpiredInvitationCleanup:
    return ExpiredInvitationCleanup(uow, OrganizationRepositories.on(uow))


def get_workspace_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    membership_listener: MembershipListenerDep,
) -> WorkspaceService:
    return WorkspaceService(db, uow=uow, membership_listener=membership_listener)


WorkspaceServiceDep = Annotated[WorkspaceService, Depends(get_workspace_service)]


def get_workspace_activation_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    key_format: ApiKeyFormatPortDep,
) -> WorkspaceActivationService:
    return WorkspaceActivationService(db, config, key_format)


WorkspaceActivationServiceDep = Annotated[WorkspaceActivationService, Depends(get_workspace_activation_service)]


def get_workspace_access(
    db: Annotated[AsyncSession, Depends(get_db)],
    organizations: OrganizationServiceDep,
) -> WorkspaceAccess:
    return WorkspaceAccess(db, organizations)


WorkspaceAccessDep = Annotated[WorkspaceAccess, Depends(get_workspace_access)]
