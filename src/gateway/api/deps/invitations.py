from typing import Annotated

from fastapi import Depends

from gateway.api.deps._base import ContainerDep, UnitOfWorkDep, get_config
from gateway.api.deps.identity import CurrentIdentity, OIDCConnectionServiceDep
from gateway.api.deps.organizations import MembershipOrganizationServiceDep, WorkspaceAccessDep, invitation_policy_of
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import NoActiveOrganizationError
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.repositories.identity import BlockedEmailRepository
from gateway.repositories.organizations import OrganizationRepositories
from gateway.repositories.tenancy import (
    OrganizationDomainRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceRepository,
)
from gateway.services.identity import EmailBlocklist
from gateway.services.mail import Mailer
from gateway.services.organizations import (
    ActingMember,
    DeliveryRule,
    InvitationAcceptance,
    InvitationFactsReader,
    InvitationLink,
    Invitations,
    OrganizationClaimedDomains,
)


def get_acting_member(identity: CurrentIdentity) -> ActingMember:
    """Name the caller and the organization they are acting in.

    Refuses a caller whose pointer names no organization, so no handler below
    has to answer what an invitation in no organization would mean. Whether the
    caller holds a membership there, and one that may manage it, is the
    invitation service's question and is asked under its own transaction.
    """
    if identity.active_organization_id is None:
        raise NoActiveOrganizationError
    return ActingMember(organization_id=identity.active_organization_id, user_id=identity.id)


ActingMemberDep = Annotated[ActingMember, Depends(get_acting_member)]


def build_invitation_link(uow: UnitOfWork, *, config: GatewayConfig) -> InvitationLink:
    blocked = EmailBlocklist(uow, BlockedEmailRepository(uow))
    return InvitationLink(
        uow,
        OrganizationRepositories.on(uow),
        blocked=blocked,
        delivery=DeliveryRule(OrganizationClaimedDomains(OrganizationDomainRepository(uow)), blocked),
        mailer=Mailer(config),
    )


def get_invitation_link(uow: UnitOfWorkDep, config: Annotated[GatewayConfig, Depends(get_config)]) -> InvitationLink:
    return build_invitation_link(uow, config=config)


InvitationLinkDep = Annotated[InvitationLink, Depends(get_invitation_link)]


def get_invitations(
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    container: ContainerDep,
    workspace_access: WorkspaceAccessDep,
) -> Invitations:
    return Invitations(
        uow,
        OrganizationRepositories.on(uow),
        blocked=EmailBlocklist(uow, BlockedEmailRepository(uow)),
        domains=OrganizationClaimedDomains(OrganizationDomainRepository(uow)),
        mailer=Mailer(config),
        policy=invitation_policy_of(config),
        store=container.resolve(RateLimitStorePort, None),
        workspace_managers=workspace_access,
    )


InvitationsDep = Annotated[Invitations, Depends(get_invitations)]


def get_invitation_acceptance(
    uow: UnitOfWorkDep,
    link: InvitationLinkDep,
    organizations: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
) -> InvitationAcceptance:
    """Admitting writes a membership, so the organization service needs a Unit of Work and the
    listener; the read-only pairing refuses at the first write.
    """
    return InvitationAcceptance(
        uow,
        OrganizationRepositories.on(uow),
        admission=organizations,
        facts=InvitationFactsReader(
            domains=OrganizationClaimedDomains(OrganizationDomainRepository(uow)),
            organizations=OrganizationRepository(uow),
            users=UserRepository(uow),
            workspaces=WorkspaceRepository(uow),
        ),
        link=link,
        sso=connections,
    )


InvitationAcceptanceDep = Annotated[InvitationAcceptance, Depends(get_invitation_acceptance)]
