from typing import Annotated

from fastapi import Depends

from gateway.api.deps._base import ContainerDep, UnitOfWorkDep, get_config
from gateway.api.deps.identity import OIDCConnectionServiceDep
from gateway.api.deps.organizations import MembershipOrganizationServiceDep, invitation_policy_of
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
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
    DeliveryRule,
    InvitationAcceptance,
    InvitationFactsReader,
    InvitationLink,
    Invitations,
    OrganizationClaimedDomains,
)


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
    uow: UnitOfWorkDep, config: Annotated[GatewayConfig, Depends(get_config)], container: ContainerDep
) -> Invitations:
    return Invitations(
        uow,
        OrganizationRepositories.on(uow),
        domains=OrganizationClaimedDomains(OrganizationDomainRepository(uow)),
        mailer=Mailer(config),
        policy=invitation_policy_of(config),
        store=container.resolve(RateLimitStorePort, None),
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
