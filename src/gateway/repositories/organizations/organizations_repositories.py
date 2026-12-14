from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.organizations.bootstrap_marker_repository import BootstrapMarkerRepository
from gateway.repositories.organizations.membership_origin_repository import MembershipOriginRepository
from gateway.repositories.organizations.organization_invitation_repository import OrganizationInvitationRepository
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.users_repository import UserAccessRepository


@dataclass(frozen=True)
class OrganizationRepositories:
    """The organizations domain's repositories, all on one Unit of Work."""

    bootstrap_marker: BootstrapMarkerRepository
    invitations: OrganizationInvitationRepository
    members: OrganizationMemberRepository
    membership_origins: MembershipOriginRepository
    organizations: OrganizationRepository
    users: UserAccessRepository
    workspace_members: WorkspaceMemberRepository
    workspaces: WorkspaceRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        """Build every repository on this Unit of Work."""
        return cls(
            bootstrap_marker=BootstrapMarkerRepository(uow),
            invitations=OrganizationInvitationRepository(uow),
            members=OrganizationMemberRepository(uow),
            membership_origins=MembershipOriginRepository(uow),
            organizations=OrganizationRepository(uow),
            users=UserAccessRepository(uow),
            workspace_members=WorkspaceMemberRepository(uow),
            workspaces=WorkspaceRepository(uow),
        )
