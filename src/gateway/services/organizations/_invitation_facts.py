import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from gateway.models.organizations import WorkspaceAssignment
from gateway.models.tenancy import OrganizationMemberRole
from gateway.repositories.tenancy import OrganizationRepository, UserRepository, WorkspaceRepository
from gateway.services.organizations._claimed_domains import ClaimedDomains, proven_domains
from gateway.services.organizations._workspace_assignments import workspace_id_of


@dataclass(frozen=True, kw_only=True)
class InvitationFacts:
    """``inviter_email`` is None unless the inviter's account is active and has verified the
    address.
    """

    inviter_email: str | None
    inviter_name: str | None
    organization_name: str
    proven_domains: tuple[str, ...]
    role: OrganizationMemberRole
    workspace_names: tuple[str, ...]


class InvitationTerms(Protocol):
    @property
    def invited_by_user_id(self) -> uuid.UUID | None: ...

    @property
    def organization_id(self) -> uuid.UUID: ...

    @property
    def role(self) -> OrganizationMemberRole: ...

    @property
    def workspace_assignments(self) -> Sequence[WorkspaceAssignment]: ...


def _workspace_ids(assignments: Sequence[WorkspaceAssignment]) -> list[uuid.UUID]:
    return [workspace_id for assignment in assignments if (workspace_id := workspace_id_of(assignment)) is not None]


class InvitationFactsReader:
    def __init__(
        self,
        *,
        domains: ClaimedDomains,
        organizations: OrganizationRepository,
        users: UserRepository,
        workspaces: WorkspaceRepository,
    ) -> None:
        self._domains = domains
        self._organizations = organizations
        self._users = users
        self._workspaces = workspaces

    async def read(self, terms: InvitationTerms, *, now: datetime) -> InvitationFacts | None:
        organization_id = terms.organization_id
        organization = await self._organizations.get(organization_id)
        if organization is None:
            return None
        inviter = None if terms.invited_by_user_id is None else await self._users.get(terms.invited_by_user_id)
        inviter_email = None
        inviter_name = None
        if inviter is not None:
            inviter_name = inviter.full_name or None
            # Shown only where the owner proved the address, not where an admin supplied it.
            if inviter.is_active and inviter.email_proven_at is not None:
                inviter_email = inviter.email
        claims = await self._domains.for_organization(organization_id)
        workspaces = await self._workspaces.get_by_ids(_workspace_ids(terms.workspace_assignments))
        names = [workspace.name for workspace in workspaces if workspace.organization_id == organization_id]
        return InvitationFacts(
            inviter_email=inviter_email,
            inviter_name=inviter_name,
            organization_name=organization.name,
            proven_domains=proven_domains(claims, now=now),
            role=terms.role,
            workspace_names=tuple(sorted(names, key=lambda name: (name.casefold(), name))),
        )
