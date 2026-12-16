import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from gateway.models.tenancy import OrganizationMemberRole, WorkspaceAssignmentRequest


@dataclass(frozen=True, kw_only=True)
class AdmittedMember:
    created: bool
    member_id: uuid.UUID


class MembershipAdmission(Protocol):
    async def admit(
        self,
        *,
        organization_id: uuid.UUID,
        role: OrganizationMemberRole,
        user_id: uuid.UUID,
        workspaces: Sequence[WorkspaceAssignmentRequest],
    ) -> AdmittedMember:
        """A workspace that has been deleted is dropped rather than refused."""
        ...
