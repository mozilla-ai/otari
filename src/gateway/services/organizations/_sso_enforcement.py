import uuid
from typing import Protocol

from gateway.models.tenancy import Organization, OrganizationMemberRole, User


class SsoEnforcement(Protocol):
    """An implementation reads through the request's Unit of Work, so call it before staging any
    write or inside an open block.
    """

    async def refuses_every_membership(self, *, user: User) -> bool: ...

    async def blocks_membership(self, *, user: User, organization: Organization) -> bool: ...

    async def blocks_joining(
        self, *, organization_id: uuid.UUID, role: OrganizationMemberRole, user_id: uuid.UUID
    ) -> bool:
        """Takes a role and an id because the person holds no membership yet and the enforcement is
        read where it is decided.
        """
        ...

    async def revoke_refused_sessions(self, *, organization: Organization) -> None:
        """Callers must call this inside the block that staged the change, so a failed revocation
        takes the change with it.
        """
        ...
