"""Who may change a file tree: the files domain's rule over the workspace roles it is handed."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from gateway.models.tenancy import User, Workspace


class WorkspaceRoles(Protocol):
    """The workspace checks the rule reads, which the organizations domain answers."""

    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace: ...

    async def has_workspace_management_access(self, *, user: User, workspace: Workspace) -> bool: ...

    async def may_contribute(self, *, user: User, workspace: Workspace) -> bool: ...


class FileTreeAccess:
    """Whether a signed-in person may change a tree in a workspace they can see."""

    def __init__(self, roles: WorkspaceRoles) -> None:
        self._roles = roles

    async def writable(self, *, user: User, workspace_id: uuid.UUID, shared: bool) -> bool:
        """Whether ``user`` may change their own tree in ``workspace_id``, or with ``shared`` its shared tree.

        Their own tree takes what a completion takes, no viewer role in the
        workspace or its organization. The shared tree takes an owner or admin
        of either.

        Raises:
            WorkspaceNotFoundError: ``user`` may not see the workspace.
        """
        workspace = await self._roles.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        if shared:
            return await self._roles.has_workspace_management_access(user=user, workspace=workspace)
        return await self._roles.may_contribute(user=user, workspace=workspace)
