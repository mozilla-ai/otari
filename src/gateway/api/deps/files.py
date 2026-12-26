"""Dependencies of the files domain that resolve who a request acts for."""

import uuid
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps.identity import CurrentIdentity
from gateway.api.deps.organizations import WorkspaceAccessDep
from gateway.core.database import get_db
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.services.files import FileScope, FileTreeAccess
from gateway.services.playground_service import resolve_playground_principal, resolve_playground_workspace

_SHARED_WRITERS_ONLY = "Only an owner or admin of the workspace or its organization may change its shared files"


def get_file_tree_access(workspaces: WorkspaceAccessDep) -> FileTreeAccess:
    """Build the files domain's write rule over the request's workspace checks."""
    return FileTreeAccess(workspaces)


FileTreeAccessDep = Annotated[FileTreeAccess, Depends(get_file_tree_access)]


async def get_session_file_scope(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    workspace_id: uuid.UUID | None = None,
    shared: bool = False,
) -> FileScope:
    """The tree a dashboard session reads in a workspace it belongs to.

    The person's own files, or with ``shared`` the workspace's, which every member reads. The
    workspace resolves as the Playground's does, so the person's files written with one of their
    keys in that workspace are the same files here.
    """
    resolved = await resolve_playground_workspace(db, identity=identity, workspace_id=workspace_id)
    return FileScope(user_id=str(identity.id), workspace_id=resolved, shared=shared)


async def get_session_file_writer_scope(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    access: FileTreeAccessDep,
    workspace_id: uuid.UUID | None = None,
    shared: bool = False,
) -> FileScope:
    """The same tree, for a write.

    The person's own tree takes someone who may run things in the workspace and has an owner row,
    which a dashboard identity gains on first use; it is staged on the request's session, so the
    write's own commit lands it. The shared tree is owned by no one and takes a workspace or
    organization owner or admin.
    """
    if shared:
        resolved = await resolve_playground_workspace(db, identity=identity, workspace_id=workspace_id)
        if not await access.writable(user=identity, workspace_id=resolved, shared=True):
            raise NotAuthorizedError(_SHARED_WRITERS_ONLY)
        return FileScope(user_id=str(identity.id), workspace_id=resolved, shared=True)
    principal = await resolve_playground_principal(db, identity=identity, workspace_id=workspace_id)
    return FileScope(user_id=principal.user_id, workspace_id=principal.workspace_id)


async def get_session_files_writable(
    identity: CurrentIdentity,
    access: FileTreeAccessDep,
    scope: Annotated[FileScope, Depends(get_session_file_scope)],
) -> bool:
    """Whether the session may change the tree it is reading, so the dashboard offers only what will work."""
    if scope.workspace_id is None:
        return False
    return await access.writable(user=identity, workspace_id=scope.workspace_id, shared=scope.shared)


SessionFileScopeDep = Annotated[FileScope, Depends(get_session_file_scope)]
SessionFileWriterScopeDep = Annotated[FileScope, Depends(get_session_file_writer_scope)]
SessionFilesWritableDep = Annotated[bool, Depends(get_session_files_writable)]
