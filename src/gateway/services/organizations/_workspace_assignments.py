import uuid

from gateway.models.organizations import WorkspaceAssignment


def workspace_id_of(assignment: WorkspaceAssignment) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(assignment.get("workspace_id")))
    except ValueError:
        return None
