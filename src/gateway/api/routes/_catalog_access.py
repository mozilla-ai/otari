"""The model restrictions that bind a caller of the model catalog."""

import uuid

from fastapi import HTTPException, status

from gateway.api.deps._base import PortSessionDep, get_unit_of_work
from gateway.api.deps.routing import get_policy_model_access_service
from gateway.core.config import GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.services.merged_catalog_service import (
    CatalogModelAccess,
    catalog_access_workspace,
    may_inspect_policy_only_offerings,
)


async def load_catalog_model_access(
    db: PortSessionDep,
    config: GatewayConfig,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    workspace_id: uuid.UUID | None = None,
    anonymous: bool = False,
    include_policy_only: bool = False,
) -> CatalogModelAccess | None:
    """The restrictions of the workspace this caller dispatches from, or ``None`` where none bind it.

    ``include_policy_only`` is the management view of the grouped catalog, which
    keeps the offerings the workspace reserves for a policy so that an
    administrator can pick one as a candidate. It is refused to a caller that
    does not manage the workspace, rather than ignored, so no caller reads a
    listing that is not the one they asked for. Every other narrowing still applies.

    Read for the caller-facing reads alone. The selector index's rebuild and the
    management views build their catalog without it, so they keep every offering.
    A failed read propagates: it never stands in for an empty set of restrictions.
    """
    if include_policy_only:
        if anonymous or not await may_inspect_policy_only_offerings(
            db, auth=auth, session_identity=session_identity, workspace_id=workspace_id
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Listing reserved offerings needs management access to the workspace.",
            )
        return None
    scope = await catalog_access_workspace(
        db, auth=auth, session_identity=session_identity, workspace_id=workspace_id, anonymous=anonymous
    )
    if scope is None:
        return None
    grants = await get_policy_model_access_service(get_unit_of_work(db), config).load(scope)
    return CatalogModelAccess(grants=grants, workspace_id=scope) if grants.has_rules else None
