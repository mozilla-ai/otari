"""Receipts: what each piece of work cost, where a piece of work is one branch of one repository.

`otari hook` reports which repository and branch a coding agent's session is
working in, and only where its user turned that on. The report is kept beside
the usage the session's requests leave, never on a usage row.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from gateway.api.deps import (
    CurrentIdentity,
    UsageServiceDep,
    WorkspaceAccessDep,
    verify_api_key_or_master_key,
    verify_master_key,
)
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.api.key_scopes import key_scope
from gateway.api.routes.usage import _END_DESC, _START_DESC, _USER_MULTI_DESC, _WORKSPACE_DESC
from gateway.core.config import GatewayConfig
from gateway.core.feature import CoreFeature
from gateway.core.sql import MAX_FILTER_VALUES
from gateway.core.surface import Surface
from gateway.models.api_keys import APIKey
from gateway.models.usage import TASK_BRANCH_MAX_LENGTH, TASK_REPO_MAX_LENGTH
from gateway.schemas.usage_and_telemetry import ReceiptDetail, ReceiptList, TaskContextRecorded, TaskContextReport
from gateway.services.usage_and_telemetry import TaskContextRetention, UsageScope
from gateway.types.key_scope import KeyScope

_RETENTION_INTERVAL_S = 3600.0

tasks_router = APIRouter(prefix="/agent-tasks", tags=["receipts"], dependencies=[Depends(verify_api_key_or_master_key)])


@tasks_router.post("", openapi_extra=key_scope(KeyScope.AGENTS_WRITE))
async def report_task_context(
    report: TaskContextReport,
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    usage: UsageServiceDep,
) -> TaskContextRecorded:
    """Say which repository and branch an agent's session is working in, so its spend can be added up by branch.

    `otari hook` sends this when a session starts and again when its branch
    changes, and only after `otari receipts on`. The session is the calling
    key's own: the report attaches to the session that key's user routes under
    the same id, and to no one else's. Sending the same report again changes
    nothing. It takes an API key, never the master key, which has no user to
    own a session.
    """
    api_key = auth[0]
    if api_key is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A task is reported with the API key its session routes with.")
    recorded = await usage.record_task_context(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id,
        api_key_id=api_key.id,
        session_id=report.session_id,
        repo=report.repo,
        branch=report.branch,
        observed_at=report.observed_at,
    )
    return TaskContextRecorded(recorded=recorded)


# Scoped like ``organization_usage``: the caller's membership decides which workspaces are read, ``workspace_id``
# narrows that and cannot widen it, and a workspace outside it answers 404.
router = APIRouter(prefix="/organizations/me/receipts", tags=["receipts"], dependencies=[Depends(verify_master_key)])

SURFACE = Surface("receipts")

_UserFilter = Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)]
_WorkspaceFilter = Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)]
_NO_WORKSPACE = "The caller cannot read `workspace_id`, or it does not exist."


@router.get("", responses={status.HTTP_404_NOT_FOUND: {"description": _NO_WORKSPACE}})
async def list_receipts(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: _UserFilter = None,
    workspace_id: _WorkspaceFilter = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> ReceiptList:
    """What each Git branch cost, dearest first, within what the caller's membership lets them see.

    A branch's cost is the usage of every agent session that reported working
    on it, from that report until the session's next one. What a session used
    before its first report counts toward its first branch. Usage outside a
    session, usage imported from elsewhere, and sessions that reported nothing
    are in no receipt, so the receipts need not add up to the spend. With no
    dates, the last 30 days. `has_more` says a further page follows this one.
    """
    scope = UsageScope(workspaces=await access.readable_workspaces(user=identity, workspace_id=workspace_id))
    return await usage.receipts(
        scope, start_date=start_date, end_date=end_date, user_ids=user_id, workspace_id=None, skip=skip, limit=limit
    )


@router.get(
    "/detail",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "No usage row in scope belongs to this branch, or the caller cannot read `workspace_id`."
        }
    },
)
async def read_receipt(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    repo: Annotated[str, Query(min_length=1, max_length=TASK_REPO_MAX_LENGTH)],
    branch: Annotated[str, Query(min_length=1, max_length=TASK_BRANCH_MAX_LENGTH)],
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: _UserFilter = None,
    workspace_id: _WorkspaceFilter = None,
) -> ReceiptDetail:
    """One branch's cost by model and by agent session, within what the caller's membership lets them see.

    A query parameter names the branch rather than a path segment, because a
    branch name holds slashes. A branch with no usage row in scope answers 404,
    whether or not it exists elsewhere; a branch whose usage cost nothing is
    still answered.
    """
    scope = UsageScope(workspaces=await access.readable_workspaces(user=identity, workspace_id=workspace_id))
    detail = await usage.receipt_detail(
        scope,
        repo=repo,
        branch=branch,
        start_date=start_date,
        end_date=end_date,
        user_ids=user_id,
        workspace_id=None,
    )
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No receipt for this branch.")
    return detail


async def _retention(config: GatewayConfig) -> None:
    # A context outlives no session it could belong to.
    await TaskContextRetention(
        get_usage_service, max_age_days=config.trace_session_max_age_days, interval=_RETENTION_INTERVAL_S
    ).run()


# Always on: the report is opt-in on the machine that sends it, and a deployment
# that stops taking reports still deletes the ones it holds.
RETENTION_FEATURE = CoreFeature(
    name="task_context_retention",
    surface=None,
    enabled=lambda config: True,
    routers=lambda config: (),
    worker=_retention,
)
