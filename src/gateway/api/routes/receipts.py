import uuid
from datetime import datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from gateway.api.deps import (
    CurrentIdentity,
    UsageServiceDep,
    WorkspaceAccessDep,
    get_config,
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
from gateway.schemas.usage_and_telemetry import (
    ReceiptDetail,
    ReceiptList,
    TaskBudgetState,
    TaskBudgetUpdate,
    TaskContextRecorded,
    TaskContextReport,
)
from gateway.services.usage_and_telemetry import TaskContextRetention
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


_Repo = Annotated[str, Query(min_length=1, max_length=TASK_REPO_MAX_LENGTH)]
_Branch = Annotated[str, Query(min_length=1, max_length=TASK_BRANCH_MAX_LENGTH)]
_Config = Annotated[GatewayConfig, Depends(get_config)]


def _budget_window(config: GatewayConfig) -> timedelta:
    # As far back as a session's reports are kept: older spend is in no receipt.
    return timedelta(days=config.trace_session_max_age_days)


def _budget_owner(auth: tuple[APIKey | None, bool]) -> tuple[uuid.UUID, str]:
    """The workspace and user a key's task budgets belong to."""
    api_key = auth[0]
    if api_key is None or api_key.user_id is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A task budget belongs to the user of an API key.")
    return api_key.workspace_id, api_key.user_id


# The scope the branch report takes: a key that may report a branch may read and set its budget.
@tasks_router.get("/budget", openapi_extra=key_scope(KeyScope.AGENTS_WRITE))
async def read_task_budget(
    repo: _Repo,
    branch: _Branch,
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    usage: UsageServiceDep,
    config: _Config,
) -> TaskBudgetState:
    """What the calling key's user means to spend on a branch, and what they have spent on it.

    `otari hook` shows the answer to the agent working on the branch, so it can
    plan inside the budget. The budget is the one the user set, else what three
    of four of their other branches in the repository cost at most, once five
    of them have a cost. It is advice: no request is refused for it. It takes an
    API key, never the master key, which has no user to own a budget.
    """
    workspace_id, user_id = _budget_owner(auth)
    return await usage.task_budget(
        workspace_id=workspace_id, user_id=user_id, repo=repo, branch=branch, window=_budget_window(config)
    )


@tasks_router.put("/budget", openapi_extra=key_scope(KeyScope.AGENTS_WRITE))
async def set_task_budget(
    update: TaskBudgetUpdate,
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    usage: UsageServiceDep,
    config: _Config,
) -> TaskBudgetState:
    """Set what the calling key's user means to spend on a branch, or remove it with a null `limit_usd`.

    Answers the budget then in force. A branch needs no session yet: the budget
    can be set before the work starts.
    """
    workspace_id, user_id = _budget_owner(auth)
    return await usage.set_task_budget(
        workspace_id=workspace_id,
        user_id=user_id,
        repo=update.repo,
        branch=update.branch,
        limit_usd=update.limit_usd,
        window=_budget_window(config),
    )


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
    config: _Config,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: _UserFilter = None,
    workspace_id: _WorkspaceFilter = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    with_budget: Annotated[
        bool, Query(description="Add the caller's own budget to each branch they worked on or set one for.")
    ] = False,
) -> ReceiptList:
    """What each Git branch cost, dearest first, within what the caller's membership lets them see.

    A branch's cost is the usage of every agent session that reported working
    on it, from that report until the session's next one. What a session used
    before its first report counts toward its first branch. Usage outside a
    session, usage imported from elsewhere, and sessions that reported nothing
    are in no receipt, so the receipts need not add up to the spend. With no
    dates, the last 30 days. `has_more` says a further page follows this one.

    `with_budget` adds the caller's own budget to each branch they worked on or
    set a budget for, whoever else the row counts. A budget counts the caller's
    spend on the branch as far back as reports are kept, so it need not match
    the row's cost.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    return await usage.receipts(
        scope,
        start_date=start_date,
        end_date=end_date,
        user_ids=user_id,
        workspace_id=None,
        skip=skip,
        limit=limit,
        budget_user_id=str(identity.id) if with_budget else None,
        budget_window=_budget_window(config),
    )


@router.put(
    "/budget",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The caller reported this branch in no workspace in scope, or cannot read `workspace_id`."
        }
    },
)
async def set_own_task_budget(
    update: TaskBudgetUpdate,
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    config: _Config,
    workspace_id: _WorkspaceFilter = None,
) -> TaskBudgetState:
    """Set what the caller means to spend on one of their own branches, or remove it with a null `limit_usd`.

    The budget is the caller's alone: nobody sets one for someone else. It is
    kept in the workspace the caller last reported the branch in, which is
    where their agent reads it.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    state = await usage.set_own_task_budget(
        scope,
        user_id=str(identity.id),
        repo=update.repo,
        branch=update.branch,
        limit_usd=update.limit_usd,
        window=_budget_window(config),
    )
    if state is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No session of yours reported this branch.")
    return state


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
    repo: _Repo,
    branch: _Branch,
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
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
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
    await TaskContextRetention(
        get_usage_service, max_age_days=config.trace_session_max_age_days, interval=_RETENTION_INTERVAL_S
    ).run()


# Always on: a deployment that stops taking reports must still delete the ones it holds.
RETENTION_FEATURE = CoreFeature(
    name="task_context_retention",
    surface=None,
    enabled=lambda config: True,
    routers=lambda config: (),
    worker=_retention,
)
