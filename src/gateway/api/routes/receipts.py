"""Receipts: what each piece of work cost, where a piece of work is one branch of one repository.

`otari hook` reports which repository and branch a coding agent's session is
working in, and only where its user turned that on. The report is kept beside
the usage the session's requests leave, never on a usage row.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from gateway.api.deps import UsageServiceDep, verify_api_key_or_master_key
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.api.key_scopes import key_scope
from gateway.core.config import GatewayConfig
from gateway.core.feature import CoreFeature
from gateway.models.api_keys import APIKey
from gateway.schemas.usage_and_telemetry import TaskContextRecorded, TaskContextReport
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
