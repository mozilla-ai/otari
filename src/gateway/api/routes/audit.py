import csv
import io
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import AwareDatetime

from gateway.api.deps import require_deployment_operator_or_absent, verify_master_key
from gateway.api.deps.audit import (
    AuditedOrganizationId,
    AuditServiceDep,
    build_audit_service,
    stream_audit_export,
)
from gateway.core.config import GatewayConfig
from gateway.core.feature import CoreFeature
from gateway.schemas.audit import (
    AUDIT_CSV_COLUMNS,
    AuditEventListPublic,
    audit_csv_row,
    audit_event_public,
)
from gateway.services.audit import run_audit_retention
from gateway.types.audit import AuditFilter, AuditQuery

_RETENTION_INTERVAL_S = 3600.0

organization_router = APIRouter(
    prefix="/organizations/me/audit-events", tags=["audit"], dependencies=[Depends(verify_master_key)]
)
admin_router = APIRouter(
    prefix="/admin/audit-events",
    tags=["audit"],
    dependencies=[Depends(verify_master_key), Depends(require_deployment_operator_or_absent)],
)


def _filter(
    workspace_id: Annotated[uuid.UUID | None, Query(description="Only changes in this workspace.")] = None,
    resource_type: Annotated[
        str | None, Query(description="Only changes to this kind of row, such as 'api_keys'.")
    ] = None,
    resource_id: Annotated[str | None, Query(description="Only changes to this row.")] = None,
    actor_user_id: Annotated[uuid.UUID | None, Query(description="Only changes this person made.")] = None,
    since: Annotated[AwareDatetime | None, Query(description="Only changes at or after this time.")] = None,
    until: Annotated[AwareDatetime | None, Query(description="Only changes before this time.")] = None,
    cursor: Annotated[int | None, Query(description="The previous page's next_cursor.")] = None,
) -> AuditFilter:
    return AuditFilter(
        workspace_id=workspace_id,
        resource_type=resource_type,
        resource_id=resource_id,
        actor_user_id=actor_user_id,
        since=since,
        until=until,
        before_id=cursor,
    )


FilterDep = Annotated[AuditFilter, Depends(_filter)]
Limit = Annotated[int, Query(ge=1, le=500, description="Events per page.")]


async def _csv(query: AuditQuery) -> AsyncIterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(AUDIT_CSV_COLUMNS)
    async for batch in stream_audit_export(query):
        for entry in batch:
            writer.writerow(audit_csv_row(entry))
        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate()
    if buffer.tell():
        yield buffer.getvalue()


def _csv_response(query: AuditQuery) -> StreamingResponse:
    return StreamingResponse(
        _csv(query),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="audit-events.csv"'},
    )


@organization_router.get("")
async def list_organization_audit_events(
    service: AuditServiceDep, organization_id: AuditedOrganizationId, narrowed: FilterDep, limit: Limit = 100
) -> AuditEventListPublic:
    """Who changed which key, budget, guardrail, member, policy or other audited setting in your
    organization, newest first. Organization owners and admins only.
    """
    page = await service.page(AuditQuery.organization(organization_id, narrowed), limit=limit)
    return AuditEventListPublic(data=[audit_event_public(e) for e in page.entries], next_cursor=page.next_cursor)


@organization_router.get("/export", response_class=StreamingResponse)
async def export_organization_audit_events(
    organization_id: AuditedOrganizationId, narrowed: FilterDep
) -> StreamingResponse:
    """Every matching audit event in your organization as CSV, newest first. Organization owners
    and admins only.
    """
    return _csv_response(AuditQuery.organization(organization_id, narrowed))


@admin_router.get("")
async def list_deployment_audit_events(
    service: AuditServiceDep,
    narrowed: FilterDep,
    organization_id: Annotated[uuid.UUID | None, Query(description="Only changes in this organization.")] = None,
    limit: Limit = 100,
) -> AuditEventListPublic:
    """Audit events in every organization, and deployment-wide ones, newest first. The deployment
    operator only.
    """
    page = await service.page(AuditQuery.deployment(narrowed, organization_id=organization_id), limit=limit)
    return AuditEventListPublic(data=[audit_event_public(e) for e in page.entries], next_cursor=page.next_cursor)


@admin_router.get("/export", response_class=StreamingResponse)
async def export_deployment_audit_events(
    narrowed: FilterDep,
    organization_id: Annotated[uuid.UUID | None, Query(description="Only changes in this organization.")] = None,
) -> StreamingResponse:
    """Every matching audit event on the deployment as CSV, newest first. The deployment operator only."""
    return _csv_response(AuditQuery.deployment(narrowed, organization_id=organization_id))


async def _retention(config: GatewayConfig) -> None:
    await run_audit_retention(
        build_audit_service, retention_days=config.audit_retention_days, interval=_RETENTION_INTERVAL_S
    )


FEATURE = CoreFeature(
    name="audit_log",
    surface=None,
    enabled=lambda config: True,
    routers=lambda config: (organization_router, admin_router),
    worker=_retention,
)
