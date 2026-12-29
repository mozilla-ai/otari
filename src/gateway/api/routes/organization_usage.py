"""Scope is derived from the caller's active organization, and ``workspace_id`` can only narrow it,
never widen it.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from gateway.api.deps import CurrentIdentity, UsageServiceDep, WorkspaceAccessDep, verify_master_key
from gateway.api.routes.usage import (
    _API_KEY_MULTI_DESC,
    _COUNTS_DESC,
    _DIMENSIONS_DESC,
    _END_DESC,
    _ENDPOINT_DESC,
    _MAX_REQUEST_GROUPS,
    _MODEL_MULTI_DESC,
    _PAID_DESC,
    _PRICED_DESC,
    _PROVIDER_DESC,
    _REQUEST_GROUP_DESC,
    _SOURCE_DESC,
    _SOURCE_LABEL_DESC,
    _START_DESC,
    _STATUS_CODE_DESC,
    _STATUS_DESC,
    _TOOL_DESC,
    _USER_MULTI_DESC,
    _WORKSPACE_DESC,
    GroupByTag,
    TagFilter,
)
from gateway.core.sql import MAX_FILTER_VALUES, WorkspaceIds
from gateway.core.surface import Surface
from gateway.schemas.usage_and_telemetry import (
    Bucket,
    MemoryProviderUsage,
    SeriesGroupBy,
    SummaryDimension,
    ToolFilter,
    UsageCost,
    UsageCount,
    UsageEntry,
    UsageGroupedSeries,
    UsageSummary,
)
from gateway.services.usage_and_telemetry import UsageFilters, parse_tag_filters, resolve_window

router = APIRouter(
    prefix="/organizations/me/usage",
    tags=["organization-usage"],
    dependencies=[Depends(verify_master_key)],
)

SURFACE = Surface("organization_usage")


@router.get("")
async def list_organization_usage(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)] = None,
    status: str | None = Query(default=None, description=_STATUS_DESC),
    status_code: int | None = Query(default=None, description=_STATUS_CODE_DESC),
    model: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_MODEL_MULTI_DESC)] = None,
    endpoint: str | None = Query(default=None, description=_ENDPOINT_DESC),
    provider: str | None = Query(default=None, description=_PROVIDER_DESC),
    source: str | None = Query(default=None, description=_SOURCE_DESC),
    source_label: str | None = Query(default=None, description=_SOURCE_LABEL_DESC),
    tag: TagFilter = None,
    api_key_id: Annotated[
        list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_API_KEY_MULTI_DESC)
    ] = None,
    priced: bool | None = Query(default=None, description=_PRICED_DESC),
    tool: ToolFilter | None = Query(default=None, description=_TOOL_DESC),
    counts_toward_budget: bool | None = Query(default=None, description=_COUNTS_DESC),
    deployment_paid: bool | None = Query(default=None, description=_PAID_DESC),
    request_group_id: Annotated[
        list[str] | None, Query(max_length=_MAX_REQUEST_GROUPS, description=_REQUEST_GROUP_DESC)
    ] = None,
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[UsageEntry]:
    """List the caller's organization's usage logs, most recent first.

    The tenant-scoped counterpart of ``GET /api/v1/usage``: same filters, same bare
    JSON array, same separate ``/count`` for a paginator's total, confined to
    what the caller's membership lets them see. Scope is never a parameter here.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    filters = UsageFilters(
        start_date=start_date,
        end_date=end_date,
        user_id=user_id,
        status=status,
        status_code=status_code,
        model=model,
        endpoint=endpoint,
        provider=provider,
        source=source,
        source_label=source_label,
        tags=parse_tag_filters(tag),
        api_key_id=api_key_id,
        priced=priced,
        tool=tool,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        request_group_id=request_group_id,
        workspace_id=workspace_id,
    )
    return await usage.page(filters, scope, skip=skip, limit=limit)


@router.get("/count")
async def count_organization_usage(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)] = None,
    status: str | None = Query(default=None, description=_STATUS_DESC),
    status_code: int | None = Query(default=None, description=_STATUS_CODE_DESC),
    model: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_MODEL_MULTI_DESC)] = None,
    endpoint: str | None = Query(default=None, description=_ENDPOINT_DESC),
    provider: str | None = Query(default=None, description=_PROVIDER_DESC),
    source: str | None = Query(default=None, description=_SOURCE_DESC),
    source_label: str | None = Query(default=None, description=_SOURCE_LABEL_DESC),
    tag: TagFilter = None,
    api_key_id: Annotated[
        list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_API_KEY_MULTI_DESC)
    ] = None,
    priced: bool | None = Query(default=None, description=_PRICED_DESC),
    tool: ToolFilter | None = Query(default=None, description=_TOOL_DESC),
    counts_toward_budget: bool | None = Query(default=None, description=_COUNTS_DESC),
    deployment_paid: bool | None = Query(default=None, description=_PAID_DESC),
    request_group_id: Annotated[
        list[str] | None, Query(max_length=_MAX_REQUEST_GROUPS, description=_REQUEST_GROUP_DESC)
    ] = None,
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
) -> UsageCount:
    """Total rows matching these filters, within the caller's scope.

    Serves the paginator's "N of M" beside the list above, and is scoped the
    same way, so the total can never describe more rows than the list will show.

    Unlike the operator's ``GET /api/v1/usage/count``, ``counts_toward_budget=false``
    is not narrowed to imported rows here: that narrowing sizes the bulk mutations, and
    this surface has none. So this total keeps matching the list beside it.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    filters = UsageFilters(
        start_date=start_date,
        end_date=end_date,
        user_id=user_id,
        status=status,
        status_code=status_code,
        model=model,
        endpoint=endpoint,
        provider=provider,
        source=source,
        source_label=source_label,
        tags=parse_tag_filters(tag),
        api_key_id=api_key_id,
        priced=priced,
        tool=tool,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        request_group_id=request_group_id,
        workspace_id=workspace_id,
    )
    return UsageCount(total=await usage.count(filters, scope))


@router.get("/cost")
async def organization_usage_cost(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)] = None,
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
) -> UsageCost:
    """Total cost over the same bounded window and visible requests as the organization summary."""
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    start, end = resolve_window(start_date, end_date)
    filters = UsageFilters(start_date=start, end_date=end, user_id=user_id, workspace_id=workspace_id)
    cost, _ = await usage.cost_and_requests(filters, scope)
    return UsageCost(cost=cost)


@router.get("/summary")
async def organization_usage_summary(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)] = None,
    status: str | None = Query(default=None, description=_STATUS_DESC),
    status_code: int | None = Query(default=None, description=_STATUS_CODE_DESC),
    model: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_MODEL_MULTI_DESC)] = None,
    endpoint: str | None = Query(default=None, description=_ENDPOINT_DESC),
    provider: str | None = Query(default=None, description=_PROVIDER_DESC),
    source: str | None = Query(default=None, description=_SOURCE_DESC),
    source_label: str | None = Query(default=None, description=_SOURCE_LABEL_DESC),
    tag: TagFilter = None,
    api_key_id: Annotated[
        list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_API_KEY_MULTI_DESC)
    ] = None,
    priced: bool | None = Query(default=None, description=_PRICED_DESC),
    tool: ToolFilter | None = Query(default=None, description=_TOOL_DESC),
    counts_toward_budget: bool | None = Query(default=None, description=_COUNTS_DESC),
    deployment_paid: bool | None = Query(default=None, description=_PAID_DESC),
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
    bucket: Bucket = Query(default="day", description="Time-series granularity: 'hour' or 'day'"),
    dimensions: list[SummaryDimension] | None = Query(default=None, description=_DIMENSIONS_DESC),
    include_series: bool = Query(
        default=True, description="Set false to skip the time series and return an empty series"
    ),
    group_by_tag: GroupByTag = None,
) -> UsageSummary:
    """Aggregate spend, tokens and request volume for the caller's organization.

    Organization owners and admins see all usage in the organization. Everyone
    else sees their own usage across their workspaces plus all other usage in
    workspaces where they are an owner or admin. Members and viewers see only
    their own usage in each workspace they do not manage. The same scope applies
    to the log, count, series and user and API key breakdowns.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    filters = UsageFilters(
        start_date=start_date,
        end_date=end_date,
        user_id=user_id,
        status=status,
        status_code=status_code,
        model=model,
        endpoint=endpoint,
        provider=provider,
        source=source,
        source_label=source_label,
        tags=parse_tag_filters(tag),
        api_key_id=api_key_id,
        priced=priced,
        tool=tool,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        workspace_id=workspace_id,
    )
    return await usage.summary(
        filters, scope, bucket=bucket, dimensions=dimensions, group_by_tag=group_by_tag, include_series=include_series
    )


@router.get("/series")
async def organization_usage_series(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    group_by: SeriesGroupBy = Query(description="Dimension to split the series by"),
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    user_id: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_USER_MULTI_DESC)] = None,
    status: str | None = Query(default=None, description=_STATUS_DESC),
    status_code: int | None = Query(default=None, description=_STATUS_CODE_DESC),
    model: Annotated[list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_MODEL_MULTI_DESC)] = None,
    endpoint: str | None = Query(default=None, description=_ENDPOINT_DESC),
    provider: str | None = Query(default=None, description=_PROVIDER_DESC),
    source: str | None = Query(default=None, description=_SOURCE_DESC),
    source_label: str | None = Query(default=None, description=_SOURCE_LABEL_DESC),
    tag: TagFilter = None,
    api_key_id: Annotated[
        list[str] | None, Query(max_length=MAX_FILTER_VALUES, description=_API_KEY_MULTI_DESC)
    ] = None,
    priced: bool | None = Query(default=None, description=_PRICED_DESC),
    tool: ToolFilter | None = Query(default=None, description=_TOOL_DESC),
    counts_toward_budget: bool | None = Query(default=None, description=_COUNTS_DESC),
    deployment_paid: bool | None = Query(default=None, description=_PAID_DESC),
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
    bucket: Bucket = Query(default="day", description="Time-series granularity: 'hour' or 'day'"),
) -> UsageGroupedSeries:
    """Time series split by one dimension, for the caller's organization.

    The tenant-scoped counterpart of ``GET /api/v1/usage/series``, and kept in
    lockstep with the summary above for the reason that endpoint gives: the
    dashboard serializes one filter object for both, so a filter one of them
    ignored would make the stacked chart disagree with the tiles beside it.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    filters = UsageFilters(
        start_date=start_date,
        end_date=end_date,
        user_id=user_id,
        status=status,
        status_code=status_code,
        model=model,
        endpoint=endpoint,
        provider=provider,
        source=source,
        source_label=source_label,
        tags=parse_tag_filters(tag),
        api_key_id=api_key_id,
        priced=priced,
        tool=tool,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        workspace_id=workspace_id,
    )
    return await usage.grouped_series(filters, scope, bucket=bucket, group_by=group_by)


@router.get("/memory-providers")
async def organization_memory_provider_usage(
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    usage: UsageServiceDep,
    start_date: datetime | None = Query(default=None, description=_START_DESC),
    end_date: datetime | None = Query(default=None, description=_END_DESC),
    workspace_id: Annotated[uuid.UUID | None, Query(description=_WORKSPACE_DESC)] = None,
) -> MemoryProviderUsage:
    """What memory providers Otari does not run were asked for the caller's organization.

    One row per call Otari made to such a provider: recall, search, get, add, forget, confirm, flag and erase,
    counted with its outcome and timed. A call is priced only where the deployment's operator set the provider a
    rate, and only when the provider answered it; with no rate `cost` stays null rather than estimated. Otari's own
    memory makes no such calls. With no dates, the last 30 days.
    """
    scope = await access.readable_usage(user=identity, workspace_id=workspace_id)
    # A call records no caller, so a reader who is not an admin sees only the workspaces they manage.
    if scope.reader_id is not None:
        workspaces: WorkspaceIds = scope.managed_workspaces
    else:
        workspaces = scope.workspaces if scope.workspaces is not None else []
    return await usage.memory_providers(workspaces, start_date=start_date, end_date=end_date)
