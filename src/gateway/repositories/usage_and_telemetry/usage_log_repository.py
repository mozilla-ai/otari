import functools
import math
import operator
import uuid
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Never, cast

from sqlalchemy import (
    BigInteger,
    ColumnElement,
    Integer,
    Select,
    String,
    and_,
    bindparam,
    case,
    delete,
    func,
    null,
    or_,
    select,
    tuple_,
    union_all,
    update,
)
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal as sa_literal
from sqlalchemy import literal_column as sa_literal_column
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.selectable import Subquery

from gateway.core.metered_pricing import ChargeLine
from gateway.core.sql import UsageScope as UsageScope
from gateway.core.sql import (
    bucket_expr,
    canonical_bucket,
    dialect_name,
    match_any,
    utc_bound,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import MIN_THROUGHPUT_TOKENS
from gateway.models.usage import ROLLUP_NO_STATUS_CODE, ROLLUP_NONE, SERVED_HERE_SLUG, SIDE_CALL_ENDPOINTS, UsageLog
from gateway.repositories.base_repository import BaseRepository
from gateway.schemas.usage_and_telemetry import (
    ANY_TOOL,
    GATEWAY_TOOL_NAMES,
    TOOL_METER_NAMESPACE,
    Bucket,
    UsageGroupedSeriesPoint,
    UsageGroupRow,
    UsageSeriesPoint,
    UsageToolRow,
    UsageTotals,
)

# absorbed is an attempt a later one recovered from, so counting it would count one request twice.
_REQUEST_STATUSES = ("success", "error", "incomplete")

# Bounds the bind parameters (a dozen a read) of one speed statement on an organization with many
# workspaces.
_SPEED_READS_PER_STATEMENT = 200


@dataclass(frozen=True)
class SessionTotals:
    """What one session's requests used. ``cost`` is None where some request of it has no cost."""

    session: str
    requests: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost: Decimal | None


@dataclass(frozen=True)
class EndpointTotals:
    """The calls to one endpoint on one model, and the tokens they used."""

    endpoint: str
    model: str
    provider: str | None
    calls: int
    input_tokens: int
    output_tokens: int


def new_usage_row(
    *,
    workspace_id: uuid.UUID,
    api_key_id: str | None,
    user_id: str,
    model: str,
    provider: str | None,
    endpoint: str,
    status: str,
    latency_ms: int,
    counts_toward_budget: bool,
    request_group_id: str,
    error_message: str | None = None,
    error_code: str | None = None,
    error_reason: str | None = None,
    status_code: int | None = None,
    cost: Decimal | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    deployment_paid: bool = False,
    requested_model: str | None = None,
    cache_read_tokens: int | None = None,
    enclave_attestation: dict[str, Any] | None = None,
    source_label: str | None = None,
) -> UsageLog:
    return UsageLog(
        id=str(uuid.uuid4()),
        timestamp=datetime.now(UTC),
        workspace_id=workspace_id,
        api_key_id=api_key_id,
        user_id=user_id,
        model=model,
        provider=provider,
        endpoint=endpoint,
        status=status,
        latency_ms=latency_ms,
        counts_toward_budget=counts_toward_budget,
        request_group_id=request_group_id,
        error_message=error_message,
        error_code=error_code,
        error_reason=error_reason,
        status_code=status_code,
        cost=cost,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        deployment_paid=deployment_paid,
        requested_model=requested_model,
        cache_read_tokens=cache_read_tokens,
        enclave_attestation=enclave_attestation,
        source_label=source_label,
    )


def settled_job_row(
    *,
    workspace_id: uuid.UUID,
    api_key_id: str | None,
    user_id: str,
    model: str,
    provider: str,
    endpoint: str,
    counts_toward_budget: bool,
    deployment_paid: bool,
    cost: Decimal | None,
    billing_meters: dict[str, int | float] | None,
    pricing_breakdown: list[ChargeLine] | None,
    pricing_source: str | None,
    pricing_reference: str | None,
    pricing_effective_at: datetime | None,
) -> UsageLog:
    now = datetime.now(UTC)
    return UsageLog(
        id=str(uuid.uuid4()),
        timestamp=now,
        workspace_id=workspace_id,
        api_key_id=api_key_id,
        user_id=user_id,
        model=model,
        provider=provider,
        endpoint=endpoint,
        status="success",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        cost=cost,
        calculated_at=now if cost is not None else None,
        billing_meters=billing_meters,
        pricing_breakdown=pricing_breakdown,
        pricing_source=pricing_source,
        pricing_reference=pricing_reference,
        pricing_effective_at=pricing_effective_at,
    )


@dataclass(frozen=True)
class ServedTraffic:
    """model is the provider's own id, or a whole selector on a row written before provider was
    recorded.
    """

    provider: str | None
    model: str
    policy_name: str | None
    api_key_id: str | None
    requests: int
    fell_back: int


@dataclass(frozen=True)
class SpeedSample:
    """ttft_ms is null on a request that did not stream."""

    provider: str | None
    model: str
    ttft_ms: int | None
    latency_ms: int
    completion_tokens: int | None


@dataclass(frozen=True)
class UsageFilters:
    start_date: datetime | None = None
    end_date: datetime | None = None
    user_id: list[str] | None = None
    status: str | None = None
    status_code: int | None = None
    model: list[str] | None = None
    endpoint: str | None = None
    provider: str | None = None
    source: str | None = None
    source_label: str | None = None
    tags: Mapping[str, list[str]] = field(default_factory=dict)
    api_key_id: list[str] | None = None
    priced: bool | None = None
    tool: str | None = None
    counts_toward_budget: bool | None = None
    deployment_paid: bool | None = None
    request_group_id: list[str] | None = None
    workspace_id: uuid.UUID | None = None


@dataclass(frozen=True)
class RequestRows:
    row_count: int
    cost: Decimal | None
    priced_rows: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    served: int
    errors: int
    incomplete: int
    tool_cost: Decimal | None
    tool_costed_rows: int


@dataclass(frozen=True)
class SummaryAggregates:
    totals: UsageTotals
    groups: dict[str, list[UsageGroupRow]]


_GROUP_COLUMNS: dict[str, Any] = {
    "model": UsageLog.model,
    "user": UsageLog.user_id,
    "api_key": UsageLog.api_key_id,
    "source": UsageLog.source,
    "source_label": UsageLog.source_label,
    "endpoint": UsageLog.endpoint,
    "provider": UsageLog.provider,
}


def usage_conditions(filters: UsageFilters, scope: UsageScope, dialect: str) -> list[ColumnElement[bool]]:
    """Bounds are pinned to UTC: an offset-less bound would resolve against the process's local
    timezone and size a different set per deployment.
    """
    conditions = scope.conditions(UsageLog.workspace_id, UsageLog.user_id, UsageLog.api_key_id)
    if filters.workspace_id is not None:
        conditions.append(UsageLog.workspace_id == filters.workspace_id)
    if filters.start_date is not None:
        conditions.append(UsageLog.timestamp >= utc_bound(filters.start_date))
    if filters.end_date is not None:
        conditions.append(UsageLog.timestamp < utc_bound(filters.end_date))
    if filters.user_id:
        conditions.append(match_any(UsageLog.user_id, filters.user_id))
    if filters.status is not None:
        conditions.append(UsageLog.status == filters.status)
    if filters.status_code is not None:
        conditions.append(UsageLog.status_code == filters.status_code)
        if filters.status is None:
            # Only a failure carries a status code, so a bare code filter stays error-scoped and
            # uses the (status, timestamp) index; an explicit status wins.
            conditions.append(UsageLog.status == "error")
    if filters.model:
        conditions.append(match_any(UsageLog.model, filters.model))
    if filters.endpoint is not None:
        conditions.append(UsageLog.endpoint == filters.endpoint)
    if filters.provider is not None:
        conditions.append(UsageLog.provider == filters.provider)
    if filters.source is not None:
        conditions.append(UsageLog.source == filters.source)
    if filters.source_label is not None:
        conditions.append(UsageLog.source_label == filters.source_label)
    conditions.extend(match_any(_tag_expr(key, dialect), values) for key, values in filters.tags.items())
    if filters.api_key_id:
        conditions.append(match_any(UsageLog.api_key_id, filters.api_key_id))
    if filters.request_group_id:
        # A one-id lookup stays an equality test so it uses the index like a single-row fetch; IN is
        # for the dashboard's batched page lookup.
        conditions.append(match_any(UsageLog.request_group_id, filters.request_group_id))
    if filters.priced is True:
        conditions.append(~needs_pricing_expr())
    elif filters.priced is False:
        conditions.append(needs_pricing_expr())
    if filters.tool is not None:
        conditions.append(_tool_used_expr(filters.tool, dialect))
    if filters.counts_toward_budget is not None:
        conditions.append(UsageLog.counts_toward_budget.is_(filters.counts_toward_budget))
    if filters.deployment_paid is not None:
        conditions.append(UsageLog.deployment_paid.is_(filters.deployment_paid))
    return conditions


def deployment_paid_cost_expr() -> Any:
    return func.coalesce(UsageLog.deployment_paid_cost, case((UsageLog.deployment_paid, UsageLog.cost), else_=None))


def _tag_expr(key: str, dialect_name: str) -> Any:
    """Tag values are read from the object's members by name, because SQLite's json_extract and
    Postgres' #>> parse a key's text differently.
    """
    return sa_cast(_tag_members(key, dialect_name).correlate(UsageLog).scalar_subquery(), String)


def _tag_members(key: str, dialect_name: str) -> Any:
    if dialect_name == "postgresql":
        # A row with no tags holds SQL NULL, and Postgres rejects every JSON value short of an
        # object, so members are read only of an object.
        tags = sa_cast(UsageLog.tags, JSONB)
        members = func.jsonb_each_text(case((func.jsonb_typeof(tags) == "object", tags), else_=None))
    else:
        # json_each() reads a NULL or a scalar as no members, so nothing to guard.
        members = func.json_each(UsageLog.tags)
    valued = members.table_valued("key", "value")
    return select(sa_literal_column("value")).select_from(valued).where(valued.c.key == sa_literal(key))


def _request_count_expr(status_filter: str | None = None) -> Any:
    """Absorbed rows describe attempts within a counted request, so a plain count() would inflate
    volume; filtering to absorbed counts rows instead.
    """
    if status_filter == "absorbed":
        return func.count()
    return func.coalesce(func.sum(case((UsageLog.status != "absorbed", 1), else_=0)), 0)


def billed_expr(meter: str, fallback: Any) -> Any:
    """Providers disagree on whether cache tokens are counted inside prompt_tokens, so
    billing_meters is preferred, falling back to the raw column.
    """
    return func.coalesce(UsageLog.billing_meters[meter].as_integer(), fallback, 0)


def needs_pricing_expr() -> ColumnElement[bool]:
    """A row whose cost came only from tool calls with no token meters still needs pricing; a cost
    with no meters at all was priced before meters existed.
    """
    token_metered = UsageLog.billing_meters["total_input_tokens"].as_integer().is_not(None)
    tool_charged = UsageLog.billing_meters[TOOL_METER_NAMESPACE].as_string().is_not(None)
    return or_(UsageLog.cost.is_(None), and_(tool_charged, ~token_metered))


def _tool_calls_expr(tool: str) -> Any:
    return UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "billed")].as_integer()


def _tool_cost_expr(tool: str) -> Any:
    """pricing_breakdown is a JSON array with tool lines after the token ones, so the cost is
    rebuilt from the meter count and rate.
    """
    return _tool_calls_expr(tool) * _tool_unit_rate_expr(tool)


def _tool_unit_rate_expr(tool: str) -> Any:
    """Stored per row so a historical row keeps the rate it was billed at after the operator changes
    the price.
    """
    return func.coalesce(
        UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "unit_rate")].as_float(),
        0.0,
    )


def _tool_namespace(dialect: str) -> ColumnElement[str]:
    # The partial index and the speed query's statistics both need a literal key, even on a generic prepared plan.
    key = sa_literal_column(f"'{TOOL_METER_NAMESPACE}'") if dialect == "postgresql" else TOOL_METER_NAMESPACE
    return cast("ColumnElement[str]", UsageLog.billing_meters[key].as_string())


def _tool_used_expr(tool: str, dialect: str) -> ColumnElement[bool]:
    # A named tool's nested path alone does not imply the partial index predicate to PostgreSQL.
    if tool == ANY_TOOL:
        return _tool_namespace(dialect).is_not(None)
    billed = _tool_calls_expr(tool).is_not(None)
    if dialect == "postgresql":
        return and_(_tool_namespace(dialect).is_not(None), billed)
    return cast("ColumnElement[bool]", billed)


def _billed_input_sum() -> Any:
    return func.coalesce(func.sum(billed_expr("total_input_tokens", UsageLog.prompt_tokens)), 0)


def _billed_output_sum() -> Any:
    return func.coalesce(func.sum(billed_expr("completion_tokens", UsageLog.completion_tokens)), 0)


def _totals_aggregates(status_filter: str | None) -> list[Any]:
    return [
        func.coalesce(func.sum(UsageLog.cost), 0.0).label("cost"),
        func.coalesce(func.sum(UsageLog.prompt_tokens), 0).label("prompt_tokens"),
        func.coalesce(func.sum(UsageLog.completion_tokens), 0).label("completion_tokens"),
        func.coalesce(func.sum(UsageLog.total_tokens), 0).label("total_tokens"),
        func.coalesce(func.sum(UsageLog.cache_read_tokens), 0).label("cache_read_tokens"),
        func.coalesce(func.sum(UsageLog.cache_write_tokens), 0).label("cache_write_tokens"),
        func.coalesce(func.sum(UsageLog.cache_write_1h_tokens), 0).label("cache_write_1h_tokens"),
        _request_count_expr(status_filter).label("request_count"),
        func.coalesce(func.sum(case((UsageLog.status == "error", 1), else_=0)), 0).label("error_count"),
        # Averaged over requests, not attempts: an absorbed row's time on a candidate that did not
        # serve would make a recovering policy look slower.
        func.avg(case((UsageLog.status != "absorbed", UsageLog.latency_ms))).label("avg_latency_ms"),
        func.coalesce(
            func.sum(case(((UsageLog.status == "success") & needs_pricing_expr(), 1), else_=0)),
            0,
        ).label("unpriced_requests"),
        _billed_input_sum().label("billed_input_tokens"),
        _billed_output_sum().label("billed_output_tokens"),
        func.coalesce(func.sum(UsageLog.reasoning_tokens), 0).label("reasoning_tokens"),
        func.coalesce(func.sum(deployment_paid_cost_expr()), 0.0).label("deployment_paid_cost"),
    ]


def totals_from_mapping(row: RowMapping) -> UsageTotals:
    avg_latency = row["avg_latency_ms"]
    return UsageTotals(
        cost=float(row["cost"]),
        prompt_tokens=int(row["prompt_tokens"]),
        completion_tokens=int(row["completion_tokens"]),
        total_tokens=int(row["total_tokens"]),
        cache_read_tokens=int(row["cache_read_tokens"]),
        cache_write_tokens=int(row["cache_write_tokens"]),
        cache_write_1h_tokens=int(row["cache_write_1h_tokens"]),
        request_count=int(row["request_count"]),
        error_count=int(row["error_count"]),
        avg_latency_ms=float(avg_latency) if avg_latency is not None else None,
        unpriced_requests=int(row["unpriced_requests"]),
        billed_input_tokens=int(row["billed_input_tokens"]),
        billed_output_tokens=int(row["billed_output_tokens"]),
        reasoning_tokens=int(row["reasoning_tokens"]),
        deployment_paid_cost=float(row["deployment_paid_cost"]),
    )


def session_usage(filters: UsageFilters, scope: UsageScope, dialect: str) -> Subquery:
    return (
        select(
            UsageLog.workspace_id.label("workspace_id"),
            UsageLog.source_label.label("trace_id"),
            UsageLog.timestamp.label("at"),
            UsageLog.model.label("model"),
            UsageLog.user_id.label("user_id"),
            UsageLog.cost.label("cost"),
            (
                func.coalesce(billed_expr("total_input_tokens", UsageLog.prompt_tokens), 0)
                + func.coalesce(billed_expr("completion_tokens", UsageLog.completion_tokens), 0)
            ).label("tokens"),
            case((UsageLog.status != "absorbed", 1), else_=0).label("requests"),
        )
        .where(
            *usage_conditions(filters, scope, dialect),
            UsageLog.source == SERVED_HERE_SLUG,
            UsageLog.source_label.is_not(None),
        )
        .subquery("session_usage")
    )


HOUR_S = 3600


def usage_hour(dialect: str) -> Any:
    """Hours since the Unix epoch of a usage row's timestamp, in UTC, as an integer."""
    if dialect == "sqlite":
        # Seconds dropped first: SQLite's ``strftime('%s')`` rounds a fractional
        # second up on some versions, which would put :59:59.999999 in the next hour.
        minute = func.strftime("%Y-%m-%d %H:%M:00", UsageLog.timestamp)
        seconds = sa_cast(func.strftime("%s", minute), Integer)
        # SQLite's integer division truncates toward zero, so a time before 1970 is floored by hand.
        return (seconds - (seconds % HOUR_S + HOUR_S) % HOUR_S) // HOUR_S
    return sa_cast(func.floor(func.extract("epoch", UsageLog.timestamp) / HOUR_S), BigInteger)


def hour_of(timestamp: datetime) -> int:
    """The hour ``usage_hour`` gives a row with this timestamp, for a row already in hand."""
    return math.floor(cast(datetime, utc_bound(timestamp)).timestamp()) // HOUR_S


def _sum(expr: Any, zero: Any = 0) -> Any:
    return func.coalesce(func.sum(expr), zero)


# The columns that tell one cell from another; every other ``usage_hourly`` column is a sum.
CELL_KEY = (
    "workspace_id",
    "hour",
    "cell_key",
    "model",
    "provider",
    "user_id",
    "api_key_id",
    "source",
    "endpoint",
    "status",
    "status_code",
    "counts_toward_budget",
    "deployment_paid",
)


def _cell_key(dialect: str, values: Sequence[Any]) -> Any:
    """``values`` as one string, each prefixed by its length so no two sets of values join alike."""
    parts: list[Any] = []
    for value in values:
        text = sa_cast(value, String)
        parts.extend([sa_cast(func.length(text), String), sa_literal(":"), text])
    joined = functools.reduce(operator.add, parts)
    return func.md5(joined) if dialect == "postgresql" else joined


def usage_cells(
    dialect: str,
    *,
    by_ids: bool = False,
    start: datetime | None = None,
    end: datetime | None = None,
    workspace_ids: Collection[uuid.UUID] | None = None,
    conditions: Sequence[ColumnElement[bool]] = (),
    keyed: bool = True,
) -> Select[Any]:
    """The matching usage rows summed by their ``usage_hourly`` cell, labeled as its columns, in key order.

    Absent key values read as the rollup's stand-ins, and every measure is a plain
    sum of the per-row expressions the summaries read, so a cell built here and a
    summary over the same rows agree. Ordered so two writers upserting overlapping
    cells lock them in the same order rather than deadlocking on each other.
    ``by_ids`` matches the rows whose ids are bound as ``ids`` at execution, and
    ``keyed=False`` leaves out ``cell_key``, which only a write needs.
    """
    described: list[tuple[str, Any]] = [
        ("model", func.coalesce(UsageLog.model, ROLLUP_NONE)),
        ("provider", func.coalesce(UsageLog.provider, ROLLUP_NONE)),
        ("user_id", func.coalesce(UsageLog.user_id, ROLLUP_NONE)),
        ("api_key_id", func.coalesce(UsageLog.api_key_id, ROLLUP_NONE)),
        ("source", UsageLog.source),
        ("endpoint", func.coalesce(UsageLog.endpoint, ROLLUP_NONE)),
        ("status", UsageLog.status),
        ("status_code", func.coalesce(UsageLog.status_code, ROLLUP_NO_STATUS_CODE)),
        ("counts_toward_budget", UsageLog.counts_toward_budget),
        ("deployment_paid", UsageLog.deployment_paid),
    ]
    key: list[tuple[str, Any]] = [
        ("workspace_id", UsageLog.workspace_id),
        ("hour", usage_hour(dialect)),
        *([("cell_key", _cell_key(dialect, [expr for _, expr in described]))] if keyed else []),
        *described,
    ]
    measures: list[tuple[str, Any]] = [
        ("rows", func.count()),
        ("cost", _sum(UsageLog.cost, 0.0)),
        ("prompt_tokens", _sum(UsageLog.prompt_tokens)),
        ("completion_tokens", _sum(UsageLog.completion_tokens)),
        ("total_tokens", _sum(UsageLog.total_tokens)),
        ("cache_read_tokens", _sum(UsageLog.cache_read_tokens)),
        ("cache_write_tokens", _sum(UsageLog.cache_write_tokens)),
        ("cache_write_1h_tokens", _sum(UsageLog.cache_write_1h_tokens)),
        ("reasoning_tokens", _sum(UsageLog.reasoning_tokens)),
        ("billed_input_tokens", _sum(billed_expr("total_input_tokens", UsageLog.prompt_tokens))),
        ("billed_output_tokens", _sum(billed_expr("completion_tokens", UsageLog.completion_tokens))),
        ("billed_cache_read_tokens", _sum(billed_expr("cache_read_tokens", UsageLog.cache_read_tokens))),
        ("billed_cache_write_tokens", _sum(billed_expr("cache_write_tokens", UsageLog.cache_write_tokens))),
        ("latency_ms_sum", _sum(UsageLog.latency_ms)),
        ("latency_ms_count", func.count(UsageLog.latency_ms)),
        ("needs_pricing", _sum(case((needs_pricing_expr(), 1), else_=0))),
        ("deployment_paid_cost", _sum(deployment_paid_cost_expr(), 0.0)),
    ]
    where = list(conditions)
    if by_ids:
        where.append(UsageLog.id.in_(bindparam("ids", expanding=True)))
    if start is not None:
        where.append(UsageLog.timestamp >= start)
    if end is not None:
        where.append(UsageLog.timestamp < end)
    if workspace_ids is not None:
        where.append(UsageLog.workspace_id.in_(list(workspace_ids)))
    group = [expr for _, expr in key]
    return (
        select(*(expr.label(name) for name, expr in [*key, *measures])).where(*where).group_by(*group).order_by(*group)
    )


def group_hours(rows: Iterable[Any]) -> dict[uuid.UUID, list[int]]:
    """``(workspace_id, hour)`` pairs gathered per workspace."""
    hours: dict[uuid.UUID, list[int]] = defaultdict(list)
    for workspace_id, hour in rows:
        hours[workspace_id].append(int(hour))
    return dict(hours)


class UsageLogRepository(BaseRepository[UsageLog, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, UsageLog)

    async def hours_by_workspace(
        self, *, user_ids: Collection[str] | None = None, conditions: Sequence[ColumnElement[bool]] = ()
    ) -> dict[uuid.UUID, list[int]]:
        """Per workspace, the hours holding a usage row of these users or matching ``conditions``."""
        where = list(conditions)
        if user_ids is not None:
            if not user_ids:
                return {}
            where.append(UsageLog.user_id.in_(list(user_ids)))
        hour = usage_hour(dialect_name(self.db))
        rows = await self.db.execute(
            select(UsageLog.workspace_id, hour).where(*where).group_by(UsageLog.workspace_id, hour)
        )
        return group_hours(rows.all())

    async def oldest_hour(self) -> int | None:
        """The hour of the oldest usage row, or None when there is none."""
        # SQLite hands the instant back without its offset, so it is pinned to UTC
        # before it is read as seconds.
        oldest = utc_bound((await self.db.execute(select(func.min(UsageLog.timestamp)))).scalar_one_or_none())
        if oldest is None:
            return None
        return hour_of(oldest)

    async def add(self, row: UsageLog) -> None:
        self.db.add(row)
        await self.db.flush()

    async def record_side_call(
        self,
        *,
        workspace_id: uuid.UUID,
        api_key_id: str | None,
        model: str,
        provider: str | None,
        endpoint: str,
        succeeded: bool,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int,
    ) -> None:
        """Stage one model call the gateway made on its own account, outside any request's budget.

        Recorded so a workspace sees what the calls made on its behalf cost in tokens, with no
        cost of its own: pricing it, and holding it against a budget, is the deployment's choice.
        """
        total = (
            None
            if prompt_tokens is None and completion_tokens is None
            else (prompt_tokens or 0) + (completion_tokens or 0)
        )
        self.db.add(
            UsageLog(
                id=str(uuid.uuid4()),
                workspace_id=workspace_id,
                api_key_id=api_key_id,
                timestamp=datetime.now(UTC),
                model=model,
                provider=provider,
                endpoint=endpoint,
                counts_toward_budget=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total,
                status="success" if succeeded else "error",
                latency_ms=latency_ms,
            )
        )
        await self.db.flush()

    async def session_totals(
        self, workspace_id: uuid.UUID, *, since: datetime, until: datetime, excluding_endpoints: str
    ) -> list[SessionTotals]:
        """What each session's requests served here in the window used, by the session's trace id.

        Requests that name no session are left out, as are rows whose endpoint starts with
        ``excluding_endpoints``. Input counts cached tokens once, whichever convention the row was recorded under.
        """
        cached = func.coalesce(UsageLog.cache_read_tokens, 0) + func.coalesce(UsageLog.cache_write_tokens, 0)
        input_tokens = func.coalesce(UsageLog.prompt_tokens, 0) + case(
            (UsageLog.cache_tokens_in_prompt.is_(False), cached), else_=0
        )
        result = await self.db.execute(
            select(
                UsageLog.source_label,
                func.count(),
                func.sum(input_tokens),
                func.sum(func.coalesce(UsageLog.completion_tokens, 0)),
                func.sum(func.coalesce(UsageLog.cache_read_tokens, 0)),
                func.sum(UsageLog.cost),
                func.count(UsageLog.cost),
            )
            .where(
                UsageLog.workspace_id == workspace_id,
                UsageLog.source == SERVED_HERE_SLUG,
                UsageLog.source_label.is_not(None),
                UsageLog.status.in_(_REQUEST_STATUSES),
                UsageLog.timestamp >= since,
                UsageLog.timestamp < until,
                ~UsageLog.endpoint.startswith(excluding_endpoints),
            )
            .group_by(UsageLog.source_label)
        )
        return [
            SessionTotals(
                session=str(label),
                requests=int(count),
                input_tokens=int(inputs or 0),
                output_tokens=int(outputs or 0),
                cache_read_tokens=int(cache_reads or 0),
                # Unknown where any of its rows has no cost, as for a model with no price.
                cost=Decimal(cost) if cost is not None and priced == count else None,
            )
            for label, count, inputs, outputs, cache_reads, cost, priced in result.all()
        ]

    async def endpoint_totals(
        self, workspace_id: uuid.UUID, *, since: datetime, until: datetime, endpoints: str
    ) -> list[EndpointTotals]:
        """The calls in the window whose endpoint starts with ``endpoints``, by endpoint, model and provider."""
        result = await self.db.execute(
            select(
                UsageLog.endpoint,
                UsageLog.model,
                UsageLog.provider,
                func.count(),
                func.sum(func.coalesce(UsageLog.prompt_tokens, 0)),
                func.sum(func.coalesce(UsageLog.completion_tokens, 0)),
            )
            .where(
                UsageLog.workspace_id == workspace_id,
                UsageLog.timestamp >= since,
                UsageLog.timestamp < until,
                UsageLog.endpoint.startswith(endpoints),
            )
            .group_by(UsageLog.endpoint, UsageLog.model, UsageLog.provider)
        )
        return [
            EndpointTotals(
                endpoint=endpoint,
                model=model,
                provider=provider,
                calls=int(count),
                input_tokens=int(inputs or 0),
                output_tokens=int(outputs or 0),
            )
            for endpoint, model, provider, count, inputs, outputs in result.all()
        ]

    async def delete_rows(self, conditions: Sequence[ColumnElement[bool]]) -> list[tuple[uuid.UUID, int]]:
        """Delete the rows matching ``conditions``, giving each deleted row's workspace and hour.

        Read from the rows the statement itself removed, so a row another transaction
        committed after the selection was read still has its hour rebuilt.
        """
        hour = usage_hour(dialect_name(self.db))
        deleted = await self.db.execute(
            delete(UsageLog).where(*conditions).returning(UsageLog.workspace_id, hour.label("hour"))
        )
        return [(row[0], int(row[1])) for row in deleted.all()]

    async def reassign_owner(self, user_ids: Collection[str], to_user_id: str) -> None:
        """The caller's tags, session label, provider-facing end-user identifier and upstream error
        text are cleared; counts and costs stay.
        """
        if not user_ids:
            return
        await self.db.execute(
            update(UsageLog)
            .where(UsageLog.user_id.in_(list(user_ids)))
            .values(user_id=to_user_id, tags=None, source_label=None, safety_identifier=None, error_message=None)
            .execution_options(synchronize_session=False)
        )

    async def add_many(self, rows: list[UsageLog]) -> None:
        if not rows:
            return
        self.db.add_all(rows)
        await self.db.flush()

    async def served_traffic(self, *, scope: UsageScope, since: datetime) -> list[ServedTraffic]:
        """Imported usage is left out, because it was never served here."""
        fell_back = func.sum(case((and_(UsageLog.status == "success", UsageLog.attempt_position > 1), 1), else_=0))
        stmt = (
            select(
                UsageLog.provider,
                UsageLog.model,
                UsageLog.policy_name,
                UsageLog.api_key_id,
                func.count().label("requests"),
                func.coalesce(fell_back, 0).label("fell_back"),
            )
            .where(
                *scope.conditions(UsageLog.workspace_id, UsageLog.user_id, UsageLog.api_key_id),
                UsageLog.source == SERVED_HERE_SLUG,
                UsageLog.status.in_(_REQUEST_STATUSES),
                UsageLog.timestamp >= since,
            )
            .group_by(UsageLog.provider, UsageLog.model, UsageLog.policy_name, UsageLog.api_key_id)
        )
        return [
            ServedTraffic(
                provider=row.provider,
                model=row.model,
                policy_name=row.policy_name,
                api_key_id=row.api_key_id,
                requests=int(row.requests),
                fell_back=int(row.fell_back),
            )
            for row in (await self.db.execute(stmt)).all()
        ]

    async def speed_samples(
        self,
        *,
        workspace_ids: Collection[uuid.UUID],
        offerings: Collection[tuple[str, str, str]],
        since: datetime,
        per_offering: int,
    ) -> list[SpeedSample]:
        """Only a first-candidate request that ran no gateway tool and has a timing counts: a
        fallback's or a tool's duration includes other time.
        """
        if not workspace_ids or not offerings:
            return []
        measured = (
            UsageLog.source == SERVED_HERE_SLUG,
            UsageLog.status == "success",
            UsageLog.timestamp >= since,
            UsageLog.latency_ms.is_not(None),
            or_(UsageLog.attempt_position.is_(None), UsageLog.attempt_position == 1),
            _tool_namespace(dialect_name(self.db)).is_(None),
            or_(
                UsageLog.ttft_ms.is_not(None),
                (UsageLog.completion_tokens >= MIN_THROUGHPUT_TOKENS) & (UsageLog.latency_ms > 0),
            ),
        )
        # One newest-first read per workspace, offering and spelling, walks back along
        # ix_usage_logs_workspace_offering_timestamp and stops at the cap.
        reads = [
            select(
                sa_literal(selector, String).label("selector"),
                UsageLog.timestamp,
                UsageLog.id,
                UsageLog.provider,
                UsageLog.model,
                UsageLog.ttft_ms,
                UsageLog.latency_ms,
                UsageLog.completion_tokens,
            )
            .where(UsageLog.workspace_id == workspace_id, spelling, *measured)
            .order_by(UsageLog.timestamp.desc(), UsageLog.id.desc())
            .limit(per_offering)
            .subquery()
            for workspace_id in sorted(workspace_ids)
            for selector, instance, model_id in offerings
            for spelling in (
                (UsageLog.provider == instance) & (UsageLog.model == model_id),
                UsageLog.provider.is_(None) & (UsageLog.model == selector),
            )
        ]
        # Every workspace and both spellings of one offering share its cap, ranked in SQL so a
        # statement returns at most the cap per offering.
        by_offering: dict[str, list[Any]] = {}
        for start in range(0, len(reads), _SPEED_READS_PER_STATEMENT):
            batch = union_all(*(select(read) for read in reads[start : start + _SPEED_READS_PER_STATEMENT])).subquery()
            ranked = select(
                batch,
                func.row_number()
                .over(partition_by=batch.c.selector, order_by=(batch.c.timestamp.desc(), batch.c.id.desc()))
                .label("rank"),
            ).subquery()
            stmt = select(ranked).where(ranked.c.rank <= per_offering)
            for row in (await self.db.execute(stmt)).all():
                by_offering.setdefault(row.selector, []).append(row)
        return [
            SpeedSample(
                provider=row.provider,
                model=row.model,
                ttft_ms=row.ttft_ms,
                latency_ms=row.latency_ms,
                completion_tokens=row.completion_tokens,
            )
            for group in by_offering.values()
            for row in sorted(group, key=lambda row: (row.timestamp, row.id), reverse=True)[:per_offering]
        ]

    async def page(self, filters: UsageFilters, scope: UsageScope, *, skip: int, limit: int) -> list[UsageLog]:
        stmt = (
            select(UsageLog)
            .where(*usage_conditions(filters, scope, dialect_name(self.db)))
            .order_by(UsageLog.timestamp.desc())
            .offset(skip)
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def count_matching(self, filters: UsageFilters, scope: UsageScope, *, imported_only: bool = False) -> int:
        conditions = usage_conditions(filters, scope, dialect_name(self.db))
        if imported_only:
            conditions.append(UsageLog.source != SERVED_HERE_SLUG)
        stmt: Any = select(func.count()).select_from(UsageLog).where(*conditions)
        return int((await self.db.execute(stmt)).scalar_one())

    async def pricing_breakdowns(self, workspace_id: uuid.UUID, ids: Collection[str]) -> dict[str, list[ChargeLine]]:
        if not ids:
            return {}
        rows = await self.db.execute(
            select(UsageLog.id, UsageLog.pricing_breakdown).where(
                UsageLog.workspace_id == workspace_id, UsageLog.id.in_(set(ids))
            )
        )
        return {row_id: breakdown for row_id, breakdown in rows.tuples() if isinstance(breakdown, list) and breakdown}

    async def request_rows(self, request_id: str, *, api_key_id: str | None) -> RequestRows:
        conditions: list[ColumnElement[bool]] = [UsageLog.request_group_id == request_id]
        if api_key_id is not None:
            conditions.append(UsageLog.api_key_id == api_key_id)
        # A side call's row adds its cost and tokens but never says how the request ended.
        own = UsageLog.endpoint.not_in(SIDE_CALL_ENDPOINTS)
        stmt = select(
            func.count(),
            func.sum(UsageLog.cost),
            func.count(UsageLog.cost),
            func.coalesce(func.sum(UsageLog.prompt_tokens), 0),
            func.coalesce(func.sum(UsageLog.completion_tokens), 0),
            func.coalesce(func.sum(UsageLog.total_tokens), 0),
            # A vision describe side-call's success row is written before the main call and is the
            # only one with no latency, so it settles nothing.
            func.count(case((own & (UsageLog.status == "success") & UsageLog.latency_ms.is_not(None), 1))),
            func.count(case((own & (UsageLog.status == "error"), 1))),
            func.count(case((own & (UsageLog.status == "incomplete"), 1))),
            func.sum(UsageLog.tool_cost),
            func.count(case((UsageLog.cost.is_not(None) & UsageLog.tool_cost.is_not(None), 1))),
        ).where(*conditions)
        row = (await self.db.execute(stmt)).one()
        return RequestRows(
            row_count=int(row[0]),
            cost=row[1],
            priced_rows=int(row[2]),
            prompt_tokens=int(row[3] or 0),
            completion_tokens=int(row[4] or 0),
            total_tokens=int(row[5] or 0),
            served=int(row[6]),
            errors=int(row[7]),
            incomplete=int(row[8]),
            tool_cost=row[9],
            tool_costed_rows=int(row[10]),
        )

    async def cost_and_requests(self, filters: UsageFilters, scope: UsageScope) -> tuple[float, int]:
        stmt = select(func.coalesce(func.sum(UsageLog.cost), 0.0), _request_count_expr(filters.status)).where(
            *usage_conditions(filters, scope, dialect_name(self.db))
        )
        cost, requests = (await self.db.execute(stmt)).one()
        return float(cost), int(requests)

    async def totals(self, filters: UsageFilters, scope: UsageScope) -> UsageTotals:
        row = (
            await self.db.execute(
                select(*_totals_aggregates(filters.status)).where(
                    *usage_conditions(filters, scope, dialect_name(self.db))
                )
            )
        ).one()
        return totals_from_mapping(row._mapping)

    async def summary_aggregates(
        self, filters: UsageFilters, scope: UsageScope, *, dimensions: Mapping[str, int]
    ) -> SummaryAggregates:
        """A dialect without GROUPING SETS (SQLite) keeps one query per dimension."""
        if not dimensions or dialect_name(self.db) != "postgresql":
            totals = await self.totals(filters, scope)
            return SummaryAggregates(
                totals=totals,
                groups={
                    name: await self.groups(filters, scope, dimension=name, limit=limit)
                    for name, limit in dimensions.items()
                },
            )
        return await self._single_pass_aggregates(filters, scope, dimensions)

    async def _single_pass_aggregates(
        self, filters: UsageFilters, scope: UsageScope, dimensions: Mapping[str, int]
    ) -> SummaryAggregates:
        names = list(dimensions)
        columns = [_GROUP_COLUMNS[name] for name in names]
        # GROUPING() is 0 for the set that groups the column and 1 for every set that aggregates it
        # away, so the indicator tuple identifies each set.
        indicators = [func.grouping(column).label(f"grouping_{i}") for i, column in enumerate(columns)]
        values = [column.label(f"value_{i}") for i, column in enumerate(columns)]
        grouped = (
            select(*indicators, *values, *_totals_aggregates(filters.status))
            .where(*usage_conditions(filters, scope, dialect_name(self.db)))
            .group_by(func.grouping_sets(*[tuple_(column) for column in columns], tuple_()))
            .subquery()
        )
        indicator_columns = [grouped.c[f"grouping_{i}"] for i in range(len(names))]
        # Rank inside each set and keep the cap there, so a high-cardinality dimension (sessions) is
        # bounded in SQL.
        ranked = select(
            grouped,
            func.row_number().over(partition_by=indicator_columns, order_by=grouped.c.cost.desc()).label("rank"),
        ).subquery()
        cap = case(
            *[(ranked.c[f"grouping_{i}"] == 0, dimensions[name]) for i, name in enumerate(names)],
            else_=1,
        )
        rows = (
            await self.db.execute(
                select(ranked)
                .where(ranked.c.rank <= cap)
                .order_by(*[ranked.c[f"grouping_{i}"] for i in range(len(names))], ranked.c.rank)
            )
        ).all()

        totals: UsageTotals | None = None
        groups: dict[str, list[UsageGroupRow]] = {name: [] for name in names}
        for row in rows:
            mapping = row._mapping
            grouped_away = [mapping[f"grouping_{i}"] for i in range(len(names))]
            if all(one == 1 for one in grouped_away):
                totals = totals_from_mapping(mapping)
                continue
            index = grouped_away.index(0)
            groups[names[index]].append(
                UsageGroupRow(
                    key=mapping[f"value_{index}"],
                    cost=float(mapping["cost"]),
                    tokens=int(mapping["billed_input_tokens"]) + int(mapping["billed_output_tokens"]),
                    requests=int(mapping["request_count"]),
                )
            )
        if totals is None:
            totals = await self.totals(filters, scope)
        return SummaryAggregates(totals=totals, groups=groups)

    async def groups(
        self,
        filters: UsageFilters,
        scope: UsageScope,
        *,
        dimension: str | None = None,
        tag_key: str | None = None,
        limit: int | None,
    ) -> list[UsageGroupRow]:
        """tokens is the billed total (input including both cache buckets, plus output), the same
        quantity both series report.
        """
        column = (
            _tag_expr(tag_key, dialect_name(self.db)) if tag_key is not None else _GROUP_COLUMNS[cast("str", dimension)]
        )
        cost_sum = func.coalesce(func.sum(UsageLog.cost), 0.0)
        stmt = (
            select(
                column,
                cost_sum,
                _billed_input_sum() + _billed_output_sum(),
                _request_count_expr(filters.status),
            )
            .where(*usage_conditions(filters, scope, dialect_name(self.db)))
            .group_by(column)
            .order_by(cost_sum.desc())
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [
            UsageGroupRow(key=row[0], cost=float(row[1]), tokens=int(row[2]), requests=int(row[3]))
            for row in (await self.db.execute(stmt)).all()
        ]

    async def tool_usage(self, filters: UsageFilters, scope: UsageScope) -> list[UsageToolRow]:
        """calls and errors count every call a request made, including by abandoned attempts,
        settled onto the row that served; requests counts requests.
        """
        dialect = dialect_name(self.db)
        conditions = usage_conditions(filters, scope, dialect)
        if dialect == "postgresql" and filters.tool is None:
            conditions.append(_tool_namespace(dialect).is_not(None))
        out: list[UsageToolRow] = []
        for tool in GATEWAY_TOOL_NAMES:
            calls = _tool_calls_expr(tool)
            errors = UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "errors")].as_integer()
            row = (
                await self.db.execute(
                    select(
                        func.coalesce(func.sum(calls), 0),
                        func.coalesce(func.sum(errors), 0),
                        # Requests, not rows: a failed-over request writes an absorbed row per
                        # recovered attempt, which would overcount against the Activity list.
                        _request_count_expr(),
                        func.coalesce(func.sum(_tool_cost_expr(tool)), 0.0),
                    ).where(*conditions, calls.is_not(None))
                )
            ).one()
            if not row[0] and not row[1]:
                continue
            out.append(
                UsageToolRow(tool=tool, calls=int(row[0]), errors=int(row[1]), requests=int(row[2]), cost=float(row[3]))
            )
        return sorted(out, key=lambda r: r.cost, reverse=True)

    async def errors_by_status_code(
        self, filters: UsageFilters, scope: UsageScope, *, limit: int
    ) -> list[tuple[int | None, int]]:
        request_count = func.count()
        rows = (
            await self.db.execute(
                select(UsageLog.status_code, request_count)
                .where(*usage_conditions(filters, scope, dialect_name(self.db)), UsageLog.status == "error")
                .group_by(UsageLog.status_code)
                .order_by(request_count.desc())
                .limit(limit)
            )
        ).all()
        return [(row[0], int(row[1])) for row in rows]

    async def series(self, filters: UsageFilters, scope: UsageScope, *, bucket: Bucket) -> list[UsageSeriesPoint]:
        expr = bucket_expr(dialect_name(self.db), bucket, UsageLog.timestamp)
        rows = (
            await self.db.execute(
                select(
                    expr,
                    func.coalesce(func.sum(UsageLog.cost), 0.0),
                    func.coalesce(func.sum(UsageLog.total_tokens), 0),
                    _request_count_expr(filters.status),
                    func.coalesce(func.sum(case((UsageLog.status == "error", 1), else_=0)), 0),
                    _billed_input_sum(),
                    func.coalesce(func.sum(billed_expr("cache_read_tokens", UsageLog.cache_read_tokens)), 0),
                    func.coalesce(func.sum(billed_expr("cache_write_tokens", UsageLog.cache_write_tokens)), 0),
                    _billed_output_sum(),
                )
                .where(*usage_conditions(filters, scope, dialect_name(self.db)))
                .group_by(expr)
            )
        ).all()
        return [
            UsageSeriesPoint(
                bucket_start=canonical_bucket(row[0], bucket),
                cost=float(row[1]),
                tokens=int(row[2]),
                requests=int(row[3]),
                errors=int(row[4]),
                input_tokens=int(row[5]),
                cache_read_tokens=int(row[6]),
                cache_write_tokens=int(row[7]),
                output_tokens=int(row[8]),
            )
            for row in rows
        ]

    async def grouped_series(
        self,
        filters: UsageFilters,
        scope: UsageScope,
        *,
        bucket: Bucket,
        dimension: str,
        named: Collection[str],
        keeps_null: bool,
    ) -> list[UsageGroupedSeriesPoint]:
        """Synthesized groups are encoded as (key NULL, fold flag) rather than a sentinel key, which
        could collide with a real key.
        """
        column = _GROUP_COLUMNS[dimension]
        key_expr = case((column.in_(named), column), else_=null())
        if keeps_null:
            fold_expr = case((column.is_(None), 0), (column.in_(named), 0), else_=1)
        else:
            fold_expr = case((column.in_(named), 0), else_=1)
        expr = bucket_expr(dialect_name(self.db), bucket, UsageLog.timestamp)
        rows = (
            await self.db.execute(
                select(
                    expr,
                    key_expr,
                    fold_expr,
                    func.coalesce(func.sum(UsageLog.cost), 0.0),
                    _billed_input_sum() + _billed_output_sum(),
                    _request_count_expr(filters.status),
                )
                .where(*usage_conditions(filters, scope, dialect_name(self.db)))
                .group_by(expr, key_expr, fold_expr)
            )
        ).all()
        return [
            UsageGroupedSeriesPoint(
                bucket_start=canonical_bucket(row[0], bucket),
                key=row[1],
                is_other=bool(row[2]),
                cost=float(row[3]),
                tokens=int(row[4]),
                requests=int(row[5]),
            )
            for row in rows
        ]
