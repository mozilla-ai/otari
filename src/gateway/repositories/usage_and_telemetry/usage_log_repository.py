"""Data access for ``usage_logs``, one row per attempt the gateway served or imported. Flushes, never commits."""

import uuid
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Never, cast

from sqlalchemy import ColumnElement, String, and_, case, func, null, or_, select, tuple_, union_all, update
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal as sa_literal
from sqlalchemy import literal_column as sa_literal_column
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import RowMapping
from sqlalchemy.sql.selectable import Subquery

from gateway.core.metered_pricing import ChargeLine
from gateway.core.sql import (
    WorkspaceIds,
    bucket_expr,
    canonical_bucket,
    dialect_name,
    in_workspaces,
    match_any,
    utc_bound,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import MIN_THROUGHPUT_TOKENS
from gateway.models.usage import SERVED_HERE_SLUG, UsageLog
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

# The statuses that end a request. ``absorbed`` is an attempt a later one recovered
# from, so counting it would count one request twice.
_REQUEST_STATUSES = ("success", "error", "incomplete")

# The newest-first reads one speed statement unions, which bounds its bind
# parameters (a dozen a read) on an organization with many workspaces.
_SPEED_READS_PER_STATEMENT = 200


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
    """A new usage row holding these values, with a fresh id and the current time."""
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
    """The row that settles an asynchronous job once it completes.

    No tokens and no latency: the work ran after its request returned. The row
    is priced now, so ``calculated_at`` is its timestamp where it carries a cost.
    """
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
    """The requests this gateway served for one name sent, one offering reached and one API key.

    ``model`` is the provider's own id, or a whole selector on a row written before
    ``provider`` was recorded. ``fell_back`` counts the successful requests a
    later attempt served.
    """

    provider: str | None
    model: str
    policy_name: str | None
    api_key_id: str | None
    requests: int
    fell_back: int


@dataclass(frozen=True)
class SpeedSample:
    """One served request's timings, read to describe how fast an offering answers.

    ``model`` is the provider's own id, or a whole selector on a row written before
    ``provider`` was recorded. ``ttft_ms`` is null on a request that did not stream.
    """

    provider: str | None
    model: str
    ttft_ms: int | None
    latency_ms: int
    completion_tokens: int | None


@dataclass(frozen=True)
class UsageScope:
    """The rows a read may cover, derived from the caller and never from a client filter.

    ``workspaces`` is a set of workspace ids, or a subquery selecting them, and an
    empty set covers nothing. ``None`` covers every workspace, and has to be passed:
    no read reaches every tenant's rows by leaving the scope out. ``api_key_id``
    narrows the scope to the rows one key wrote.
    """

    workspaces: WorkspaceIds | None
    api_key_id: str | None = None


@dataclass(frozen=True)
class UsageFilters:
    """What a client narrowed a usage read to. A field left ``None`` matches every row.

    ``tags`` maps each tag key to the values it may hold: values for one key match
    any of them, and different keys must all match.
    """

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
    """The sums over the rows one request wrote, before anything is decided from them."""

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
    # Priced rows that recorded how much of their cost is tool charges.
    tool_costed_rows: int


@dataclass(frozen=True)
class SummaryAggregates:
    """A summary's grand totals and each requested breakdown, read together where the dialect allows.

    ``groups`` maps a dimension name to its top groups, the same rows
    :meth:`UsageLogRepository.groups` returns for that dimension. A dimension the
    caller did not ask for is absent.
    """

    totals: UsageTotals
    groups: dict[str, list[UsageGroupRow]]


# The columns a breakdown can group by, named by the summary's dimension vocabulary.
_GROUP_COLUMNS: dict[str, Any] = {
    "model": UsageLog.model,
    "user": UsageLog.user_id,
    "api_key": UsageLog.api_key_id,
    "source": UsageLog.source,
    "source_label": UsageLog.source_label,
    "endpoint": UsageLog.endpoint,
    "provider": UsageLog.provider,
}


def _scope_conditions(scope: UsageScope) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = []
    if scope.workspaces is not None:
        # An empty set is a caller in no workspace yet: nothing was refused, there is simply nothing here.
        conditions.append(in_workspaces(UsageLog.workspace_id, scope.workspaces))
    if scope.api_key_id is not None:
        conditions.append(UsageLog.api_key_id == scope.api_key_id)
    return conditions


def usage_conditions(filters: UsageFilters, scope: UsageScope, dialect: str) -> list[ColumnElement[bool]]:
    """Build the WHERE conditions every usage read shares.

    Keeping this in one place is what makes a paginator's total match the rows
    the list returns, and the summary's tiles match both.

    The scope is ANDed in alongside whatever the client asked for, so a client's
    ``workspace_id`` or ``api_key_id`` can only ever narrow it further.

    Bounds are pinned to UTC here rather than only where a summary resolves its
    window: an offset-less bound would otherwise resolve against the process's
    local timezone, so the same query would size a different set of rows per
    deployment.
    """
    conditions = _scope_conditions(scope)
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
            # Only a failure carries a status code (see ``UsageLog.status_code``),
            # so a bare code filter means "these failures" rather than "whatever
            # rows happen to hold this code": it stays error-scoped even if a
            # future write path starts stamping a code on a non-error row, and it
            # is served by the (status, timestamp) index instead of scanning the
            # window. An explicit ``status`` wins, so the combination stays a
            # literal query rather than a silently contradictory one.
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
        # A one-id lookup stays an equality test so it uses the index the same way
        # a single-row fetch would; the IN form is for the dashboard's batched
        # page lookup.
        conditions.append(match_any(UsageLog.request_group_id, filters.request_group_id))
    if filters.priced is True:
        conditions.append(~_needs_pricing_expr())
    elif filters.priced is False:
        conditions.append(_needs_pricing_expr())
    if filters.tool is not None:
        conditions.append(_tool_used_expr(filters.tool))
    if filters.counts_toward_budget is not None:
        conditions.append(UsageLog.counts_toward_budget.is_(filters.counts_toward_budget))
    if filters.deployment_paid is not None:
        conditions.append(UsageLog.deployment_paid.is_(filters.deployment_paid))
    return conditions


def _deployment_paid_cost_expr() -> Any:
    """A row's deployment-paid cost: the recorded split, else its whole cost where its model call was."""
    return func.coalesce(UsageLog.deployment_paid_cost, case((UsageLog.deployment_paid, UsageLog.cost), else_=None))


def _tag_expr(key: str, dialect_name: str) -> Any:
    """The value of tag ``key`` on a row, or null when the row does not carry it.

    A JSON path names a member by text, and the text SQLite's ``json_extract``
    parses is not the text Postgres' ``#>>`` parses: a key holding a double quote
    reads as itself under one and as nothing under the other, and a backslash
    splits the difference again. Both engines also ship more than one such parser
    across the versions in use, so no single escaping covers them.

    The key's value is read from the object's own members instead, matched by
    name, which is the key compared as a string rather than smuggled through a
    path. SQLite's ``json_each`` returns the members of an object; Postgres'
    ``jsonb_each_text`` does, once the column is cast, since the column is plain
    ``json``.
    """
    return sa_cast(_tag_members(key, dialect_name).correlate(UsageLog).scalar_subquery(), String)


def _tag_members(key: str, dialect_name: str) -> Any:
    """The row's members under the name ``key``, one row of ``value`` per occurrence."""
    if dialect_name == "postgresql":
        # A row with no tags holds SQL NULL, and Postgres rejects every JSON value
        # short of an object, so the members are read only of an object.
        tags = sa_cast(UsageLog.tags, JSONB)
        members = func.jsonb_each_text(case((func.jsonb_typeof(tags) == "object", tags), else_=None))
    else:
        # json_each() reads a NULL or a scalar as no members, so nothing to guard.
        members = func.json_each(UsageLog.tags)
    valued = members.table_valued("key", "value")
    return select(sa_literal_column("value")).select_from(valued).where(valued.c.key == sa_literal(key))


def _request_count_expr(status_filter: str | None = None) -> Any:
    """Count requests, not rows.

    Used by every request count a usage read reports (totals, breakdowns and both
    series) so the number means one thing everywhere and the breakdowns still sum
    to the total. A row count deliberately does not use it: that one paginates the
    activity list, where an absorbed attempt is a row the operator can see and
    page through.

    A request served through a routing policy can write more than one row: the
    attempt that served it, plus one ``status="absorbed"`` row per failure the
    policy recovered from. Those extra rows describe attempts within a request that
    is already counted, so a plain ``count()`` would inflate request volume and
    deflate every rate computed against it (error rate, cost per request).

    ``status_filter`` is the caller's ``status`` filter, and ``"absorbed"`` is the
    one value that inverts the rule: every row in scope is then an excluded one, so
    the sum would report 0 requests beside non-zero cost and tokens, which reads as
    a bug rather than as a definition. Filtering *to* the attempts makes them the
    unit being asked about, so count rows.
    """
    if status_filter == "absorbed":
        return func.count()
    return func.coalesce(func.sum(case((UsageLog.status != "absorbed", 1), else_=0)), 0)


def _billed_expr(meter: str, fallback: Any) -> Any:
    """A per-row billed token meter, as a summable SQL expression.

    Providers disagree on whether cache tokens are counted inside
    ``prompt_tokens`` (see ``core/metered_pricing.billable_usage``), so raw
    column sums cannot be split into a billed composition. The pricing writers
    resolve that into ``billing_meters`` when a row is priced; prefer that, and
    fall back to the raw column under the subset convention for meterless rows,
    the same fallback the dashboard's per-row token bar applies. JSON extraction
    of a missing key and a NULL column both yield NULL, so the fallback chain
    covers both, ending at 0. ``as_integer`` compiles to the dialect's JSON
    number cast on SQLite and PostgreSQL alike.

    Cost note: ``billing_meters`` is a plain ``json`` column, so on PostgreSQL
    every extraction re-parses the row's text, and the summary runs several
    aggregate passes per render. If profiling shows this biting on large
    windows, the escapes are a ``jsonb`` migration or persisting the billed
    totals as real columns at write time; the fallback semantics here would be
    unchanged by either.
    """
    return func.coalesce(UsageLog.billing_meters[meter].as_integer(), fallback, 0)


def _needs_pricing_expr() -> ColumnElement[bool]:
    """Predicate for "this row still needs pricing".

    Two ways to qualify. Either nothing was charged at all (``cost IS NULL``, how it
    has always been expressed), or the row carries a cost that came *only* from
    gateway-run tool calls while its tokens were never metered. The second case
    exists because a request against an unpriced model can still owe for the searches
    it ran, and charging it a tool cost would otherwise hide it from the exact view an
    operator uses to find what needs a rate.

    The tool-namespace test keeps this narrow on purpose: a row with a cost and no
    meters at all is a row priced before the meter columns existed, and it must keep
    reading as priced.
    """
    token_metered = UsageLog.billing_meters["total_input_tokens"].as_integer().is_not(None)
    tool_charged = UsageLog.billing_meters[TOOL_METER_NAMESPACE].as_string().is_not(None)
    return or_(UsageLog.cost.is_(None), and_(tool_charged, ~token_metered))


def _tool_calls_expr(tool: str) -> Any:
    """Billable call count for one gateway-run tool on a row, or NULL."""
    return UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "billed")].as_integer()


def _tool_cost_expr(tool: str) -> Any:
    """USD charged for one tool on a row, read off its own charge line.

    The row's ``cost`` mixes tokens and tools, so per-tool spend has to come from
    the line ``price_tool_calls`` wrote. ``pricing_breakdown`` is a JSON *array*,
    and the tool lines are appended after the token ones, so the position is not
    fixed; the units and the rate are both on the line, so the product is
    reconstructed from the meter count instead, which needs no array search.
    """
    return _tool_calls_expr(tool) * _tool_unit_rate_expr(tool)


def _tool_unit_rate_expr(tool: str) -> Any:
    """Per-call USD rate recorded on the row for one tool.

    Stored per row rather than looked up live, so a historical row keeps the rate
    it was actually billed at even after the operator changes the price.
    """
    return func.coalesce(
        UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "unit_rate")].as_float(),
        0.0,
    )


def _tool_used_expr(tool: str) -> ColumnElement[bool]:
    """Predicate for "this request ran a gateway tool".

    ``any`` tests the namespace itself so an MCP tool (whose name is supplied by the
    caller's server and cannot be enumerated here) still matches. A specific name
    indexes into the namespace. Both compile to the dialect's JSON extraction on
    SQLite and PostgreSQL; neither is indexable, which is acceptable because every
    activity query is already bounded by the indexed timestamp window.
    """
    if tool == ANY_TOOL:
        # ``.as_string()`` is load-bearing: an uncoerced JSON index compares with JSON
        # semantics, where SQL NULL and JSON null are not the same thing, and
        # ``IS NOT NULL`` then matches every row. Coercing to text makes a missing key
        # read as SQL NULL on both SQLite and PostgreSQL.
        namespace = UsageLog.billing_meters[TOOL_METER_NAMESPACE].as_string()
        return cast("ColumnElement[bool]", namespace.is_not(None))
    return cast("ColumnElement[bool]", _tool_calls_expr(tool).is_not(None))


# The billed composition aggregates shared by the summary series, the grand
# totals, and the grouped series, so all three reconcile by construction.
def _billed_input_sum() -> Any:
    return func.coalesce(func.sum(_billed_expr("total_input_tokens", UsageLog.prompt_tokens)), 0)


def _billed_output_sum() -> Any:
    return func.coalesce(func.sum(_billed_expr("completion_tokens", UsageLog.completion_tokens)), 0)


def _totals_aggregates(status_filter: str | None) -> list[Any]:
    """The labeled aggregate columns a grand total is read from, in one place.

    :meth:`UsageLogRepository.totals` and the single-pass summary read the same
    columns, so a tile a summary draws and the totals endpoint agree by
    construction rather than by two lists kept in step.
    """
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
        # Averaged over requests, not attempts: an absorbed row carries the
        # time spent on a candidate that did not serve, and folding it in
        # would make a policy that recovers quickly look slower than one
        # that never fails.
        func.avg(case((UsageLog.status != "absorbed", UsageLog.latency_ms))).label("avg_latency_ms"),
        # Unpriced *served* rows only; see UsageTotals.unpriced_requests. The
        # predicate is shared with the list filter so the tile and the rows it
        # sends an operator to agree.
        func.coalesce(
            func.sum(case(((UsageLog.status == "success") & _needs_pricing_expr(), 1), else_=0)),
            0,
        ).label("unpriced_requests"),
        _billed_input_sum().label("billed_input_tokens"),
        _billed_output_sum().label("billed_output_tokens"),
        func.coalesce(func.sum(UsageLog.reasoning_tokens), 0).label("reasoning_tokens"),
        func.coalesce(func.sum(_deployment_paid_cost_expr()), 0.0).label("deployment_paid_cost"),
    ]


def _totals_from_mapping(row: RowMapping) -> UsageTotals:
    """Build the totals from a row labeled by :func:`_totals_aggregates`."""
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
    """The matching rows this gateway served inside a session, one per row, for a read that joins on the session.

    ``trace_id`` is the session's trace id. ``tokens`` and ``requests`` are the
    per-row terms of the billed total and the request count every usage read
    reports, so a sum over them means what it means there.
    """
    return (
        select(
            UsageLog.workspace_id.label("workspace_id"),
            UsageLog.source_label.label("trace_id"),
            UsageLog.timestamp.label("at"),
            UsageLog.model.label("model"),
            UsageLog.user_id.label("user_id"),
            UsageLog.cost.label("cost"),
            (
                func.coalesce(_billed_expr("total_input_tokens", UsageLog.prompt_tokens), 0)
                + func.coalesce(_billed_expr("completion_tokens", UsageLog.completion_tokens), 0)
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


class UsageLogRepository(BaseRepository[UsageLog, Never, Never]):
    """Read usage rows inside a set of workspaces."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, UsageLog)

    async def add(self, row: UsageLog) -> None:
        """Stage ``row`` in the open block, so it commits with the step that settled it."""
        self.db.add(row)
        await self.db.flush()

    async def reassign_owner(self, user_ids: Collection[str], to_user_id: str) -> None:
        """Stage moving these users' rows onto ``to_user_id``, without the fields that could name a person.

        The caller's tags, the session label, the provider-facing end-user
        identifier and the upstream error text are cleared; the counts and costs stay.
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
        """Stage usage rows together in the current transaction."""
        if not rows:
            return
        self.db.add_all(rows)
        await self.db.flush()

    async def served_traffic(self, *, workspace_ids: Collection[uuid.UUID], since: datetime) -> list[ServedTraffic]:
        """The requests served here since ``since`` in these workspaces, by name sent, offering reached and key.

        One grouped read. Imported usage is left out, because it was never served here.
        """
        if not workspace_ids:
            return []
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
                UsageLog.workspace_id.in_(sorted(workspace_ids)),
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
        """The latest timings these workspaces' requests got from each offering, at most ``per_offering`` each.

        ``offerings`` holds ``(selector, instance, model id)``: a row matches on the
        instance and the model id, or, written before ``provider`` was recorded,
        carries the whole selector in ``model``.

        Only a request a routing plan's first candidate served counts, because its
        timings start when the request arrived and a fallback's include the
        attempts before it. So does only a request that ran no gateway tool, whose
        duration would include the tools' time, and only one with a timing to read:
        a first token, or a response long enough to measure a rate on.
        """
        if not workspace_ids or not offerings:
            return []
        # PostgreSQL estimates "ran no gateway tool" from the statistics the
        # migration keeps on this exact expression, and only matches them against
        # a literal key. Estimated blind, it guesses one row in 200, a few hundred
        # rows an offering, and reads the whole window rather than the index.
        tool_key = (
            sa_literal_column(f"'{TOOL_METER_NAMESPACE}'")
            if dialect_name(self.db) == "postgresql"
            else TOOL_METER_NAMESPACE
        )
        measured = (
            UsageLog.source == SERVED_HERE_SLUG,
            UsageLog.status == "success",
            UsageLog.timestamp >= since,
            UsageLog.latency_ms.is_not(None),
            or_(UsageLog.attempt_position.is_(None), UsageLog.attempt_position == 1),
            UsageLog.billing_meters[tool_key].as_string().is_(None),
            or_(
                UsageLog.ttft_ms.is_not(None),
                (UsageLog.completion_tokens >= MIN_THROUGHPUT_TOKENS) & (UsageLog.latency_ms > 0),
            ),
        )
        # One newest-first read per workspace, offering and spelling, each a walk
        # back along ix_usage_logs_workspace_offering_timestamp that stops at the
        # cap. Ranking the window's rows instead read a busy offering's whole week
        # to keep the newest few hundred.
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
        # Every workspace and both spellings of one offering share its cap, ranked
        # in SQL so a statement returns at most the cap per offering however many
        # workspaces it reads; only a second statement's rows are merged here.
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
        """The rows matching these filters inside this scope, most recent first."""
        stmt = (
            select(UsageLog)
            .where(*usage_conditions(filters, scope, dialect_name(self.db)))
            .order_by(UsageLog.timestamp.desc())
            .offset(skip)
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def count_matching(self, filters: UsageFilters, scope: UsageScope, *, imported_only: bool = False) -> int:
        """How many rows match these filters inside this scope; with ``imported_only``, only rows not served here."""
        conditions = usage_conditions(filters, scope, dialect_name(self.db))
        if imported_only:
            conditions.append(UsageLog.source != SERVED_HERE_SLUG)
        stmt: Any = select(func.count()).select_from(UsageLog).where(*conditions)
        return int((await self.db.execute(stmt)).scalar_one())

    async def pricing_breakdowns(self, workspace_id: uuid.UUID, ids: Collection[str]) -> dict[str, list[ChargeLine]]:
        """The charge lines of each of these rows in ``workspace_id`` that has any, by row id."""
        if not ids:
            return {}
        rows = await self.db.execute(
            select(UsageLog.id, UsageLog.pricing_breakdown).where(
                UsageLog.workspace_id == workspace_id, UsageLog.id.in_(set(ids))
            )
        )
        return {row_id: breakdown for row_id, breakdown in rows.tuples() if isinstance(breakdown, list) and breakdown}

    async def request_rows(self, request_id: str, *, api_key_id: str | None) -> RequestRows:
        """The sums over the rows one request wrote, confined to one key's rows when ``api_key_id`` is set."""
        conditions: list[ColumnElement[bool]] = [UsageLog.request_group_id == request_id]
        if api_key_id is not None:
            conditions.append(UsageLog.api_key_id == api_key_id)
        stmt = select(
            func.count(),
            func.sum(UsageLog.cost),
            func.count(UsageLog.cost),
            func.coalesce(func.sum(UsageLog.prompt_tokens), 0),
            func.coalesce(func.sum(UsageLog.completion_tokens), 0),
            func.coalesce(func.sum(UsageLog.total_tokens), 0),
            # A vision describe side-call's success row is written before the main
            # call runs and is the only one with no latency, so it settles nothing.
            func.count(case(((UsageLog.status == "success") & UsageLog.latency_ms.is_not(None), 1))),
            func.count(case((UsageLog.status == "error", 1))),
            func.count(case((UsageLog.status == "incomplete", 1))),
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
        """The spend and the request count over the matching rows."""
        stmt = select(func.coalesce(func.sum(UsageLog.cost), 0.0), _request_count_expr(filters.status)).where(
            *usage_conditions(filters, scope, dialect_name(self.db))
        )
        cost, requests = (await self.db.execute(stmt)).one()
        return float(cost), int(requests)

    async def totals(self, filters: UsageFilters, scope: UsageScope) -> UsageTotals:
        """Grand totals over the matching rows."""
        row = (
            await self.db.execute(
                select(*_totals_aggregates(filters.status)).where(
                    *usage_conditions(filters, scope, dialect_name(self.db))
                )
            )
        ).one()
        return _totals_from_mapping(row._mapping)

    async def summary_aggregates(
        self, filters: UsageFilters, scope: UsageScope, *, dimensions: Mapping[str, int]
    ) -> SummaryAggregates:
        """The grand totals and each requested breakdown, in one pass where the dialect allows it.

        PostgreSQL reads the totals and every breakdown in a single ``GROUPING
        SETS`` scan of the window, so a summary that asks for several dimensions
        scans the rows once rather than once per dimension. A dialect without
        ``GROUPING SETS`` (SQLite) keeps one query per dimension. ``dimensions``
        maps a dimension name to the number of top groups to keep, the cap
        :meth:`groups` applies.
        """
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
        """The totals and every requested breakdown from one ``GROUPING SETS`` pass (PostgreSQL)."""
        names = list(dimensions)
        columns = [_GROUP_COLUMNS[name] for name in names]
        # GROUPING() is 0 for the set that groups the column and 1 for every set
        # that aggregates it away, so the tuple of indicators identifies each set:
        # one dimension's breakdown, or the grand total where all are 1.
        indicators = [func.grouping(column).label(f"grouping_{i}") for i, column in enumerate(columns)]
        values = [column.label(f"value_{i}") for i, column in enumerate(columns)]
        grouped = (
            select(*indicators, *values, *_totals_aggregates(filters.status))
            .where(*usage_conditions(filters, scope, dialect_name(self.db)))
            .group_by(func.grouping_sets(*[tuple_(column) for column in columns], tuple_()))
            .subquery()
        )
        indicator_columns = [grouped.c[f"grouping_{i}"] for i in range(len(names))]
        # Rank inside each set and keep the cap there, so a high-cardinality
        # dimension (sessions) is bounded in SQL rather than after the whole set
        # has been read back. The grand total is the one set capped at a single row.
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
                totals = _totals_from_mapping(mapping)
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
            # The empty grouping set always yields one row, even over no rows, so
            # this is unreachable; read the totals plainly rather than fabricate them.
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
        """Spend, billed tokens and requests grouped by a dimension or by one tag's values, biggest spend first.

        ``tokens`` is the *billed* total (input including both cache buckets, plus
        output), the same quantity both series report, so every analytics surface
        agrees on what a token count means.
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
        """Per-tool calls, failures, spend and requests over the matching rows, biggest spend first.

        One aggregate per known tool rather than a ``GROUP BY`` over the meter map:
        a JSON map's keys cannot be grouped portably across SQLite and PostgreSQL
        (``json_each`` versus ``jsonb_each``, on a plain ``json`` column), and the set
        of gateway-run tools is small and fixed. Cost comes from each row's charge
        line rather than the row total, because a row's ``cost`` also carries tokens.

        ``calls`` and ``errors`` count every call a request made, including calls made by
        an attempt a routing policy later abandoned: the tally is shared across a
        request's attempts and settled onto the row that served, so those calls are on
        that one row rather than spread across the absorbed ones. ``requests`` counts
        requests, so the two answer different questions on purpose: "how much tool work
        did we do" and "how many requests used a tool".
        """
        conditions = usage_conditions(filters, scope, dialect_name(self.db))
        out: list[UsageToolRow] = []
        for tool in GATEWAY_TOOL_NAMES:
            calls = _tool_calls_expr(tool)
            errors = UsageLog.billing_meters[(TOOL_METER_NAMESPACE, tool, "errors")].as_integer()
            row = (
                await self.db.execute(
                    select(
                        func.coalesce(func.sum(calls), 0),
                        func.coalesce(func.sum(errors), 0),
                        # Requests, not rows: a request that failed over through a
                        # routing policy writes an absorbed row per recovered attempt,
                        # and counting those would report more requests using a tool
                        # than the Activity list shows for the same filter.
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
        """Failures among the matching rows by status code, most frequent first, as ``(status_code, requests)``."""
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
        """The populated time buckets of the matching rows."""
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
                    func.coalesce(func.sum(_billed_expr("cache_read_tokens", UsageLog.cache_read_tokens)), 0),
                    func.coalesce(func.sum(_billed_expr("cache_write_tokens", UsageLog.cache_write_tokens)), 0),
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
        """The populated (time bucket, group) cells of the matching rows, groups outside ``named`` folded into one.

        One grouped query for the whole grid: groups outside the named ones
        collapse into the fold in SQL rather than being fetched and folded by the
        caller, so the row count stays bounded by buckets × (named + 2) regardless
        of cardinality. The synthesized groups are encoded as (key NULL, fold
        flag) rather than a sentinel key string: GROUP BY treats NULLs as equal on
        both dialects, and no sentinel can be trusted never to collide with a real
        key. A NULL column value never matches ``IN``, so it lands in the CASE's
        ``else`` arm; with ``keeps_null`` the fold flag then separates a NULL group
        that ranked among the named ones (a real ``key=None`` series, e.g. a
        deleted user) from the remainder.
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
