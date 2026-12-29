"""Data access for ``usage_hourly``, the usage log summed by hour. Flushes, never commits.

Requests write only their usage rows. The usage rollup worker builds each hour's
cells once the hour has closed, and ``usage_hourly_coverage`` records the hours
whose cells are complete. The cells are kept exact as rows already in those
hours change:

* an insert that may land in a closed hour (external ingest carries its own
  timestamps) adds its rows with :meth:`UsageRollupRepository.add_rows`;
* a change to rows already written (an account's rows reassigned, imported rows
  repriced or deleted) rebuilds the hours it touched with
  :meth:`UsageRollupRepository.rebuild`.

A cell is built by one ``INSERT ... SELECT ... GROUP BY`` over the usage log
(``usage_cells``), with the same per-row expressions the summaries read, so a
cell and a pass over its rows agree by construction.
"""

import functools
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import ColumnElement, Float, Select, Table, case, delete, func, select, tuple_, union_all
from sqlalchemy import cast as sa_cast
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import canonical_bucket, dialect_name, match_any
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import ROLLUP_NO_STATUS_CODE, ROLLUP_NONE, UsageHourly, UsageHourlyCoverage
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.usage_and_telemetry.usage_log_repository import (
    CELL_KEY,
    HOUR_S,
    SummaryAggregates,
    UsageFilters,
    UsageScope,
    totals_from_mapping,
    usage_cells,
    usage_conditions,
)
from gateway.schemas.usage_and_telemetry import Bucket, UsageGroupRow, UsageSeriesPoint, UsageTotals

_COVERAGE_ID = 1
# The rollup's advisory lock, an arbitrary constant: rebuilds take it alone, imports share it.
_LOCK_ID = 7_394_211_603


def _upsert(dialect: str, cells: Select[Any], *, replace: bool) -> Any:
    """Write ``cells`` into ``usage_hourly``: added to what a cell holds, or replacing it."""
    insert = postgresql_insert if dialect == "postgresql" else sqlite_insert
    table = cast(Table, UsageHourly.__table__)
    # On the table rather than the entity, so a session executing it with parameters runs it as
    # written instead of as an ORM bulk insert.
    statement = insert(table).from_select(list(cells.selected_columns.keys()), cells)
    key = [column.name for column in table.primary_key]
    return statement.on_conflict_do_update(
        index_elements=key,
        set_={
            column.name: statement.excluded[column.name] if replace else column + statement.excluded[column.name]
            for column in table.columns
            if column.name not in CELL_KEY
        },
    )


@functools.cache
def _read_columns(dialect: str) -> tuple[str, ...]:
    return tuple(usage_cells(dialect, keyed=False).selected_columns.keys())


@functools.cache
def _add_statement(dialect: str) -> Any:
    # Built once: a fresh build of this statement costs about a millisecond of CPU.
    return _upsert(dialect, usage_cells(dialect, by_ids=True), replace=False)


# The summary dimensions a cell is keyed by, to the column that keys them.
CELL_DIMENSIONS: dict[str, str] = {
    "model": "model",
    "user": "user_id",
    "api_key": "api_key_id",
    "source": "source",
    "endpoint": "endpoint",
    "provider": "provider",
}


# Dimensions whose deleted ids must be folded into the absent group before capping.
_FOLDED_DIMENSIONS = frozenset({"user", "api_key"})
# Bounds folded-dimension attribution work; past this, the summary reads that dimension from usage_logs.
FOLD_GROUP_CAP = 1000
# Only nullable columns encode SQL NULL as ROLLUP_NONE; non-nullable columns keep empty strings verbatim.
_NULLABLE_DIMENSIONS = frozenset({"provider", "user", "api_key"})


def reads_cells(filters: UsageFilters) -> bool:
    """Whether every filter set is one a cell is keyed by and does not collide with null sentinels."""
    return not (
        filters.tags
        or filters.source_label is not None
        or filters.priced is not None
        or filters.tool is not None
        or filters.request_group_id
        or filters.provider == ROLLUP_NONE
        or filters.status_code == ROLLUP_NO_STATUS_CODE
        or filters.endpoint == ROLLUP_NONE
        or (filters.model is not None and ROLLUP_NONE in filters.model)
    )


@dataclass(frozen=True)
class CellWindow:
    """A summary's rows as cells: whole hours from ``first_hour`` up to ``last_hour`` from the
    rollup, and the partial hours on either side summed from the usage log.
    """

    filters: UsageFilters
    scope: UsageScope
    start: datetime
    end: datetime
    first_hour: int
    last_hour: int


def _kept_conditions(filters: UsageFilters, scope: UsageScope) -> list[ColumnElement[bool]]:
    cell = UsageHourly
    conditions = scope.conditions(cell.workspace_id, cell.user_id, cell.api_key_id)
    if filters.workspace_id is not None:
        conditions.append(cell.workspace_id == filters.workspace_id)
    if filters.user_id:
        conditions.append(match_any(cell.user_id, filters.user_id))
    if filters.status is not None:
        conditions.append(cell.status == filters.status)
    if filters.status_code is not None:
        conditions.append(cell.status_code == filters.status_code)
        if filters.status is None:
            conditions.append(cell.status == "error")
    if filters.model:
        conditions.append(match_any(cell.model, filters.model))
    if filters.endpoint is not None:
        conditions.append(cell.endpoint == filters.endpoint)
    if filters.provider is not None:
        conditions.append(cell.provider == filters.provider)
    if filters.source is not None:
        conditions.append(cell.source == filters.source)
    if filters.api_key_id:
        conditions.append(match_any(cell.api_key_id, filters.api_key_id))
    if filters.counts_toward_budget is not None:
        conditions.append(cell.counts_toward_budget == filters.counts_toward_budget)
    if filters.deployment_paid is not None:
        conditions.append(cell.deployment_paid == filters.deployment_paid)
    return conditions


def _counted(cells: Any, status_filter: str | None) -> Any:
    """Rows that are requests, as the summaries count them: not the absorbed attempts, unless those are asked for."""
    if status_filter == "absorbed":
        return cells.c.rows
    return case((cells.c.status != "absorbed", cells.c.rows), else_=0)


def _sum(expr: Any, zero: Any = 0) -> Any:
    return func.coalesce(func.sum(expr), zero)


def _dimension_key(dimension: str, value: Any) -> Any:
    return None if dimension in _NULLABLE_DIMENSIONS and value == ROLLUP_NONE else value


def _status_code_key(value: Any) -> int | None:
    return None if value == ROLLUP_NO_STATUS_CODE else int(value)


def _totals_aggregates(cells: Any, status_filter: str | None) -> list[Any]:
    c = cells.c
    served = c.status != "absorbed"
    latency_sum = sa_cast(_sum(case((served, c.latency_ms_sum), else_=0)), Float)
    latency_count = _sum(case((served, c.latency_ms_count), else_=0))
    return [
        _sum(c.cost, 0.0).label("cost"),
        _sum(c.prompt_tokens).label("prompt_tokens"),
        _sum(c.completion_tokens).label("completion_tokens"),
        _sum(c.total_tokens).label("total_tokens"),
        _sum(c.cache_read_tokens).label("cache_read_tokens"),
        _sum(c.cache_write_tokens).label("cache_write_tokens"),
        _sum(c.cache_write_1h_tokens).label("cache_write_1h_tokens"),
        _sum(_counted(cells, status_filter)).label("request_count"),
        _sum(case((c.status == "error", c.rows), else_=0)).label("error_count"),
        (latency_sum / func.nullif(latency_count, 0)).label("avg_latency_ms"),
        _sum(case((c.status == "success", c.needs_pricing), else_=0)).label("unpriced_requests"),
        _sum(c.billed_input_tokens).label("billed_input_tokens"),
        _sum(c.billed_output_tokens).label("billed_output_tokens"),
        _sum(c.reasoning_tokens).label("reasoning_tokens"),
        _sum(c.deployment_paid_cost, 0.0).label("deployment_paid_cost"),
    ]


def _hour_runs(hours: Iterable[int]) -> list[tuple[int, int]]:
    """The hours given, joined into runs of consecutive ones."""
    runs: list[tuple[int, int]] = []
    for hour in sorted(set(hours)):
        if runs and hour == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], hour)
        else:
            runs.append((hour, hour))
    return runs


@dataclass(frozen=True)
class Coverage:
    """Every usage row from ``from_hour`` up to, not including, ``through_hour`` is in a cell."""

    from_hour: int
    through_hour: int


def _hour_start(hour: int) -> datetime:
    return datetime.fromtimestamp(hour * HOUR_S, UTC)


class UsageRollupRepository(BaseRepository[UsageHourly, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, UsageHourly)
        self._window_cells: tuple[CellWindow, Any] | None = None

    async def add_rows(self, ids: Sequence[str]) -> None:
        """Add usage rows already written, by id, to their cells, in one statement so its ordered
        select takes every cell's lock in the same order as any other writer's.

        Holds the rollup's lock shared until commit: a rebuild replaces cells from what it read,
        so one reading while these rows are uncommitted would write over what this adds.
        """
        if not ids:
            return
        dialect = dialect_name(self.db)
        if dialect == "postgresql":
            await self.db.execute(select(func.pg_advisory_xact_lock_shared(_LOCK_ID)))
        await self.db.execute(_add_statement(dialect), {"ids": list(ids)})

    async def rebuild(
        self, start_hour: int, end_hour: int, *, workspace_ids: Collection[uuid.UUID] | None = None
    ) -> None:
        """Build the cells of the hours from ``start_hour`` up to ``end_hour`` again from the usage log.

        Replaces rather than adds, so a concurrent writer's row lands once: a row
        committed before the read is in the rebuilt cell, and one committed after it
        adds to the rebuilt cell. A cell whose rows are all gone is removed.
        ``workspace_ids`` narrows the rebuild to those workspaces.
        """
        if workspace_ids is not None and not workspace_ids:
            return
        dialect = dialect_name(self.db)
        cells = [UsageHourly.hour >= start_hour, UsageHourly.hour < end_hour]
        if workspace_ids is not None:
            cells.append(UsageHourly.workspace_id.in_(list(workspace_ids)))
        await self.db.execute(delete(UsageHourly).where(*cells))
        rows = usage_cells(
            dialect, start=_hour_start(start_hour), end=_hour_start(end_hour), workspace_ids=workspace_ids
        )
        await self.db.execute(_upsert(dialect, rows, replace=True))

    async def rebuild_hours(self, hours: Mapping[uuid.UUID, Iterable[int]]) -> None:
        """Rebuild each workspace's cells for the hours given, a run of consecutive hours at a time."""
        for workspace_id, given in hours.items():
            for first, last in _hour_runs(given):
                await self.rebuild(first, last + 1, workspace_ids=[workspace_id])

    def _cells(self, window: CellWindow) -> Any:
        # Built once per window and shared by its reads: building it costs milliseconds of CPU.
        if self._window_cells is not None and self._window_cells[0] is window:
            return self._window_cells[1]
        dialect = dialect_name(self.db)
        names = _read_columns(dialect)
        parts: list[Select[Any]] = [
            select(*(getattr(UsageHourly, name).label(name) for name in names)).where(
                UsageHourly.hour >= window.first_hour,
                UsageHourly.hour < window.last_hour,
                *_kept_conditions(window.filters, window.scope),
            )
        ]
        for start, end in ((window.start, _hour_start(window.first_hour)), (_hour_start(window.last_hour), window.end)):
            if start < end:
                edge = replace(window.filters, start_date=start, end_date=end)
                conditions = usage_conditions(edge, window.scope, dialect)
                parts.append(usage_cells(dialect, conditions=conditions, keyed=False).order_by(None))
        cells = parts[0].subquery("cells") if len(parts) == 1 else union_all(*parts).subquery("cells")
        self._window_cells = (window, cells)
        return cells

    async def totals(self, window: CellWindow) -> UsageTotals:
        cells = self._cells(window)
        row = (await self.db.execute(select(*_totals_aggregates(cells, window.filters.status)))).one()
        return totals_from_mapping(row._mapping)

    async def summary_aggregates(self, window: CellWindow, *, dimensions: Mapping[str, int]) -> SummaryAggregates:
        """A dialect without GROUPING SETS (SQLite) keeps one query per dimension."""
        if not dimensions or dialect_name(self.db) != "postgresql":
            totals = await self.totals(window)
            return SummaryAggregates(
                totals=totals,
                groups={
                    name: await self.groups(
                        window,
                        dimension=name,
                        limit=FOLD_GROUP_CAP + 1 if name in _FOLDED_DIMENSIONS else limit,
                    )
                    for name, limit in dimensions.items()
                },
            )
        return await self._single_pass_aggregates(window, dimensions)

    async def _single_pass_aggregates(self, window: CellWindow, dimensions: Mapping[str, int]) -> SummaryAggregates:
        cells = self._cells(window)
        c = cells.c
        names = list(dimensions)
        columns = [c[CELL_DIMENSIONS[name]] for name in names]
        indicators = [func.grouping(column).label(f"grouping_{i}") for i, column in enumerate(columns)]
        values = [column.label(f"value_{i}") for i, column in enumerate(columns)]
        grouped = (
            select(*indicators, *values, *_totals_aggregates(cells, window.filters.status))
            .group_by(func.grouping_sets(*[tuple_(column) for column in columns], tuple_()))
            .subquery()
        )
        indicator_columns = [grouped.c[f"grouping_{i}"] for i in range(len(names))]
        ranked = select(
            grouped,
            func.row_number().over(partition_by=indicator_columns, order_by=grouped.c.cost.desc()).label("rank"),
        ).subquery()
        cap = case(
            *[
                (
                    ranked.c[f"grouping_{i}"] == 0,
                    FOLD_GROUP_CAP + 1 if name in _FOLDED_DIMENSIONS else dimensions[name],
                )
                for i, name in enumerate(names)
            ],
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
            dimension = names[index]
            groups[dimension].append(
                UsageGroupRow(
                    key=_dimension_key(dimension, mapping[f"value_{index}"]),
                    cost=float(mapping["cost"]),
                    tokens=int(mapping["billed_input_tokens"]) + int(mapping["billed_output_tokens"]),
                    requests=int(mapping["request_count"]),
                )
            )
        if totals is None:
            totals = await self.totals(window)
        return SummaryAggregates(totals=totals, groups=groups)

    async def groups(self, window: CellWindow, *, dimension: str, limit: int | None = None) -> list[UsageGroupRow]:
        """Groups of one dimension, by spend; an absent key reads as None."""
        cells = self._cells(window)
        column = cells.c[CELL_DIMENSIONS[dimension]]
        cost = _sum(cells.c.cost, 0.0)
        stmt = (
            select(
                column,
                cost,
                _sum(cells.c.billed_input_tokens + cells.c.billed_output_tokens),
                _sum(_counted(cells, window.filters.status)),
            )
            .group_by(column)
            .order_by(cost.desc())
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        rows = (await self.db.execute(stmt)).all()
        return [
            UsageGroupRow(
                key=_dimension_key(dimension, row[0]), cost=float(row[1]), tokens=int(row[2]), requests=int(row[3])
            )
            for row in rows
        ]

    async def errors_by_status_code(self, window: CellWindow, *, limit: int) -> list[tuple[int | None, int]]:
        cells = self._cells(window)
        requests = _sum(cells.c.rows)
        rows = (
            await self.db.execute(
                select(cells.c.status_code, requests)
                .where(cells.c.status == "error")
                .group_by(cells.c.status_code)
                .order_by(requests.desc())
                .limit(limit)
            )
        ).all()
        return [(_status_code_key(row[0]), int(row[1])) for row in rows]

    async def series(self, window: CellWindow, *, bucket: Bucket) -> list[UsageSeriesPoint]:
        cells = self._cells(window)
        c = cells.c
        # Epoch hours and days both start on a UTC hour or midnight, the grid the
        # usage log's own series buckets on.
        hours = 1 if bucket == "hour" else 24
        # SQL integer division truncates toward zero, so pre-1970 negative hours are floored.
        slot = (c.hour - (c.hour % hours + hours) % hours) // hours if hours > 1 else c.hour
        rows = (
            await self.db.execute(
                select(
                    slot,
                    _sum(c.cost, 0.0),
                    _sum(c.total_tokens),
                    _sum(_counted(cells, window.filters.status)),
                    _sum(case((c.status == "error", c.rows), else_=0)),
                    _sum(c.billed_input_tokens),
                    _sum(c.billed_cache_read_tokens),
                    _sum(c.billed_cache_write_tokens),
                    _sum(c.billed_output_tokens),
                ).group_by(slot)
            )
        ).all()
        return [
            UsageSeriesPoint(
                bucket_start=canonical_bucket(_hour_start(int(row[0]) * hours), bucket),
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

    async def lock(self) -> None:
        """Wait for a rebuild in progress to end and hold off another, for this transaction.

        A change to rows already written rebuilds their hours, and a pass that read
        those rows before the change would put the hours back as they were.
        """
        if dialect_name(self.db) != "postgresql":
            return
        await self.db.execute(select(func.pg_advisory_xact_lock(_LOCK_ID)))

    async def try_lock(self) -> bool:
        """Take the rollup's lock for this transaction, or say another holds it.

        One deployment runs several workers, and two rebuilding the same hours at
        once would each wait on the other's cells. SQLite has one writer at a time,
        so there is nothing to take there.
        """
        if dialect_name(self.db) != "postgresql":
            return True
        return bool((await self.db.execute(select(func.pg_try_advisory_xact_lock(_LOCK_ID)))).scalar_one())

    async def coverage(self) -> Coverage | None:
        """The hours whose cells hold every usage row, or None before any is built."""
        row = await self.db.get(UsageHourlyCoverage, _COVERAGE_ID)
        return Coverage(row.from_hour, row.through_hour) if row is not None else None

    async def set_coverage(self, coverage: Coverage) -> None:
        row = await self.db.get(UsageHourlyCoverage, _COVERAGE_ID)
        if row is None:
            self.db.add(
                UsageHourlyCoverage(id=_COVERAGE_ID, from_hour=coverage.from_hour, through_hour=coverage.through_hour)
            )
        else:
            row.from_hour, row.through_hour = coverage.from_hour, coverage.through_hour
        await self.db.flush()
