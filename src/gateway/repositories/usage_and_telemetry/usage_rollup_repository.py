"""Data access for ``usage_hourly``, the usage log summed by hour. Flushes, never commits.

The cells are kept exact as the usage log changes:

* every ORM insert of a usage row adds it to its cell in the same flush
  (:func:`install_usage_rollup`), so a row and its cell commit or roll back together;
* an insert that bypasses the ORM adds its rows with :meth:`UsageRollupRepository.add_rows`;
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
from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import Connection, Select, Table, delete, event, func, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, UOWTransaction

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageHourly, UsageHourlyCoverage
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.usage_and_telemetry.usage_log_repository import HOUR_S, usage_cells, usage_ids

# Rows per statement when a flush adds many: the ids go into an ``IN`` list.
_ADD_CHUNK = 500
_COVERAGE_ID = 1
# The advisory lock the rollup's refresh takes, an arbitrary constant.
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
            if column.name not in key
        },
    )


@functools.cache
def _add_statement(dialect: str) -> Any:
    # Built once: a fresh build of this statement costs about a millisecond of CPU per flush.
    return _upsert(dialect, usage_cells(dialect, by_ids=True), replace=False)


def _chunks(ids: Sequence[str]) -> list[Sequence[str]]:
    return [ids[start : start + _ADD_CHUNK] for start in range(0, len(ids), _ADD_CHUNK)]


def _hour_runs(hours: Iterable[int]) -> list[tuple[int, int]]:
    """The hours given, joined into runs of consecutive ones."""
    runs: list[tuple[int, int]] = []
    for hour in sorted(set(hours)):
        if runs and hour == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], hour)
        else:
            runs.append((hour, hour))
    return runs


def _hour_start(hour: int) -> datetime:
    return datetime.fromtimestamp(hour * HOUR_S, UTC)


class UsageRollupRepository(BaseRepository[UsageHourly, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, UsageHourly)

    async def add_rows(self, ids: Sequence[str]) -> None:
        """Add usage rows already written, by id, to their cells. For an insert that bypasses the ORM."""
        statement = _add_statement(dialect_name(self.db))
        for chunk in _chunks(ids):
            await self.db.execute(statement, {"ids": list(chunk)})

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

    async def covered_from(self) -> int | None:
        """The hour from which every usage row is in a cell, or None before any is built."""
        row = await self.db.get(UsageHourlyCoverage, _COVERAGE_ID)
        return row.from_hour if row is not None else None

    async def set_covered_from(self, hour: int) -> None:
        row = await self.db.get(UsageHourlyCoverage, _COVERAGE_ID)
        if row is None:
            self.db.add(UsageHourlyCoverage(id=_COVERAGE_ID, from_hour=hour))
        else:
            row.from_hour = hour
        await self.db.flush()


def _add_flushed(session: Session, _flush_context: UOWTransaction) -> None:
    # After the flush, so the new rows are in the table to be read back, and on the
    # flush's own connection, so the cells commit or roll back with them.
    ids = usage_ids(session.new)
    if not ids:
        return
    connection: Connection = session.connection()
    statement = _add_statement(connection.dialect.name)
    for chunk in _chunks(ids):
        connection.execute(statement, {"ids": list(chunk)})


def install_usage_rollup() -> None:
    """Add every usage row an ORM session inserts to its cell. Idempotent."""
    if not event.contains(Session, "after_flush", _add_flushed):
        event.listen(Session, "after_flush", _add_flushed)
