"""Read filters and bulk selections must build the same condition, because a bulk delete re-derives
its target set from the filters shown.
"""

import json
import uuid
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast, overload

from sqlalchemy import (
    ColumnElement,
    Select,
    Text,
    and_,
    exists,
    false,
    func,
    literal,
    literal_column,
    or_,
    select,
    text,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from gateway.core.change_audit import record_inserted_rows

# Shared by read endpoints and bulk-mutation bodies so the count an operator confirms and the re-
# derived target set accept the same values.
MAX_FILTER_VALUES = 50


def match_any(column: Any, value: str | list[str]) -> ColumnElement[bool]:
    """An empty list would match nothing, so callers skip the condition rather than emit ``IN ()``;
    one value stays equality to use the index.
    """
    if isinstance(value, str):
        condition = column == value
    elif len(value) == 1:
        condition = column == value[0]
    else:
        condition = column.in_(value)
    return cast("ColumnElement[bool]", condition)


# JSON text respelled so that PostgreSQL can read it as JSONB, which refuses a NUL and half of a surrogate pair. Once an
# escaped backslash is spelled \u005c, every backslash left starts an escape. U+0001 then marks a respelled one, and is
# doubled where it was already there, so no two texts come out the same.
_RESPELLINGS = (
    (r"\\", r"\u005c"),
    (r"\u0001", r"\u0001\u0001"),
    (r"\u0000", r"\u0001z"),
    (r"\ud", r"\u0001d"),
    (r"\uD", r"\u0001d"),
)


def _respelled(json_text: str) -> str:
    for escape, spelling in _RESPELLINGS:
        json_text = json_text.replace(escape, spelling)
    return json_text


def readable_json(dialect: str, column: Any) -> Any:
    """A ``JSON`` column in the form ``json_member_in`` reads, which is not for showing.

    Some JSON reads differently on the two databases: a name given twice (SQLite
    looks at each, PostgreSQL at the last), an integer of 2**53 or more, which
    ``json.dumps`` writes as it is and SQLite rounds to a float, and a character
    past U+D000 left unescaped or escaped in capitals by another writer
    (PostgreSQL does not match it). No filter ``check_filter`` lets through
    tells the first two apart.
    """
    if dialect != "postgresql":
        return column
    json_text: Any = sql_cast(column, Text)
    for escape, spelling in _RESPELLINGS:
        json_text = func.replace(json_text, escape, spelling)
    return sql_cast(json_text, JSONB)


def json_member_in(
    dialect: str, members: Any, key: str, values: Iterable[str | bool | int | float]
) -> ColumnElement[bool]:
    """Whether an object read by ``readable_json`` has ``key`` with one of ``values``.

    Decoded values are compared, by type: ``"1"``, ``1`` and ``true`` stay apart,
    and ``1`` is ``1.0``. An absent key matches nothing. Numbers must lie strictly
    between -(2**53) and 2**53, past which SQLite and PostgreSQL round differently,
    and be 0 or at least 1e-50 either side of it: SQLite 3.50 reads some numbers
    nearer to 0 than about 1e-84 as their neighbor, so two of them compare equal.
    """
    if dialect == "postgresql":
        wanted = literal(_respelled(json.dumps(list(values))), Text)
        name = json.loads(_respelled(json.dumps(key)))
        return cast(
            "ColumnElement[bool]",
            members.op("->", return_type=JSONB)(literal(name, Text)).in_(
                select(func.jsonb_array_elements(sql_cast(wanted, JSONB), type_=JSONB))
            ),
        )
    # A member is found by its decoded name: how a name is quoted in a JSON path depends on the SQLite version.
    # Each list is read once for the whole statement, and a member's value once for each list.
    member = func.json_each(members).table_valued("key", "value", "type").alias("member")
    texts: list[str] = []
    numbers: list[int | float] = []
    types: list[str] = []
    for value in values:
        if isinstance(value, bool):
            types.append(json.dumps(value))
        elif isinstance(value, str):
            texts.append(value)
        else:
            numbers.append(value)
    found: list[ColumnElement[bool]] = [member.c.type.in_(types)] if types else []
    for listed, kinds in ((texts, ("text",)), (numbers, ("integer", "real"))):
        if listed:
            # Numbers go through SQLite's own JSON reader too, so both sides are rounded alike.
            one_of = func.json_each(literal(json.dumps(listed), Text)).table_valued("value").alias("wanted")
            found.append(and_(member.c.type.in_(kinds), member.c.value.in_(select(one_of.c.value))))
    return exists(
        select(literal_column("1")).select_from(member).where(member.c.key == literal(key, Text), or_(false(), *found))
    )


WorkspaceIds = Collection[uuid.UUID] | Select[uuid.UUID]
"""Some workspaces: their ids, or a subquery selecting them."""


def in_workspaces(column: Any, workspaces: WorkspaceIds) -> ColumnElement[bool]:
    if isinstance(workspaces, Select):
        return cast("ColumnElement[bool]", column.in_(workspaces))
    ids = sorted(workspaces)
    if not ids:
        return false()
    return cast("ColumnElement[bool]", column == ids[0] if len(ids) == 1 else column.in_(ids))


@dataclass(frozen=True)
class UsageScope:
    """Only explicit ``workspaces=None`` spans tenants. A reader sees their own rows
    plus all rows in the workspaces they manage, within that boundary.
    """

    workspaces: WorkspaceIds | None
    api_key_id: str | None = None
    reader_id: str | None = None
    managed_workspaces: frozenset[uuid.UUID] = frozenset()

    def conditions(
        self,
        workspace_id: InstrumentedAttribute[uuid.UUID],
        user_id: InstrumentedAttribute[str | None],
        api_key_id: InstrumentedAttribute[str | None],
    ) -> list[ColumnElement[bool]]:
        conditions: list[ColumnElement[bool]] = []
        if self.workspaces is not None:
            conditions.append(in_workspaces(workspace_id, self.workspaces))
        if self.reader_id is not None:
            # Management in one workspace never grants access to a colleague's rows in another.
            conditions.append(or_(user_id == self.reader_id, in_workspaces(workspace_id, self.managed_workspaces)))
        if self.api_key_id is not None:
            conditions.append(api_key_id == self.api_key_id)
        return conditions


LIKE_ESCAPE = "\\"


def contains_pattern(term: str) -> str:
    """Wildcards are escaped, so searching ``100%`` finds that text rather than every row."""
    escaped = term.lower()
    for character in (LIKE_ESCAPE, "%", "_"):
        escaped = escaped.replace(character, LIKE_ESCAPE + character)
    return f"%{escaped}%"


@overload
def utc_bound(value: datetime) -> datetime: ...
@overload
def utc_bound(value: None) -> None: ...
@overload
def utc_bound(value: datetime | None) -> datetime | None: ...
def utc_bound(value: datetime | None) -> datetime | None:
    """asyncpg reads a naive datetime as local, and SQLite drops an offset, so every bound, and every
    caller's time to be stored, is put in UTC.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    try:
        return value.astimezone(UTC)
    except OverflowError:
        # An offset can carry the first or last year past what a datetime holds.
        return (datetime.min if value.year == 1 else datetime.max).replace(tzinfo=UTC)


def utc_iso(value: datetime) -> str:
    """SQLite returns timezone-aware columns naive and a browser reads offset-less timestamps as
    local, so naive values are treated as UTC.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()


# Declared here because the read endpoints, the telemetry port and its adapters must bucket the same
# way for charts to line up.
BucketGrain = Literal["hour", "day"]


def dialect_name(db: AsyncSession) -> str:
    bind = db.get_bind()
    return bind.dialect.name


async def limit_lock_waits(db: AsyncSession, milliseconds: int) -> None:
    """For the rest of the transaction. Does nothing on SQLite, which has no lock on a row."""
    if dialect_name(db) == "postgresql":
        await db.execute(text(f"SET LOCAL lock_timeout = {int(milliseconds)}"))


# The insert skips what already landed and the sender retries a refused batch, so giving up early on
# a lock loses nothing.
INGEST_LOCK_TIMEOUT_MS = 2000


def _values_set_on(rows: Sequence[Any]) -> list[dict[str, Any]]:
    columns = {attr.key for attr in sa_inspect(type(rows[0])).column_attrs}
    return [{key: value for key, value in sa_inspect(row).dict.items() if key in columns} for row in rows]


async def insert_ignoring_duplicates(
    db: AsyncSession,
    rows: Sequence[Any],
    *,
    conflict: Sequence[Any],
    returning: Any,
    lock_timeout_ms: int | None = None,
) -> list[Any]:
    """ON CONFLICT DO NOTHING rather than catching the violation, so a collision costs no rollback;
    lock_timeout_ms is ignored on SQLite.
    """
    if not rows:
        return []
    model = type(rows[0])
    values = _values_set_on(rows)
    postgres = dialect_name(db) == "postgresql"
    if postgres and lock_timeout_ms is not None:
        await db.execute(text(f"SET LOCAL lock_timeout = {int(lock_timeout_ms)}"))
    insert = postgresql_insert if postgres else sqlite_insert
    statement = insert(model).on_conflict_do_nothing(index_elements=list(conflict)).returning(returning)
    inserted = list((await db.execute(statement, values)).scalars().all())
    if (
        inserted
        and returning is model
        and (getattr(model, "__audited__", None) or getattr(model, "__audited_secrets__", None))
    ):
        await db.run_sync(record_inserted_rows, inserted)
    return inserted


async def insert_replacing_duplicates(
    db: AsyncSession,
    rows: Sequence[Any],
    *,
    conflict: Sequence[Any],
    replace: Sequence[Any],
) -> None:
    """Does not refresh an instance the session already holds; a caller holding a replaced row must
    refresh it to see the new values.
    """
    if not rows:
        return
    model = type(rows[0])
    values = _values_set_on(rows)
    insert = postgresql_insert if dialect_name(db) == "postgresql" else sqlite_insert
    statement = insert(model)
    await db.execute(
        statement.on_conflict_do_update(
            index_elements=list(conflict),
            set_={column.key: getattr(statement.excluded, column.key) for column in replace},
        ),
        values,
    )


def bucket_expr(dialect: str, bucket: BucketGrain, column: Any) -> Any:
    """PostgreSQL date_trunc honors the session TimeZone, so UTC is pinned with func.timezone or
    buckets would shift per deployment.
    """
    if dialect == "sqlite":
        fmt = "%Y-%m-%dT%H:00:00Z" if bucket == "hour" else "%Y-%m-%dT00:00:00Z"
        return func.strftime(fmt, column)
    return func.date_trunc(bucket, func.timezone("UTC", column))


def canonical_bucket(value: Any, bucket: BucketGrain) -> str:
    if isinstance(value, str):
        return value
    dt: datetime = value
    fmt = "%Y-%m-%dT%H:00:00Z" if bucket == "hour" else "%Y-%m-%dT00:00:00Z"
    return dt.strftime(fmt)
