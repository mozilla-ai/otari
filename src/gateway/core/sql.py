"""Read filters and bulk selections must build the same condition, because a bulk delete re-derives
its target set from the filters shown.
"""

import json
import uuid
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, cast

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


# Once every escaped backslash is spelled \u005c, each backslash left starts an escape of its own.
_UNREADABLE_ESCAPES = (
    r"\\ud[89ab][0-9a-f]{2}(?!\\ud[c-f][0-9a-f]{2})"
    r"|(?<!\\ud[89ab][0-9a-f]{2})\\ud[c-f][0-9a-f]{2}"
    r"|\\u0000"
)


def readable_json(dialect: str, column: Any) -> Any:
    """A ``JSON`` column in the form ``json_member_in`` reads.

    PostgreSQL stores half a surrogate pair or a NUL in ``JSON`` and then fails
    every read inside that value, so there each becomes the replacement character.
    """
    if dialect != "postgresql":
        return column
    escapes_apart = func.replace(sql_cast(column, Text), "\\\\", "\\u005c")
    return sql_cast(func.regexp_replace(escapes_apart, _UNREADABLE_ESCAPES, r"\\ufffd", "gi"), JSONB)


def json_member_in(
    dialect: str, members: Any, key: str, values: Iterable[str | bool | int | float]
) -> ColumnElement[bool]:
    """Whether an object read by ``readable_json`` has ``key`` with one of ``values``.

    Decoded values are compared, by type: ``"1"``, ``1`` and ``true`` stay apart,
    and ``1`` is ``1.0``. An absent key matches nothing. Numbers must lie strictly
    between -(2**63) and 2**63, past which SQLite reads an integer as a float.
    """
    wanted = literal(json.dumps(list(values)), Text)
    if dialect == "postgresql":
        return cast(
            "ColumnElement[bool]",
            members.op("->", return_type=JSONB)(literal(key, Text)).in_(
                select(func.jsonb_array_elements(sql_cast(wanted, JSONB), type_=JSONB))
            ),
        )
    # A member is found by its decoded name: how a name is quoted in a JSON path depends on the SQLite version.
    member = func.json_each(members).table_valued("key", "value", "type").alias("member")
    value = func.json_each(wanted).table_valued("value", "type").alias("wanted")
    numeric = ("integer", "real")
    return exists(
        select(literal_column("1"))
        .select_from(member.join(value, member.c.value == value.c.value))
        .where(
            member.c.key == literal(key, Text),
            or_(member.c.type == value.c.type, and_(member.c.type.in_(numeric), value.c.type.in_(numeric))),
        )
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


LIKE_ESCAPE = "\\"


def contains_pattern(term: str) -> str:
    """Wildcards are escaped, so searching ``100%`` finds that text rather than every row."""
    escaped = term.lower()
    for character in (LIKE_ESCAPE, "%", "_"):
        escaped = escaped.replace(character, LIKE_ESCAPE + character)
    return f"%{escaped}%"


def utc_bound(value: datetime | None) -> datetime | None:
    """asyncpg reads a naive datetime as local, so an offset-less bound would select different rows
    per deployment; it is pinned to UTC.
    """
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=UTC)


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
    return list((await db.execute(statement, values)).scalars().all())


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
