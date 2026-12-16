"""Small SQLAlchemy expression helpers shared across layers.

Lives in ``core`` so both the API routes (read filters) and the services (bulk
mutation selections) can build the same condition from the same code: the two must
agree exactly, because a bulk delete re-derives its target set server-side from the
filters the operator was shown.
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

# How many values one repeatable entity filter (model / user / API key) may carry.
# Far above what a chart can distinguish (a stacked series folds past eight groups),
# so it never binds a real comparison; it is there to keep a caller from posting an
# unbounded IN list. Shared by the read endpoints and the bulk-mutation selection
# body for the same reason ``match_any`` is shared: the count an operator confirms
# is taken over the read filters and the mutation re-derives its target set from the
# body, so a value set one side rejects and the other accepts breaks that agreement.
MAX_FILTER_VALUES = 50


def match_any(column: Any, value: str | list[str]) -> ColumnElement[bool]:
    """Match a column against one value or any of several.

    A single value stays an equality test so it uses the column's index the way a
    one-value filter always did; several become an ``IN``. An empty list would match
    nothing, so callers skip the condition entirely rather than emitting ``IN ()``.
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
    """Confine ``column`` to ``workspaces``. An empty set matches nothing rather than emitting ``IN ()``."""
    if isinstance(workspaces, Select):
        return cast("ColumnElement[bool]", column.in_(workspaces))
    ids = sorted(workspaces)
    if not ids:
        return false()
    return cast("ColumnElement[bool]", column == ids[0] if len(ids) == 1 else column.in_(ids))


LIKE_ESCAPE = "\\"


def contains_pattern(term: str) -> str:
    """A case-folded ``LIKE`` pattern matching ``term`` anywhere, for use with ``escape=LIKE_ESCAPE``.

    The wildcards are escaped, so searching for ``100%`` finds the rows that
    contain that text rather than every row: a search box takes whatever
    somebody types, and an unescaped ``%`` or ``_`` there is a wildcard nobody
    asked for.
    """
    escaped = term.lower()
    for character in (LIKE_ESCAPE, "%", "_"):
        escaped = escaped.replace(character, LIKE_ESCAPE + character)
    return f"%{escaped}%"


def utc_bound(value: datetime | None) -> datetime | None:
    """Pin an offset-less window bound to UTC.

    The date query params and selection bodies advertise ISO 8601, which parses to a
    naive value when the caller omits the offset. The driver then resolves it against
    the process's local timezone (asyncpg encodes ``timestamptz`` with
    ``astimezone``, which reads a naive datetime as local), so the same bound would
    select a different set of rows per deployment. Shared for the usual reason: a
    count an operator confirms and the delete that re-derives its target set from the
    same bound have to mean the same instant.
    """
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=UTC)


def utc_iso(value: datetime) -> str:
    """Serialize a stored timestamp as unambiguous UTC ISO-8601.

    SQLite does not persist a timezone-aware column's offset and hands it back
    naive, and a browser reads an offset-less timestamp in its own local zone, so a
    recent UTC event can land in the future. Treat a naive value as the UTC it was
    stored as; an aware one (PostgreSQL) passes through unchanged.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()


# Time-series granularity. Declared here rather than beside one of its readers
# because the read endpoints, the telemetry storage port, and its adapters all
# have to agree on the grid; a chart built from two of them lines up only if
# they bucket the same way.
BucketGrain = Literal["hour", "day"]


def dialect_name(db: AsyncSession) -> str:
    """The name of the dialect this session's engine speaks."""
    bind = db.get_bind()
    return bind.dialect.name


# How long an idempotent ingest insert waits on another transaction's lock. Two
# imports of the same events collide on the unique key, and the later insert
# waits for the earlier transaction to end, holding a pooled connection for up to
# the statement timeout. The sender retries a refused batch and the insert skips
# what already landed, so giving up early loses nothing.
INGEST_LOCK_TIMEOUT_MS = 2000


def _values_set_on(rows: Sequence[Any]) -> list[dict[str, Any]]:
    """The attributes each row has set, so a column a caller left out keeps its default."""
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
    """Insert ORM instances in one statement, skipping any whose ``conflict`` key exists.

    Returns ``returning`` for each row inserted, so the rows left out are the
    duplicates. ``ON CONFLICT DO NOTHING`` rather than catching the unique
    violation, so a collision costs no rollback and the transaction stays usable.
    Any other refusal (a foreign key, say) still raises.

    ``lock_timeout_ms`` bounds the wait on a colliding row another transaction has
    not committed yet; PostgreSQL then raises ``OperationalError``. SQLite has no
    row locks, so it is ignored there. Does not commit.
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
    """Insert ORM instances in one statement, replacing ``replace`` on any whose ``conflict`` key exists.

    ``ON CONFLICT DO UPDATE`` rather than a read and then a write: an insert of the
    same key that another transaction has not committed is waited for and then
    replaced, where a read would have missed it and collided. Does not commit.

    NOTE: This does not refresh an instance the session already holds, and reading
    the row again returns that same instance. A caller holding a row it replaced
    must refresh it (``AsyncSession.refresh``) to see the new values.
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
    """A SQL expression that truncates ``column`` to the bucket start, in UTC.

    PostgreSQL ``date_trunc`` honors the session ``TimeZone``, so UTC is pinned
    with ``AT TIME ZONE 'UTC'`` (``func.timezone``) rather than trusting engine
    config; otherwise buckets would silently shift per deployment and break
    across DST. SQLite ``strftime`` already normalizes any stored offset to UTC.
    ``bucket`` is a validated ``Literal`` (never raw client text), so there is
    no injection surface.
    """
    if dialect == "sqlite":
        fmt = "%Y-%m-%dT%H:00:00Z" if bucket == "hour" else "%Y-%m-%dT00:00:00Z"
        return func.strftime(fmt, column)
    # PostgreSQL (and anything else that speaks date_trunc).
    return func.date_trunc(bucket, func.timezone("UTC", column))


def canonical_bucket(value: Any, bucket: BucketGrain) -> str:
    """Normalize a bucket key to canonical ISO-8601 UTC (``YYYY-MM-DDTHH:00:00Z``).

    SQLite already returns that string; PostgreSQL returns a (naive, UTC) datetime.
    """
    if isinstance(value, str):
        return value
    dt: datetime = value
    fmt = "%Y-%m-%dT%H:00:00Z" if bucket == "hour" else "%Y-%m-%dT00:00:00Z"
    return dt.strftime(fmt)
