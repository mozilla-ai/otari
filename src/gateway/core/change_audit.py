"""A model opts in with ``__audited__`` (columns whose values are recorded), ``__audited_secrets__``
(columns recorded only as set or unset) and ``__audit_scope__`` (how a row finds its organization).

Every audited change is an ``audit_events`` row written in the change's own transaction, and a
committed one is also an event on the request's span. ORM unit-of-work writes and ORM bulk
``update()``/``delete()`` statements are seen; Core statements, database cascades and writes outside
the application are not.
"""

import enum
import uuid
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Literal, cast

from opentelemetry import trace
from sqlalchemy import Column, Connection, Table, event, insert, select, tuple_
from sqlalchemy.orm import Mapper, ORMExecuteState, Session, SessionTransaction, UOWTransaction
from sqlalchemy.orm.attributes import instance_state

SETTING_CHANGED_EVENT = "setting.changed"
# Old value of a column the session never loaded, so the change cannot say what it replaced.
UNLOADED = "<unloaded>"
SECRET_SET = "<set>"
AUDIT_TABLE = "audit_events"
_PENDING = "otari_audited_changes"
_COMMITTED = "otari_audited_committed"

ScopeKind = Literal["organization", "workspace", "api_key", "budget"]

_Change = dict[str, str]


@dataclass(frozen=True)
class ChangeActor:
    kind: str
    user_id: uuid.UUID | None = None
    key_id: str | None = None


SYSTEM_ACTOR = ChangeActor("system")
_actor: ContextVar[ChangeActor | None] = ContextVar("otari_change_actor", default=None)


def set_change_actor(actor: ChangeActor) -> None:
    _actor.set(actor)


@dataclass
class _Diff:
    mapper: Mapper[Any]
    operation: str
    row: str
    scope_value: object
    columns: dict[str, tuple[object, object]] = field(default_factory=dict)


def _audited(mapper: Mapper[Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    cls = mapper.class_
    return getattr(cls, "__audited__", None) or (), getattr(cls, "__audited_secrets__", None) or ()


def _scope(mapper: Mapper[Any]) -> tuple[ScopeKind, str] | None:
    scope: tuple[ScopeKind, str] | None = getattr(mapper.class_, "__audit_scope__", None)
    return scope


def _masked(name: str, value: object, secrets: Sequence[str]) -> object:
    if name not in secrets or value is UNLOADED:
        return value
    return None if value is None else SECRET_SET


def _object_diff(obj: object, operation: str) -> _Diff | None:
    state = instance_state(obj)
    mapper = state.mapper
    columns, secrets = _audited(mapper)
    if not columns and not secrets:
        return None
    scope = _scope(mapper)
    diff = _Diff(
        mapper=mapper,
        operation=operation,
        row=",".join(str(part) for part in mapper.primary_key_from_instance(obj)),
        scope_value=state.dict.get(scope[1]) if scope else None,
    )
    for name in (*columns, *secrets):
        if operation == "delete":
            if state.dict.get(name) is not None:
                diff.columns[name] = (_masked(name, state.dict[name], secrets), None)
            continue
        history = state.attrs[name].history
        if not history.has_changes():
            continue
        if history.deleted:
            old: object = history.deleted[0]
        else:
            old = None if operation == "insert" else UNLOADED
        new = history.added[0] if history.added else None
        if operation == "insert" and new is None:
            continue
        diff.columns[name] = (_masked(name, old, secrets), _masked(name, new, secrets))
    return diff


def _span_change(diff: _Diff) -> _Change | None:
    if diff.operation != "delete" and not diff.columns:
        return None
    change = {
        "change.table": diff.mapper.local_table.description,
        "change.operation": diff.operation,
        "change.row": diff.row,
    }
    if diff.operation != "delete":
        for name, (old, new) in diff.columns.items():
            change[f"change.{name}"] = f"{UNLOADED if old is UNLOADED else repr(old)} -> {new!r}"
    return change


def _jsonable(value: object) -> object:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal | uuid.UUID):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, AbstractSet):
        return sorted(str(_jsonable(item)) for item in value)
    if isinstance(value, Iterable) and not isinstance(value, bytes):
        return [_jsonable(item) for item in value]
    return str(value)


def _uuids(values: Iterable[str]) -> list[uuid.UUID]:
    parsed = []
    for value in values:
        try:
            parsed.append(uuid.UUID(value))
        except ValueError:
            continue
    return parsed


def _lookup(
    connection: Connection, tables: Mapping[str, Table], kind: ScopeKind, values: set[str]
) -> dict[str, tuple[object, object]]:
    """Each scope value's (organization id, workspace id)."""
    workspaces = tables.get("workspace")
    if kind == "workspace" and workspaces is not None:
        in_workspaces = connection.execute(
            select(workspaces.c.id, workspaces.c.organization_id).where(workspaces.c.id.in_(_uuids(values)))
        )
        return {str(workspace_id): (organization_id, workspace_id) for workspace_id, organization_id in in_workspaces}
    keys = tables.get("api_keys")
    if kind == "api_key" and keys is not None and workspaces is not None:
        of_keys = connection.execute(
            select(keys.c.id, workspaces.c.organization_id, keys.c.workspace_id)
            .join(workspaces, workspaces.c.id == keys.c.workspace_id)
            .where(keys.c.id.in_(values))
        )
        return {key_id: (organization_id, workspace_id) for key_id, organization_id, workspace_id in of_keys}
    budgets = tables.get("budgets")
    if kind == "budget" and budgets is not None:
        of_budgets = connection.execute(
            select(budgets.c.budget_id, budgets.c.organization_id).where(budgets.c.budget_id.in_(values))
        )
        return {budget_id: (organization_id, None) for budget_id, organization_id in of_budgets}
    return {}


def _record(connection: Connection, diffs: Sequence[_Diff]) -> None:
    recordable = [diff for diff in diffs if diff.operation != "update" or diff.columns]
    if not recordable:
        return
    tables = cast("Table", recordable[0].mapper.local_table).metadata.tables
    audit_table = tables.get(AUDIT_TABLE)
    if audit_table is None:
        return
    wanted: dict[ScopeKind, set[str]] = {}
    for diff in recordable:
        scope = _scope(diff.mapper)
        if scope is not None and scope[0] != "organization" and diff.scope_value is not None:
            wanted.setdefault(scope[0], set()).add(str(diff.scope_value))
    resolved = {kind: _lookup(connection, tables, kind, values) for kind, values in wanted.items()}
    actor = _actor.get() or SYSTEM_ACTOR
    context = trace.get_current_span().get_span_context()
    trace_id = format(context.trace_id, "032x") if context.is_valid else None
    now = datetime.now(UTC)
    rows = []
    for diff in recordable:
        organization_id: object = None
        workspace_id: object = None
        scope = _scope(diff.mapper)
        if scope is not None and diff.scope_value is not None:
            if scope[0] == "organization":
                organization_id = diff.scope_value
            else:
                organization_id, workspace_id = resolved[scope[0]].get(str(diff.scope_value), (None, None))
        rows.append(
            {
                "occurred_at": now,
                "organization_id": organization_id,
                "workspace_id": workspace_id,
                "actor_kind": actor.kind,
                "actor_user_id": actor.user_id,
                "actor_key_id": actor.key_id,
                "resource_type": diff.mapper.local_table.description,
                "resource_id": diff.row,
                "action": "create" if diff.operation == "insert" else diff.operation,
                "changes": {
                    name: {"old": None if old is UNLOADED else _jsonable(old), "new": _jsonable(new)}
                    for name, (old, new) in diff.columns.items()
                },
                "trace_id": trace_id,
            }
        )
    connection.execute(insert(audit_table), rows)


def _innermost(session: Session) -> SessionTransaction | None:
    return session.get_nested_transaction() or session.get_transaction()


def _stage_span_changes(session: Session, diffs: Sequence[_Diff]) -> None:
    transaction = _innermost(session)
    changes = [change for diff in diffs if (change := _span_change(diff)) is not None]
    if transaction is None or not changes:
        return
    pending: dict[SessionTransaction, list[_Change]] = session.info.setdefault(_PENDING, {})
    pending.setdefault(transaction, []).extend(changes)


def _collect(session: Session, _flush_context: UOWTransaction) -> None:
    # After the flush, so a new row has its key, and before its history resets.
    diffs = [
        diff
        for operation, objects in (("insert", session.new), ("update", session.dirty), ("delete", session.deleted))
        for obj in objects
        if (diff := _object_diff(obj, operation)) is not None
    ]
    if diffs:
        _record(session.connection(), diffs)
        _stage_span_changes(session, diffs)


def _statement_columns(state: ORMExecuteState) -> set[str] | None:
    """The attribute names an UPDATE sets, or None when the statement does not say."""
    values = getattr(state.statement, "_values", None) or dict(getattr(state.statement, "_ordered_values", None) or ())
    if not values:
        return None
    return {key if isinstance(key, str) else getattr(key, "key", "") for key in values}


def _bulk(state: ORMExecuteState) -> Any:
    """Reads the matched rows before and after the statement, since it carries no per-row history."""
    if not (state.is_update or state.is_delete) or state.bind_mapper is None:
        return None
    mapper = state.bind_mapper
    columns, secrets = _audited(mapper)
    if not columns and not secrets:
        return None
    if state.is_update:
        touched = _statement_columns(state)
        if touched is not None and touched.isdisjoint((*columns, *secrets)):
            return None
    whereclause = getattr(state.statement, "whereclause", None)
    if whereclause is None:
        return None
    session = state.session
    if session.autoflush:
        session.flush()
    scope = _scope(mapper)
    names = (*columns, *secrets, *((scope[1],) if scope else ()))
    selected: dict[str, Column[Any]] = {name: mapper.get_property(name).columns[0] for name in names}
    primary_key = list(mapper.primary_key)
    width = len(primary_key)
    query = select(*primary_key, *selected.values())
    connection = session.connection()
    before = {
        tuple(row[:width]): dict(zip(selected, row[width:], strict=True))
        for row in connection.execute(query.where(whereclause))
    }
    result = state.invoke_statement()
    if not before:
        return result
    after: dict[tuple[Any, ...], dict[str, Any]] = {}
    if state.is_update:
        matched = (
            primary_key[0].in_([key[0] for key in before]) if width == 1 else tuple_(*primary_key).in_(list(before))
        )
        after = {
            tuple(row[:width]): dict(zip(selected, row[width:], strict=True))
            for row in connection.execute(query.where(matched))
        }
    diffs = []
    for key, old in before.items():
        diff = _Diff(
            mapper=mapper,
            operation="update" if state.is_update else "delete",
            row=",".join(str(part) for part in key),
            scope_value=old.get(scope[1]) if scope else None,
        )
        new = after.get(key, {})
        for name in (*columns, *secrets):
            if state.is_delete:
                if old[name] is not None:
                    diff.columns[name] = (_masked(name, old[name], secrets), None)
            elif name in new and new[name] != old[name]:
                diff.columns[name] = (_masked(name, old[name], secrets), _masked(name, new[name], secrets))
        diffs.append(diff)
    _record(connection, diffs)
    _stage_span_changes(session, diffs)
    return result


def _mark_committed(session: Session) -> None:
    # Fires for a released savepoint as well as the outermost commit, before either ends.
    transaction = _innermost(session)
    if transaction is not None and transaction in session.info.get(_PENDING, {}):
        session.info.setdefault(_COMMITTED, set()).add(transaction)


def _settle(session: Session, transaction: SessionTransaction) -> None:
    changes = session.info.get(_PENDING, {}).pop(transaction, None)
    committed = transaction in session.info.get(_COMMITTED, set())
    session.info.get(_COMMITTED, set()).discard(transaction)
    if not changes or not committed:
        return
    if transaction.parent is not None:
        session.info[_PENDING].setdefault(transaction.parent, []).extend(changes)
        return
    span = trace.get_current_span()
    for attributes in changes:
        span.add_event(SETTING_CHANGED_EVENT, attributes)


def install_change_audit() -> None:
    """Idempotent."""
    if not event.contains(Session, "after_flush", _collect):
        event.listen(Session, "after_flush", _collect)
        event.listen(Session, "do_orm_execute", _bulk)
        event.listen(Session, "after_commit", _mark_committed)
        event.listen(Session, "after_transaction_end", _settle)
