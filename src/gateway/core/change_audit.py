"""A model opts in with ``__audited__`` (columns whose values are recorded), ``__audited_secrets__``
(columns recorded only as set or unset), ``__audited_urls__`` (URL columns recorded with userinfo
and query values redacted) and ``__audit_scope__`` (how a row finds its organization and workspace).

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

from gateway.core.endpoint_urls import redact_url_secrets

SETTING_CHANGED_EVENT = "setting.changed"
# Old value of a column the session never loaded, so the change cannot say what it replaced.
UNLOADED = "<unloaded>"
SECRET_SET = "<set>"
AUDIT_TABLE = "audit_events"
_PENDING = "otari_audited_changes"
_COMMITTED = "otari_audited_committed"
_BEFORE_SNAPSHOT = "otari_audited_before_flush"

ScopeKind = Literal["organization", "workspace", "api_key", "budget", "ceiling", "workspace_member", "org_member"]
AuditScope = (
    tuple[ScopeKind, str]
    | tuple[Literal["organization_workspace"], str, str]
    | tuple[Literal["ceiling"], str, str, str]
)

_CEILING_LOOKUP_KINDS: dict[str, ScopeKind] = {
    "workspace": "workspace",
    "api_token": "api_key",
    "workspace_member": "workspace_member",
    "org_member": "org_member",
}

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


class ChangeActorMiddleware:
    """Starts every HTTP request with no actor and restores the prior context on exit."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = _actor.set(None)
        try:
            await self.app(scope, receive, send)
        finally:
            _actor.reset(token)


@dataclass
class _Diff:
    mapper: Mapper[Any]
    operation: str
    row: str
    scope_value: object
    columns: dict[str, tuple[object, object]] = field(default_factory=dict)
    resolved_scope: tuple[object, object] | None = None


def _audited(mapper: Mapper[Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    cls = mapper.class_
    return (
        getattr(cls, "__audited__", None) or (),
        getattr(cls, "__audited_secrets__", None) or (),
        getattr(cls, "__audited_urls__", None) or (),
    )


def _scope(mapper: Mapper[Any]) -> AuditScope | None:
    scope: AuditScope | None = getattr(mapper.class_, "__audit_scope__", None)
    return scope


def _extract_scope_value(scope: AuditScope | None, source: Mapping[str, Any]) -> object:
    if scope is None:
        return None
    if scope[0] in ("organization_workspace", "ceiling"):
        return tuple(source.get(col) for col in scope[1:])
    return source.get(scope[1])


def _redact_urls(value: object) -> object:
    if isinstance(value, str):
        return redact_url_secrets(value) if "://" in value else value
    if isinstance(value, Mapping):
        return {key: _redact_urls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_urls(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_urls(item) for item in value)
    return value


def _masked(name: str, value: object, secrets: Sequence[str], urls: Sequence[str] = ()) -> object:
    if value is UNLOADED:
        return value
    if name in secrets:
        return None if value is None else SECRET_SET
    if name in urls:
        return redact_url_secrets(value) if isinstance(value, str) else _redact_urls(value)
    return value


def _values_equal(old: object, new: object) -> bool:
    if old == new:
        return True
    if isinstance(old, enum.Enum) or isinstance(new, enum.Enum):
        old_val = old.value if isinstance(old, enum.Enum) else old
        new_val = new.value if isinstance(new, enum.Enum) else new
        return bool(old_val == new_val)
    return False


def _pk_in_filter(primary_key: Sequence[Column[Any]], keys: Sequence[tuple[Any, ...]]) -> Any:
    return primary_key[0].in_([key[0] for key in keys]) if len(primary_key) == 1 else tuple_(*primary_key).in_(keys)


def _object_diff(
    obj: object,
    operation: str,
    live_before: Mapping[tuple[Mapper[Any], tuple[Any, ...]], Mapping[str, Any]] | None = None,
    resolved_scope: tuple[object, object] | None = None,
) -> _Diff | None:
    state = instance_state(obj)
    mapper = state.mapper
    columns, secrets, urls = _audited(mapper)
    all_audited = (*columns, *secrets, *urls)
    if not all_audited:
        return None
    scope = _scope(mapper)
    pk = tuple(mapper.primary_key_from_instance(obj))
    diff = _Diff(
        mapper=mapper,
        operation=operation,
        row=",".join(str(part) for part in pk),
        scope_value=_extract_scope_value(scope, state.dict),
        resolved_scope=resolved_scope,
    )
    row_before = live_before.get((mapper, pk)) if operation == "update" and live_before else None
    for name in all_audited:
        if operation == "delete":
            if state.dict.get(name) is not None:
                diff.columns[name] = (_masked(name, state.dict[name], secrets, urls), None)
            continue
        if operation == "insert":
            value = state.dict.get(name)
            if value is not None:
                diff.columns[name] = (None, _masked(name, value, secrets, urls))
            continue
        history = state.attrs[name].history
        if not history.has_changes():
            continue
        new = history.added[0] if history.added else None
        if history.deleted:
            old: object = row_before[name] if row_before is not None and name in row_before else history.deleted[0]
            if row_before is not None and name in row_before and _values_equal(old, new):
                continue
        else:
            old = UNLOADED
        diff.columns[name] = (_masked(name, old, secrets, urls), _masked(name, new, secrets, urls))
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
    workspace_members = tables.get("workspace_member")
    if kind == "workspace_member" and workspace_members is not None and workspaces is not None:
        of_members = connection.execute(
            select(workspace_members.c.id, workspaces.c.organization_id, workspace_members.c.workspace_id)
            .join(workspaces, workspaces.c.id == workspace_members.c.workspace_id)
            .where(workspace_members.c.id.in_(_uuids(values)))
        )
        return {
            str(member_id): (organization_id, workspace_id) for member_id, organization_id, workspace_id in of_members
        }
    org_members = tables.get("organization_member")
    if kind == "org_member" and org_members is not None:
        of_org_members = connection.execute(
            select(org_members.c.id, org_members.c.organization_id).where(org_members.c.id.in_(_uuids(values)))
        )
        return {str(member_id): (organization_id, None) for member_id, organization_id in of_org_members}
    return {}


def _queue_scope_lookup(wanted: dict[ScopeKind, set[str]], scope: AuditScope, value: object) -> None:
    if scope[0] == "organization" or scope[0] == "organization_workspace" or value is None:
        return
    if scope[0] == "ceiling":
        scope_type, scope_id, budget_id = cast("tuple[object, object, object]", value)
        lookup_kind = _CEILING_LOOKUP_KINDS.get(str(scope_type)) if scope_type is not None else None
        if lookup_kind is not None and scope_id is not None:
            wanted.setdefault(lookup_kind, set()).add(str(scope_id))
        if budget_id is not None:
            wanted.setdefault("budget", set()).add(str(budget_id))
        return
    wanted.setdefault(scope[0], set()).add(str(value))


def _resolve_scope(
    resolved: Mapping[ScopeKind, Mapping[str, tuple[object, object]]], scope: AuditScope, value: object
) -> tuple[object, object]:
    if value is None:
        return None, None
    if scope[0] == "organization":
        return value, None
    if scope[0] == "organization_workspace":
        return cast("tuple[object, object]", value)
    if scope[0] == "ceiling":
        scope_type, scope_id, budget_id = cast("tuple[object, object, object]", value)
        if scope_type == "organization" and scope_id is not None:
            try:
                return uuid.UUID(str(scope_id)), None
            except ValueError:
                pass
        lookup_kind = _CEILING_LOOKUP_KINDS.get(str(scope_type)) if scope_type is not None else None
        if lookup_kind is not None and scope_id is not None:
            org_id, workspace_id = resolved.get(lookup_kind, {}).get(str(scope_id), (None, None))
            if org_id is not None:
                return org_id, workspace_id
        if budget_id is not None:
            return resolved.get("budget", {}).get(str(budget_id), (None, None))
        return None, None
    return resolved.get(scope[0], {}).get(str(value), (None, None))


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
        if diff.resolved_scope is not None:
            continue
        scope = _scope(diff.mapper)
        if scope is not None:
            _queue_scope_lookup(wanted, scope, diff.scope_value)
    resolved = {kind: _lookup(connection, tables, kind, values) for kind, values in wanted.items()}
    actor = _actor.get() or SYSTEM_ACTOR
    context = trace.get_current_span().get_span_context()
    trace_id = format(context.trace_id, "032x") if context.is_valid else None
    now = datetime.now(UTC)
    rows = []
    for diff in recordable:
        if diff.resolved_scope is not None:
            organization_id, workspace_id = diff.resolved_scope
        else:
            scope = _scope(diff.mapper)
            organization_id, workspace_id = (
                _resolve_scope(resolved, scope, diff.scope_value) if scope is not None else (None, None)
            )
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
                    name: {"old": _jsonable(old), "new": _jsonable(new)} for name, (old, new) in diff.columns.items()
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


def record_inserted_rows(session: Session, rows: Sequence[object]) -> None:
    """Record audited rows inserted through Core ON CONFLICT statements that bypass after_flush."""
    diffs = [diff for obj in rows if (diff := _object_diff(obj, "insert")) is not None]
    if diffs:
        _record(session.connection(), diffs)
        _stage_span_changes(session, diffs)


def _snapshot_before_flush(session: Session, _flush_context: UOWTransaction, _instances: object) -> None:
    session.info.pop(_BEFORE_SNAPSHOT, None)
    dirty_by_mapper: dict[Mapper[Any], tuple[list[tuple[Any, ...]], set[str]]] = {}
    for obj in session.dirty:
        state = instance_state(obj)
        mapper = state.mapper
        columns, secrets, urls = _audited(mapper)
        all_audited = (*columns, *secrets, *urls)
        if not all_audited:
            continue
        pk = tuple(mapper.primary_key_from_instance(obj))
        if not pk or any(part is None for part in pk):
            continue
        changed = {
            name
            for name in all_audited
            if state.attrs[name].history.has_changes() and state.attrs[name].history.deleted
        }
        if not changed:
            continue
        keys, cols = dirty_by_mapper.setdefault(mapper, ([], set()))
        keys.append(pk)
        cols.update(changed)

    pending_deletes: list[tuple[int, AuditScope, object, Mapping[str, Table]]] = []
    wanted: dict[ScopeKind, set[str]] = {}
    for obj in session.deleted:
        state = instance_state(obj)
        mapper = state.mapper
        columns, secrets, urls = _audited(mapper)
        if not (*columns, *secrets, *urls):
            continue
        scope = _scope(mapper)
        if scope is None or scope[0] == "organization" or scope[0] == "organization_workspace":
            continue
        scope_value = _extract_scope_value(scope, state.dict)
        _queue_scope_lookup(wanted, scope, scope_value)
        pending_deletes.append((id(obj), scope, scope_value, cast("Table", mapper.local_table).metadata.tables))

    if not dirty_by_mapper and not pending_deletes:
        return

    connection = session.connection()
    live_before: dict[tuple[Mapper[Any], tuple[Any, ...]], dict[str, Any]] = {}
    for mapper, (pk_tuples, changed_cols) in dirty_by_mapper.items():
        primary_key = cast("Sequence[Column[Any]]", mapper.primary_key)
        width = len(primary_key)
        col_names = sorted(changed_cols)
        selected_cols = [mapper.get_property(name).columns[0] for name in col_names]
        query = select(*primary_key, *selected_cols).where(_pk_in_filter(primary_key, pk_tuples))
        if connection.dialect.name == "postgresql":
            query = query.order_by(*primary_key).with_for_update(key_share=True)
        for row in connection.execute(query):
            live_before[(mapper, tuple(row[:width]))] = dict(zip(col_names, row[width:], strict=True))

    deleted_scopes: dict[int, tuple[object, object]] = {}
    if pending_deletes:
        tables = pending_deletes[0][3]
        resolved = {kind: _lookup(connection, tables, kind, values) for kind, values in wanted.items()}
        for obj_id, scope, scope_value, _ in pending_deletes:
            deleted_scopes[obj_id] = _resolve_scope(resolved, scope, scope_value)

    if live_before or deleted_scopes:
        session.info[_BEFORE_SNAPSHOT] = (live_before, deleted_scopes)


def _collect(session: Session, _flush_context: UOWTransaction) -> None:
    # After the flush, so a new row has its key, and before its history resets.
    live_before, deleted_scopes = session.info.pop(_BEFORE_SNAPSHOT, ({}, {}))
    diffs = [
        diff
        for operation, objects in (("insert", session.new), ("update", session.dirty), ("delete", session.deleted))
        for obj in objects
        if (
            diff := _object_diff(
                obj,
                operation,
                live_before=live_before if operation == "update" else None,
                resolved_scope=deleted_scopes.get(id(obj)) if operation == "delete" else None,
            )
        )
        is not None
    ]
    if diffs:
        _record(session.connection(), diffs)
        _stage_span_changes(session, diffs)


def _col_to_attr(mapper: Mapper[Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for prop in mapper.column_attrs:
        column = prop.columns[0]
        mapping[prop.key] = prop.key
        mapping[column.name] = prop.key
        mapping[column.key] = prop.key
    return mapping


def _statement_columns(state: ORMExecuteState, mapper: Mapper[Any]) -> set[str] | None:
    """The attribute names an UPDATE sets, or None when the statement does not say."""
    values = getattr(state.statement, "_values", None) or dict(getattr(state.statement, "_ordered_values", None) or ())
    if not values:
        return None
    col_to_attr = _col_to_attr(mapper)
    resolved: set[str] = set()
    for key in values:
        raw = key if isinstance(key, str) else getattr(key, "key", "")
        resolved.add(col_to_attr.get(raw, raw))
    return resolved


def _pk_batch_where(
    mapper: Mapper[Any], parameters: Sequence[Any], primary_key: Sequence[Column[Any]]
) -> tuple[Any, set[str]] | None:
    """Builds a PK IN filter and touched attribute set for executemany list-parameter updates."""
    if not parameters or not all(isinstance(row, Mapping) for row in parameters):
        return None
    col_to_attr = _col_to_attr(mapper)
    pk_attrs = {col_to_attr.get(col.key, col.name) for col in primary_key}
    pk_candidates = [(col_to_attr.get(col.key, col.name), col.name, col.key) for col in primary_key]
    keys: list[tuple[Any, ...]] = []
    touched: set[str] = set()
    for row in parameters:
        parts: list[Any] = []
        for candidates in pk_candidates:
            for candidate in candidates:
                if candidate in row:
                    parts.append(row[candidate])
                    break
            else:
                return None
        keys.append(tuple(parts))
        for raw_key in row:
            if isinstance(raw_key, str):
                attr = col_to_attr.get(raw_key, raw_key)
                if attr not in pk_attrs:
                    touched.add(attr)
    pk_filter = (
        primary_key[0].in_([key[0] for key in keys]) if len(primary_key) == 1 else tuple_(*primary_key).in_(keys)
    )
    return pk_filter, touched


def _bulk(state: ORMExecuteState) -> Any:
    """Reads the matched rows before and after the statement, since it carries no per-row history."""
    if not (state.is_update or state.is_delete) or state.bind_mapper is None:
        return None
    mapper = state.bind_mapper
    columns, secrets, urls = _audited(mapper)
    all_audited = (*columns, *secrets, *urls)
    if not all_audited:
        return None
    primary_key = cast("Sequence[Column[Any]]", mapper.primary_key)
    whereclause = getattr(state.statement, "whereclause", None)
    touched = _statement_columns(state, mapper) if state.is_update else None
    if whereclause is None and isinstance(state.parameters, list):
        if not state.is_update:
            return None
        batch = _pk_batch_where(mapper, state.parameters, primary_key)
        if batch is None:
            return None
        whereclause, batch_touched = batch
        touched = batch_touched if touched is None else touched | batch_touched
    elif whereclause is not None and state.is_update and isinstance(state.parameters, list):
        if not state.parameters or not all(isinstance(item, Mapping) for item in state.parameters):
            return None
        col_to_attr = _col_to_attr(mapper)
        pk_attrs = {col_to_attr.get(col.key, col.name) for col in primary_key}
        param_touched = {
            col_to_attr.get(raw_key, raw_key)
            for item in state.parameters
            for raw_key in item
            if isinstance(raw_key, str) and col_to_attr.get(raw_key, raw_key) not in pk_attrs
        }
        touched = param_touched if touched is None else touched | param_touched
    if state.is_update and touched is not None and touched.isdisjoint(all_audited):
        return None
    session = state.session
    if session.autoflush:
        session.flush()
    scope = _scope(mapper)
    audited_names = (
        tuple(name for name in all_audited if name in touched)
        if state.is_update and touched is not None
        else all_audited
    )
    names = tuple(dict.fromkeys((*audited_names, *(scope[1:] if scope else ()))))
    selected: dict[str, Column[Any]] = {name: mapper.get_property(name).columns[0] for name in names}
    width = len(primary_key)
    query = select(*primary_key, *selected.values())
    connection = session.connection()
    before_query = query.where(whereclause) if whereclause is not None else query
    if connection.dialect.name == "postgresql":
        # FOR NO KEY UPDATE on UPDATE matches Postgres's own lock strength, so FK checks
        # (FOR KEY SHARE) never deadlock while concurrent writers still serialize.
        before_query = before_query.order_by(*primary_key).with_for_update(key_share=state.is_update)
    before: dict[tuple[Any, ...], dict[str, Any]] = {}
    if whereclause is not None and isinstance(state.parameters, list):
        if not state.parameters or not all(isinstance(item, Mapping) for item in state.parameters):
            return None
        for param_dict in state.parameters:
            for row in connection.execute(before_query, param_dict):
                before.setdefault(tuple(row[:width]), dict(zip(selected, row[width:], strict=True)))
    else:
        params = state.parameters if isinstance(state.parameters, Mapping) else None
        for row in connection.execute(before_query, params):
            before[tuple(row[:width])] = dict(zip(selected, row[width:], strict=True))
    # Under READ COMMITTED, rows committed after this pre-read are not audited until PG 18 RETURNING OLD/NEW.
    result = state.invoke_statement()
    if not before or getattr(result, "rowcount", None) == 0:
        return result
    after: dict[tuple[Any, ...], dict[str, Any]] = {}
    if state.is_update:
        matched = _pk_in_filter(primary_key, list(before))
        after = {
            tuple(row[:width]): dict(zip(selected, row[width:], strict=True))
            for row in connection.execute(query.where(matched))
        }
    diffs = []
    for key, old in before.items():
        scope_source = after.get(key) or old if state.is_update else old
        diff = _Diff(
            mapper=mapper,
            operation="update" if state.is_update else "delete",
            row=",".join(str(part) for part in key),
            scope_value=_extract_scope_value(scope, scope_source),
        )
        new = after.get(key, {})
        for name in audited_names:
            if state.is_delete:
                if old[name] is not None:
                    diff.columns[name] = (_masked(name, old[name], secrets, urls), None)
            elif name in new and new[name] != old[name]:
                diff.columns[name] = (_masked(name, old[name], secrets, urls), _masked(name, new[name], secrets, urls))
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
    session.info.pop(_BEFORE_SNAPSHOT, None)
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
        event.listen(Session, "before_flush", _snapshot_before_flush)
        event.listen(Session, "after_flush", _collect)
        event.listen(Session, "do_orm_execute", _bulk)
        event.listen(Session, "after_commit", _mark_committed)
        event.listen(Session, "after_transaction_end", _settle)
