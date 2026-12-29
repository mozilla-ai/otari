"""Every audited change is an audit_events row in the change's own transaction, naming who made it."""

import asyncio
import enum
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, ClassVar, cast

from sqlalchemy import JSON, Table, Uuid, bindparam, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from gateway.core.change_audit import (
    SECRET_SET,
    UNLOADED,
    AuditScope,
    ChangeActor,
    ChangeActorMiddleware,
    ScopeKind,
    _actor,
    _jsonable,
    install_change_audit,
    set_change_actor,
)
from gateway.models.audit import AuditEvent
from gateway.schemas.audit import AUDIT_CSV_COLUMNS, audit_csv_row
from gateway.types.audit import AuditEntry

ORGANIZATION = uuid.UUID("00000000-0000-0000-0000-00000000000a")
WORKSPACE = uuid.UUID("00000000-0000-0000-0000-00000000000b")
PERSON = uuid.UUID("00000000-0000-0000-0000-00000000000c")


class _Base(DeclarativeBase):
    pass


AUDIT = cast("Table", AuditEvent.__table__).to_metadata(_Base.metadata)


class _Workspace(_Base):
    __tablename__ = "workspace"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid)


class _ApiKeyRef(_Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)


class _BudgetRef(_Base):
    __tablename__ = "budgets"

    budget_id: Mapped[str] = mapped_column(primary_key=True)
    organization_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)


class _FederationRule(_Base):
    __tablename__ = "audited_federation_rule"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("api_key", "api_key_id")
    __audited__: ClassVar[tuple[str, ...]] = ("subject",)

    id: Mapped[int] = mapped_column(primary_key=True)
    api_key_id: Mapped[str] = mapped_column()
    subject: Mapped[str] = mapped_column(default="")


class _ScopedBudget(_Base):
    __tablename__ = "audited_scoped_budget"
    __audit_scope__: ClassVar[AuditScope] = ("ceiling", "scope_type", "scope_id", "budget_id")
    __audited__: ClassVar[tuple[str, ...]] = ("name",)

    id: Mapped[int] = mapped_column(primary_key=True)
    scope_type: Mapped[str] = mapped_column(default="workspace")
    scope_id: Mapped[str] = mapped_column(default=str(WORKSPACE))
    budget_id: Mapped[str] = mapped_column()
    name: Mapped[str] = mapped_column(default="")


class _Aliased(_Base):
    __tablename__ = "audited_aliased"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("on",)

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    on: Mapped[str] = mapped_column("directions", default="input")


class _OrgWorkspace(_Base):
    __tablename__ = "audited_workspace"
    __audit_scope__: ClassVar[AuditScope] = ("organization_workspace", "organization_id", "id")
    __audited__: ClassVar[tuple[str, ...]] = ("name",)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    name: Mapped[str] = mapped_column(default="")


class _McpServer(_Base):
    __tablename__ = "audited_mcp_server"
    __audit_scope__: ClassVar[AuditScope] = ("organization_workspace", "organization_id", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("workspace_id", "name")
    __audited_urls__: ClassVar[tuple[str, ...]] = ("url",)

    id: Mapped[int] = mapped_column(primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    name: Mapped[str] = mapped_column(default="")
    url: Mapped[str] = mapped_column(default="")


class _GuardrailDef(_Base):
    __tablename__ = "audited_guardrail_def"
    __audit_scope__: ClassVar[AuditScope] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("name",)
    __audited_urls__: ClassVar[tuple[str, ...]] = ("create_kwargs",)

    id: Mapped[int] = mapped_column(primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    name: Mapped[str] = mapped_column(default="")
    create_kwargs: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class _Key(_Base):
    __tablename__ = "audited_key"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("name", "active")
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("token",)

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    name: Mapped[str] = mapped_column(default="")
    active: Mapped[bool] = mapped_column(default=True)
    token: Mapped[str | None] = mapped_column(default=None)
    last_used: Mapped[int] = mapped_column(default=0)


def _run(scenario: Callable[[AsyncSession], Awaitable[None]], actor: ChangeActor | None = None) -> list[dict[str, Any]]:
    """Run one scenario on a fresh database with one key, and return the audit rows it left."""
    install_change_audit()

    async def main() -> list[dict[str, Any]]:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(_Base.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as session:
                session.add(_Workspace(id=WORKSPACE, organization_id=ORGANIZATION))
                session.add(_Key(id=1, workspace_id=WORKSPACE, name="app", token="sk-secret-1"))
                await session.commit()
                await session.execute(AUDIT.delete())
                await session.commit()
            if actor is not None:
                set_change_actor(actor)
            async with sessions() as session:
                await scenario(session)
            async with sessions() as session:
                rows = (await session.execute(select(AUDIT).order_by(AUDIT.c.id))).mappings().all()
                return [dict(row) for row in rows]
        finally:
            await engine.dispose()

    return asyncio.run(main())


async def _rename(session: AsyncSession) -> None:
    key = await session.get(_Key, 1)
    assert key is not None
    key.name = "renamed"
    await session.commit()


def test_a_change_names_the_row_its_values_its_organization_and_its_actor() -> None:
    [row] = _run(_rename, ChangeActor("session", user_id=PERSON))

    assert row["resource_type"] == "audited_key"
    assert row["resource_id"] == "1"
    assert row["action"] == "update"
    assert row["changes"] == {"name": {"old": "app", "new": "renamed"}}
    assert (row["organization_id"], row["workspace_id"]) == (ORGANIZATION, WORKSPACE)
    assert (row["actor_kind"], row["actor_user_id"], row["actor_key_id"]) == ("session", PERSON, None)


def test_a_change_no_request_made_is_the_systems() -> None:
    [row] = _run(_rename)

    assert (row["actor_kind"], row["actor_user_id"]) == ("system", None)


def test_a_rolled_back_change_leaves_no_event() -> None:
    async def scenario(session: AsyncSession) -> None:
        key = await session.get(_Key, 1)
        assert key is not None
        key.name = "renamed"
        await session.flush()
        await session.rollback()

    assert _run(scenario) == []


def test_a_secret_is_recorded_as_set_or_unset_and_never_by_value() -> None:
    async def scenario(session: AsyncSession) -> None:
        key = await session.get(_Key, 1)
        assert key is not None
        key.token = "sk-secret-2"
        await session.commit()
        key.token = None
        await session.commit()

    rotated, cleared = _run(scenario)

    assert rotated["changes"] == {"token": {"old": SECRET_SET, "new": SECRET_SET}}
    assert cleared["changes"] == {"token": {"old": SECRET_SET, "new": None}}
    assert "sk-secret" not in repr([rotated, cleared])


def test_a_column_the_model_does_not_name_leaves_no_event() -> None:
    async def scenario(session: AsyncSession) -> None:
        key = await session.get(_Key, 1)
        assert key is not None
        key.last_used = 5
        await session.commit()

    assert _run(scenario) == []


def test_a_created_and_a_deleted_row_are_both_recorded() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_Key(id=2, workspace_id=WORKSPACE))
        old = await session.get(_Key, 1)
        assert old is not None
        await session.delete(old)
        await session.commit()

    rows = _run(scenario)

    created = next(row for row in rows if row["action"] == "create")
    deleted = next(row for row in rows if row["action"] == "delete")
    assert created["resource_id"] == "2"
    assert created["changes"] == {"name": {"old": None, "new": ""}, "active": {"old": None, "new": True}}
    assert deleted["resource_id"] == "1"
    assert deleted["changes"]["name"] == {"old": "app", "new": None}
    assert deleted["changes"]["token"] == {"old": SECRET_SET, "new": None}


def test_a_bulk_update_records_each_row_it_changed() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_Key(id=2, workspace_id=WORKSPACE, active=False))
        await session.commit()
        await session.execute(AUDIT.delete())
        await session.execute(update(_Key).where(_Key.workspace_id == WORKSPACE).values(active=False))
        await session.commit()

    [row] = _run(scenario, ChangeActor("api_key", key_id="key-1"))

    assert row["resource_id"] == "1"
    assert row["changes"] == {"active": {"old": True, "new": False}}
    assert row["organization_id"] == ORGANIZATION
    assert (row["actor_kind"], row["actor_key_id"]) == ("api_key", "key-1")


def test_a_bulk_update_of_unaudited_columns_leaves_no_event() -> None:
    async def scenario(session: AsyncSession) -> None:
        await session.execute(update(_Key).where(_Key.id == 1).values(last_used=9))
        await session.commit()

    assert _run(scenario) == []


def test_a_rolled_back_bulk_update_leaves_no_event() -> None:
    async def scenario(session: AsyncSession) -> None:
        await session.execute(update(_Key).where(_Key.id == 1).values(active=False))
        await session.rollback()

    assert _run(scenario) == []


def test_a_bulk_delete_records_deleted_values_and_respects_rollback() -> None:
    async def rollback_scenario(session: AsyncSession) -> None:
        await session.execute(delete(_Key).where(_Key.id == 1))
        await session.rollback()

    assert _run(rollback_scenario) == []

    async def commit_scenario(session: AsyncSession) -> None:
        await session.execute(delete(_Key).where(_Key.id == 1))
        await session.commit()

    [row] = _run(commit_scenario, ChangeActor("session", user_id=PERSON))

    assert row["action"] == "delete"
    assert row["resource_type"] == "audited_key"
    assert row["resource_id"] == "1"
    assert row["changes"] == {
        "name": {"old": "app", "new": None},
        "active": {"old": True, "new": None},
        "token": {"old": SECRET_SET, "new": None},
    }
    assert (row["organization_id"], row["workspace_id"]) == (ORGANIZATION, WORKSPACE)
    assert (row["actor_kind"], row["actor_user_id"]) == ("session", PERSON)


def test_api_key_and_budget_scopes_resolve_organization_and_workspace() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_ApiKeyRef(id="key-1", workspace_id=WORKSPACE))
        session.add(_BudgetRef(budget_id="budget-1", organization_id=ORGANIZATION))
        await session.flush()
        session.add(_FederationRule(id=1, api_key_id="key-1", subject="ci"))
        session.add(_ScopedBudget(id=1, budget_id="budget-1", name="team"))
        await session.commit()

    rows = _run(scenario)

    by_type = {row["resource_type"]: row for row in rows}
    rule_event = by_type["audited_federation_rule"]
    budget_event = by_type["audited_scoped_budget"]
    assert (rule_event["organization_id"], rule_event["workspace_id"]) == (ORGANIZATION, WORKSPACE)
    assert (budget_event["organization_id"], budget_event["workspace_id"]) == (ORGANIZATION, WORKSPACE)


def test_jsonable_serializes_non_primitive_values() -> None:
    class _Mode(enum.Enum):
        FAST = "fast"

    when = datetime(2026, 12, 17, 10, 30, tzinfo=UTC)
    day = date(2026, 12, 17)

    assert _jsonable(_Mode.FAST) == "fast"
    assert _jsonable(when) == "2026-12-17T10:30:00+00:00"
    assert _jsonable(day) == "2026-12-17"
    assert _jsonable(Decimal("12.50")) == "12.50"
    assert _jsonable(ORGANIZATION) == str(ORGANIZATION)
    assert _jsonable({"b", "a"}) == ["a", "b"]
    assert _jsonable({1: Decimal("2"), "nested": [_Mode.FAST]}) == {"1": "2", "nested": ["fast"]}
    assert _jsonable((1, "two")) == [1, "two"]


def test_change_actor_middleware_isolates_http_requests_and_restores_context() -> None:
    seen: list[ChangeActor | None] = []
    prior = ChangeActor("api_key", key_id="outer")

    async def app(scope: Any, _receive: Any, _send: Any) -> None:
        seen.append(_actor.get())
        set_change_actor(ChangeActor("session", user_id=PERSON))

    async def main() -> None:
        middleware = ChangeActorMiddleware(app)
        set_change_actor(prior)
        await middleware({"type": "http"}, None, None)
        assert _actor.get() == prior
        await middleware({"type": "http"}, None, None)
        assert _actor.get() == prior

    asyncio.run(main())
    assert seen == [None, None]


def test_aliased_column_name_is_audited_in_bulk_update() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_Aliased(id=1, workspace_id=WORKSPACE, on="input"))
        await session.commit()
        await session.execute(AUDIT.delete())
        await session.execute(update(_Aliased).where(_Aliased.id == 1).values(on="output"))
        await session.commit()

    [row] = _run(scenario)

    assert row["resource_type"] == "audited_aliased"
    assert row["changes"] == {"on": {"old": "input", "new": "output"}}


def test_unfiltered_bulk_delete_is_recorded() -> None:
    async def scenario(session: AsyncSession) -> None:
        await session.execute(delete(_Key))
        await session.commit()

    [row] = _run(scenario, ChangeActor("session", user_id=PERSON))

    assert row["action"] == "delete"
    assert row["resource_id"] == "1"
    assert row["changes"]["name"] == {"old": "app", "new": None}


def test_ceiling_scope_resolves_target_organization_for_deployment_owned_budget() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_BudgetRef(budget_id="deployment-budget", organization_id=None))
        await session.flush()
        session.add(
            _ScopedBudget(
                id=1,
                scope_type="organization",
                scope_id=str(ORGANIZATION),
                budget_id="deployment-budget",
                name="org-cap",
            )
        )
        session.add(
            _ScopedBudget(
                id=2,
                scope_type="workspace",
                scope_id=str(WORKSPACE),
                budget_id="deployment-budget",
                name="ws-cap",
            )
        )
        await session.commit()

    rows = _run(scenario)

    by_id = {row["resource_id"]: row for row in rows if row["resource_type"] == "audited_scoped_budget"}
    assert (by_id["1"]["organization_id"], by_id["1"]["workspace_id"]) == (ORGANIZATION, None)
    assert (by_id["2"]["organization_id"], by_id["2"]["workspace_id"]) == (ORGANIZATION, WORKSPACE)


def test_audit_csv_row_neutralizes_formula_leading_strings() -> None:
    event = AuditEvent(
        id=42,
        occurred_at=datetime(2026, 12, 21, 10, 0, tzinfo=UTC),
        organization_id=ORGANIZATION,
        workspace_id=WORKSPACE,
        actor_kind="session",
        actor_user_id=PERSON,
        actor_key_id="+key-1",
        resource_type="api_keys",
        resource_id="-row-1",
        action="update",
        changes={"name": {"old": "a", "new": "b"}},
        trace_id=None,
    )
    for formula in ("=cmd@example.com", "+1@example.com", "-x@example.com", "@x@example.com"):
        row = dict(zip(AUDIT_CSV_COLUMNS, audit_csv_row(AuditEntry(event=event, actor_email=formula)), strict=True))
        assert row["actor_email"] == f"'{formula}"
        assert row["actor_key_id"] == "'+key-1"
        assert row["resource_id"] == "'-row-1"
        assert row["id"] == 42
        assert row["changes"] == '{"name": {"new": "b", "old": "a"}}'

    normal = dict(
        zip(AUDIT_CSV_COLUMNS, audit_csv_row(AuditEntry(event=event, actor_email="admin@example.com")), strict=True)
    )
    assert normal["actor_email"] == "admin@example.com"


def test_list_parameter_bulk_update_by_primary_key_is_recorded() -> None:
    async def scenario(session: AsyncSession) -> None:
        await session.execute(update(_Key), [{"id": 1, "name": "batch-renamed"}])
        await session.commit()

    [row] = _run(scenario, ChangeActor("session", user_id=PERSON))

    assert row["action"] == "update"
    assert row["resource_id"] == "1"
    assert row["changes"] == {"name": {"old": "app", "new": "batch-renamed"}}

    async def untouched(session: AsyncSession) -> None:
        await session.execute(update(_Key), [{"id": 1, "last_used": 7}])
        await session.commit()

    assert _run(untouched, ChangeActor("session", user_id=PERSON)) == []

    async def mixed(session: AsyncSession) -> None:
        await session.execute(update(_Key).values(last_used=5), [{"id": 1, "name": "mixed-renamed"}])
        await session.commit()

    [mixed_row] = _run(mixed, ChangeActor("session", user_id=PERSON))
    assert mixed_row["action"] == "update"
    assert mixed_row["resource_id"] == "1"
    assert mixed_row["changes"] == {"name": {"old": "app", "new": "mixed-renamed"}}


def test_audited_url_redacts_credentials_on_create_update_bulk_and_delete() -> None:
    redacted = "https://user:***@mcp.example.com/sse?api_key=***"

    async def scenario(session: AsyncSession) -> None:
        server = _McpServer(
            id=1,
            organization_id=ORGANIZATION,
            workspace_id=WORKSPACE,
            name="docs",
            url="https://user:pass@mcp.example.com/sse?api_key=s1",
        )
        session.add(server)
        await session.commit()
        server.url = "https://user:pass@mcp.example.com/sse?api_key=s2"
        await session.commit()
        await session.execute(
            update(_McpServer).where(_McpServer.id == 1).values(url="https://user:pass@mcp.example.com/sse?api_key=s3")
        )
        await session.commit()
        await session.delete(server)
        await session.commit()

    rows = _run(scenario, ChangeActor("session", user_id=PERSON))
    created, orm_updated, bulk_updated, deleted = rows

    assert created["changes"]["url"] == {"old": None, "new": redacted}
    assert orm_updated["changes"] == {"url": {"old": redacted, "new": redacted}}
    assert bulk_updated["changes"] == {"url": {"old": redacted, "new": redacted}}
    assert deleted["changes"]["url"] == {"old": redacted, "new": None}
    rendered = repr(rows)
    for secret in ("user:pass", "api_key=s1", "api_key=s2", "api_key=s3"):
        assert secret not in rendered


def test_organization_workspace_scope_stamps_workspace_on_create_update_and_delete() -> None:
    async def scenario(session: AsyncSession) -> None:
        workspace = _OrgWorkspace(id=WORKSPACE, organization_id=ORGANIZATION, name="alpha")
        session.add(workspace)
        await session.commit()
        workspace.name = "beta"
        await session.commit()
        await session.delete(workspace)
        await session.commit()
        session.add(_McpServer(id=1, organization_id=ORGANIZATION, workspace_id=None, name="org-mcp", url="https://a"))
        session.add(
            _McpServer(id=2, organization_id=ORGANIZATION, workspace_id=WORKSPACE, name="ws-mcp", url="https://b")
        )
        await session.commit()

    rows = _run(scenario)
    ws_rows = [row for row in rows if row["resource_type"] == "audited_workspace"]
    mcp_rows = {row["resource_id"]: row for row in rows if row["resource_type"] == "audited_mcp_server"}

    assert [(r["action"], r["organization_id"], r["workspace_id"]) for r in ws_rows] == [
        ("create", ORGANIZATION, WORKSPACE),
        ("update", ORGANIZATION, WORKSPACE),
        ("delete", ORGANIZATION, WORKSPACE),
    ]
    assert (mcp_rows["1"]["organization_id"], mcp_rows["1"]["workspace_id"]) == (ORGANIZATION, None)
    assert (mcp_rows["2"]["organization_id"], mcp_rows["2"]["workspace_id"]) == (ORGANIZATION, WORKSPACE)


def test_nested_url_credentials_in_json_are_redacted() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(
            _GuardrailDef(
                id=1,
                organization_id=ORGANIZATION,
                name="shield",
                create_kwargs={
                    "endpoint": "https://user:pass@guard.example.com/check?token=s1",
                    "nested": [{"url": "https://tok@other.example.com?key=s2"}],
                    "contact": "sec@example.com",
                    "note": "a=b",
                },
            )
        )
        await session.commit()

    [row] = _run(scenario)
    kwargs = row["changes"]["create_kwargs"]["new"]
    assert kwargs["endpoint"] == "https://user:***@guard.example.com/check?token=***"
    assert kwargs["nested"] == [{"url": "https://***@other.example.com?key=***"}]
    assert kwargs["contact"] == "sec@example.com"
    assert kwargs["note"] == "a=b"


def test_before_flush_live_preread_skips_stale_duplicate_update() -> None:
    install_change_audit()

    async def main() -> list[dict[str, Any]]:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(_Base.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as seed:
                seed.add(_Workspace(id=WORKSPACE, organization_id=ORGANIZATION))
                seed.add(_Key(id=1, workspace_id=WORKSPACE, name="old"))
                await seed.commit()
                await seed.execute(AUDIT.delete())
                await seed.commit()
            async with sessions() as s1, sessions() as s2:
                k1 = await s1.get(_Key, 1)
                k2 = await s2.get(_Key, 1)
                assert k1 is not None and k2 is not None
                k1.name = "new"
                await s1.commit()
                k2.name = "new"
                await s2.commit()
            async with sessions() as reader:
                rows = (await reader.execute(select(AUDIT).order_by(AUDIT.c.id))).mappings().all()
                return [dict(row) for row in rows]
        finally:
            await engine.dispose()

    [row] = asyncio.run(main())
    assert row["changes"] == {"name": {"old": "old", "new": "new"}}


def test_bulk_update_with_bindparam_whereclause_and_list_parameters() -> None:
    async def scenario(session: AsyncSession) -> None:
        session.add(_Key(id=2, workspace_id=WORKSPACE, name="second"))
        await session.commit()
        await session.execute(AUDIT.delete())
        await session.execute(
            update(_Key).where(_Key.id == bindparam("b_id")).values(name=bindparam("new_name")),
            [{"b_id": 1, "new_name": "one-new"}, {"b_id": 2, "new_name": "two-new"}],
            execution_options={"synchronize_session": None, "dml_strategy": "core_only"},
        )
        await session.commit()
        await session.execute(
            update(_Key).where(_Key.name == bindparam("old_name")).values(last_used=5),
            [{"id": 1, "old_name": "one-new", "name": "one-final"}],
            execution_options={"synchronize_session": None},
        )
        await session.commit()

    rows = _run(scenario)
    assert [(row["resource_id"], row["changes"]) for row in rows] == [
        ("1", {"name": {"old": "app", "new": "one-new"}}),
        ("2", {"name": {"old": "second", "new": "two-new"}}),
        ("1", {"name": {"old": "one-new", "new": "one-final"}}),
    ]


def test_same_flush_parent_and_child_delete_preserves_child_scope() -> None:
    async def scenario(session: AsyncSession) -> None:
        parent = _ApiKeyRef(id="key-del", workspace_id=WORKSPACE)
        child = _FederationRule(id=1, api_key_id="key-del", subject="sub")
        session.add_all([parent, child])
        await session.commit()
        await session.execute(AUDIT.delete())
        await session.delete(parent)
        await session.delete(child)
        await session.commit()

    [row] = _run(scenario)
    assert row["resource_type"] == "audited_federation_rule"
    assert row["action"] == "delete"
    assert (row["organization_id"], row["workspace_id"]) == (ORGANIZATION, WORKSPACE)


def test_unloaded_attribute_is_persisted_as_unloaded_sentinel() -> None:
    async def scenario(session: AsyncSession) -> None:
        key = await session.get(_Key, 1)
        assert key is not None
        session.expire(key, ["name"])
        key.name = "after-expire"
        await session.commit()

    [row] = _run(scenario)
    assert row["changes"] == {"name": {"old": UNLOADED, "new": "after-expire"}}


def test_bulk_update_scope_column_change_stamps_new_scope() -> None:
    other_ws = uuid.UUID("00000000-0000-0000-0000-00000000000d")

    async def scenario(session: AsyncSession) -> None:
        session.add(_Workspace(id=other_ws, organization_id=ORGANIZATION))
        session.add(_McpServer(id=1, organization_id=ORGANIZATION, workspace_id=WORKSPACE, name="s", url="https://a"))
        await session.commit()
        await session.execute(AUDIT.delete())
        await session.execute(update(_McpServer).where(_McpServer.id == 1).values(workspace_id=other_ws))
        await session.commit()

    [row] = _run(scenario)
    assert row["changes"] == {"workspace_id": {"old": str(WORKSPACE), "new": str(other_ws)}}
    assert (row["organization_id"], row["workspace_id"]) == (ORGANIZATION, other_ws)
