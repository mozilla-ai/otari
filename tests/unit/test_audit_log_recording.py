"""Every audited change is an audit_events row in the change's own transaction, naming who made it."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, cast

from sqlalchemy import Table, Uuid, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from gateway.core.change_audit import SECRET_SET, ChangeActor, ScopeKind, install_change_audit, set_change_actor
from gateway.models.audit import AuditEvent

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
