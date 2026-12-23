"""A background refresh reads the workspaces of the organizations it names, not the whole deployment's."""

import asyncio
import uuid
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.models.tenancy import Organization, Workspace
from gateway.repositories.tenancy import workspace_repository
from gateway.services.tenancy.authorization import workspace_organizations


def test_only_the_named_organizations_workspaces_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace_repository, "_ORGANIZATION_CHUNK", 1)

    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'workspaces.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            named, also_named, other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            first, second, third, unread = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                session.add_all(
                    [
                        Organization(id=named, name="Named", slug="named"),
                        Organization(id=also_named, name="Also named", slug="also-named"),
                        Organization(id=other, name="Other", slug="other"),
                        Workspace(id=first, organization_id=named, name="first"),
                        Workspace(id=second, organization_id=named, name="second"),
                        Workspace(id=third, organization_id=also_named, name="third"),
                        Workspace(id=unread, organization_id=other, name="unread"),
                    ]
                )
                await session.commit()

                assert await workspace_organizations(session, {named, also_named}) == {
                    first: named,
                    second: named,
                    third: also_named,
                }
                assert await workspace_organizations(session, []) == {}
        finally:
            await engine.dispose()

    asyncio.run(main())
