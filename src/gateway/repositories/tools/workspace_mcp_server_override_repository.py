import uuid
from collections.abc import Collection
from typing import Any, Never

from sqlalchemy import ColumnElement, delete, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import WorkspaceMcpServer, WorkspaceMcpServerOverride
from gateway.repositories.base_repository import BaseRepository


class WorkspaceMcpServerOverrideRepository(BaseRepository[WorkspaceMcpServerOverride, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, WorkspaceMcpServerOverride)

    async def find(self, *, workspace_id: uuid.UUID, server_id: uuid.UUID) -> WorkspaceMcpServerOverride | None:
        found = await self.db.execute(
            select(WorkspaceMcpServerOverride).where(
                WorkspaceMcpServerOverride.workspace_id == workspace_id,
                WorkspaceMcpServerOverride.server_id == server_id,
            )
        )
        return found.scalar_one_or_none()

    async def for_workspace(
        self, workspace_id: uuid.UUID, server_ids: Collection[uuid.UUID]
    ) -> dict[uuid.UUID, WorkspaceMcpServerOverride]:
        if not server_ids:
            return {}
        rows = await self.db.execute(
            select(WorkspaceMcpServerOverride).where(
                WorkspaceMcpServerOverride.workspace_id == workspace_id,
                WorkspaceMcpServerOverride.server_id.in_(list(server_ids)),
            )
        )
        return {override.server_id: override for override in rows.scalars().all()}

    async def for_server(self, server_id: uuid.UUID) -> list[WorkspaceMcpServerOverride]:
        rows = await self.db.execute(
            select(WorkspaceMcpServerOverride)
            .where(WorkspaceMcpServerOverride.server_id == server_id)
            .order_by(WorkspaceMcpServerOverride.created_at, WorkspaceMcpServerOverride.id)
        )
        return list(rows.scalars().all())

    async def attaching_workspace_ids(self) -> frozenset[uuid.UUID]:
        found = await self.db.execute(
            select(WorkspaceMcpServerOverride.workspace_id)
            .where(WorkspaceMcpServerOverride.attach_by_default.is_(True))
            .distinct()
        )
        return frozenset(found.scalars())

    async def save(
        self,
        override: WorkspaceMcpServerOverride | None,
        *,
        workspace_id: uuid.UUID,
        server: WorkspaceMcpServer,
        organization_tools: list[str] | None,
        enabled: bool,
        everyone_tools: list[str] | None,
        attach_by_default: bool | None,
    ) -> WorkspaceMcpServerOverride | None:
        """Only settings that differ from override as the caller read it are written, so a setting
        another writer stored meanwhile is kept.
        """
        if server.workspace_id is not None:
            raise ValueError(f"MCP server {server.id} is a workspace's own; only an organization's takes overrides")
        if override is not None and (override.workspace_id != workspace_id or override.server_id != server.id):
            raise ValueError("The override passed in is another workspace's or another server's")
        read = _settings(override)
        wanted = {
            "organization_tools": organization_tools,
            "enabled": enabled,
            "everyone_tools": everyone_tools,
            "attach_by_default": attach_by_default,
        }
        changed = {name: value for name, value in wanted.items() if value != read[name]}
        # Each pass is one other writer's change landing between this read and this write; a few settle it.
        for _ in range(_MAX_SAVE_PASSES):
            if override is None:
                merged = {**_DEFAULTS, **changed}
                if merged == _DEFAULTS:
                    return None
                # Inserts nothing where another writer's first override landed meanwhile; the next pass changes it.
                insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
                inserted = await self.db.execute(
                    insert(WorkspaceMcpServerOverride)
                    .values(
                        workspace_id=workspace_id, organization_id=server.organization_id, server_id=server.id, **merged
                    )
                    .on_conflict_do_nothing(
                        index_elements=[WorkspaceMcpServerOverride.workspace_id, WorkspaceMcpServerOverride.server_id]
                    )
                )
                override = await self.current(workspace_id, server.id)
                if getattr(inserted, "rowcount", 0) == 1:
                    return override
                continue
            if {**_settings(override), **changed} != _DEFAULTS:
                if changed:
                    # One statement that matches no row where another writer removed it meanwhile.
                    updated = await self.db.execute(
                        update(WorkspaceMcpServerOverride)
                        .where(WorkspaceMcpServerOverride.id == override.id)
                        .values(**changed)
                        .execution_options(synchronize_session=False)
                    )
                    if getattr(updated, "rowcount", 0) != 1:
                        override = await self.current(workspace_id, server.id)
                        continue
                return await self.current(workspace_id, server.id)
            # Removed only while the settings this caller left alone are still the defaults it read.
            kept: list[ColumnElement[bool]] = [_is_default(name) for name in _DEFAULTS if name not in changed]
            removed = await self.db.execute(
                delete(WorkspaceMcpServerOverride)
                .where(WorkspaceMcpServerOverride.id == override.id, *kept)
                .execution_options(synchronize_session=False)
            )
            if getattr(removed, "rowcount", 0) == 1:
                self.db.expunge(override)
                return None
            override = await self.current(workspace_id, server.id)
            if override is None:
                return None
        raise RuntimeError("the MCP server override kept changing under this write")

    async def current(self, workspace_id: uuid.UUID, server_id: uuid.UUID) -> WorkspaceMcpServerOverride | None:
        found = await self.db.execute(
            select(WorkspaceMcpServerOverride)
            .where(
                WorkspaceMcpServerOverride.workspace_id == workspace_id,
                WorkspaceMcpServerOverride.server_id == server_id,
            )
            .execution_options(populate_existing=True)
        )
        return found.scalar_one_or_none()

    async def remove(self, override: WorkspaceMcpServerOverride) -> None:
        await self.db.delete(override)
        await self.db.flush()


_MAX_SAVE_PASSES = 5

_DEFAULTS: dict[str, Any] = {
    "organization_tools": None,
    "enabled": True,
    "everyone_tools": None,
    "attach_by_default": None,
}


def _settings(override: WorkspaceMcpServerOverride | None) -> dict[str, Any]:
    if override is None:
        return dict(_DEFAULTS)
    return {name: getattr(override, name) for name in _DEFAULTS}


def _is_default(name: str) -> ColumnElement[bool]:
    column = getattr(WorkspaceMcpServerOverride, name)
    condition: ColumnElement[bool] = column.is_(True) if _DEFAULTS[name] is True else column.is_(None)
    return condition
