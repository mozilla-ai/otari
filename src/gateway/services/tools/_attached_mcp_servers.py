"""A process-wide set refreshed on a TTL and after a server write, so a server attached on another
worker is omitted until its next refresh.
"""

import asyncio
import uuid
from collections.abc import Callable
from typing import ClassVar

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import create_unit_of_work
from gateway.log_config import logger
from gateway.repositories.tools import WorkspaceMcpServerOverrideRepository, WorkspaceMcpServerRepository

ATTACHED_MCP_SERVERS_CACHE_TTL_SECONDS = 30.0


class AttachedMcpServerIndex:
    _workspaces: ClassVar[frozenset[uuid.UUID]] = frozenset()
    _organizations: ClassVar[frozenset[uuid.UUID]] = frozenset()
    _refresh_count: ClassVar[int] = 0
    _applied_refresh: ClassVar[int] = 0

    @classmethod
    def has_attached(cls, workspace_id: uuid.UUID | None, organization_id: uuid.UUID | None = None) -> bool:
        if workspace_id is None:
            return False
        return workspace_id in cls._workspaces or (
            organization_id is not None and organization_id in cls._organizations
        )

    @classmethod
    async def refresh(
        cls, servers: WorkspaceMcpServerRepository, overrides: WorkspaceMcpServerOverrideRepository
    ) -> None:
        """Numbered before the read, so a refresh whose read began earlier never replaces what a
        later one already applied.
        """
        cls._refresh_count += 1
        number = cls._refresh_count
        workspaces = await servers.attached_workspace_ids() | await overrides.attaching_workspace_ids()
        organizations = await servers.attached_organization_ids()
        if number < cls._applied_refresh:
            return
        cls._workspaces, cls._organizations, cls._applied_refresh = workspaces, organizations, number

    @classmethod
    async def refresh_after_write(cls) -> None:
        """A failure is logged and left to the periodic refresher: the write is already durable, so
        its caller must not be told it failed.
        """
        await cls._refresh_or_log(logger.warning, "Attached MCP server refresh after a write failed")

    @classmethod
    def reset(cls) -> None:
        cls._workspaces, cls._organizations, cls._applied_refresh = frozenset(), frozenset(), 0

    @classmethod
    async def _refresh_on_a_session_of_its_own(cls) -> None:
        async with create_unit_of_work() as uow, uow:
            await cls.refresh(WorkspaceMcpServerRepository(uow), WorkspaceMcpServerOverrideRepository(uow))

    @classmethod
    async def _refresh_or_log(cls, log: Callable[..., None], message: str) -> None:
        try:
            await cls._refresh_on_a_session_of_its_own()
        except DATABASE_ERRORS as exc:
            log("%s: %s", message, describe_database_error(exc))
        except Exception as exc:  # noqa: BLE001 - the periodic refresher retries
            log("%s: %s", message, type(exc).__name__)

    @classmethod
    async def load_at_startup(cls) -> None:
        cls.reset()
        await cls._refresh_or_log(
            logger.error, "Failed to load the workspaces with attached MCP servers; continuing with none cached"
        )

    @classmethod
    async def run_refresher(cls, interval: float = ATTACHED_MCP_SERVERS_CACHE_TTL_SECONDS) -> None:
        while True:
            await asyncio.sleep(interval)
            await cls._refresh_or_log(logger.warning, f"Attached MCP server refresh failed; retrying in {interval}s")
