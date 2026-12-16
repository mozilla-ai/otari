import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from gateway.models.tools import WorkspaceMcpServer, WorkspaceMcpServerOverride
from gateway.repositories.tools import (
    McpServerAliasRepository,
    WorkspaceMcpServerOverrideRepository,
    WorkspaceMcpServerRepository,
)
from gateway.services.model_access import (
    McpAccess,
    clip_mcp_tool_patterns,
    expand_mcp_tool_patterns,
    mcp_read_tools,
)


@dataclass(frozen=True, slots=True)
class McpServerInWorkspace:
    """An organization's server reads through the workspace override, and every caller's tools are
    clipped to the organization's limit for the workspace.
    """

    row: WorkspaceMcpServer
    override: WorkspaceMcpServerOverride | None = None

    @property
    def id(self) -> uuid.UUID:
        return self.row.id

    @property
    def of_organization(self) -> bool:
        return self.row.workspace_id is None

    @property
    def visible(self) -> bool:
        if not self.of_organization:
            return True
        override = self.override
        return self.row.enabled and (override is None or (override.enabled and override.organization_tools != []))

    @property
    def enabled(self) -> bool:
        return self.row.enabled and self.visible

    @property
    def everyone_tools(self) -> list[str]:
        if self.override is not None and self.override.everyone_tools is not None:
            return list(self.override.everyone_tools)
        return list(self.row.everyone_tools)

    @property
    def attach_by_default(self) -> bool:
        if self.override is not None and self.override.attach_by_default is not None:
            return self.override.attach_by_default
        return self.row.attach_by_default

    @property
    def read_tools(self) -> list[str]:
        return mcp_read_tools(self.row.read_tools, self.row.read_tools_hinted)

    @property
    def tool_limit(self) -> list[str] | None:
        if self.override is None or self.override.organization_tools is None:
            return None
        return expand_mcp_tool_patterns(self.override.organization_tools, self.read_tools)

    def refused_by(self, access: McpAccess) -> str:
        if self.tool_limit is not None and access.patterns_for(self.id, self.everyone_tools, self.read_tools):
            return "organization"
        return access.decide(self.id, self.everyone_tools)[0]

    def patterns_for(self, access: McpAccess) -> list[str]:
        granted = access.patterns_for(self.id, self.everyone_tools, self.read_tools)
        limit = self.tool_limit
        return granted if limit is None else clip_mcp_tool_patterns(granted, limit)


class McpWorkspaceServers:
    def __init__(
        self,
        servers: WorkspaceMcpServerRepository,
        overrides: WorkspaceMcpServerOverrideRepository,
        aliases: McpServerAliasRepository,
    ) -> None:
        self._servers = servers
        self._overrides = overrides
        self._aliases = aliases

    async def seen_from(
        self, workspace_id: uuid.UUID, rows: Sequence[WorkspaceMcpServer], *, include_hidden: bool = False
    ) -> list[McpServerInWorkspace]:
        shared = [row.id for row in rows if row.workspace_id is None]
        overrides = await self._overrides.for_workspace(workspace_id, shared) if shared else {}
        views = [McpServerInWorkspace(row, overrides.get(row.id)) for row in rows]
        return [view for view in views if include_hidden or view.visible]

    async def reaches(self, workspace_id: uuid.UUID, row: WorkspaceMcpServer) -> bool:
        return bool(await self.seen_from(workspace_id, [row]))

    async def for_request(
        self,
        workspace_id: uuid.UUID,
        organization_id: uuid.UUID,
        server_ids: Collection[uuid.UUID],
        *,
        attached: bool,
    ) -> tuple[list[McpServerInWorkspace], dict[uuid.UUID, uuid.UUID]]:
        """An id of a folded or promoted server that is now off for the workspace names nothing, so
        the request skips it before any access rule.
        """
        named = list(dict.fromkeys(server_ids))
        rows = await self._servers.for_request(workspace_id, organization_id, named, attached=attached)
        views = await self.seen_from(workspace_id, rows, include_hidden=True)
        hidden = {view.id for view in views if not view.visible}
        found = {row.id for row in rows}
        unseen = [server_id for server_id in named if server_id not in found or server_id in hidden]
        targets = await self._aliases.targets(workspace_id, unseen) if unseen else {}
        if any(target not in found for target in targets.values()):
            swapped = list(dict.fromkeys(targets.get(server_id, server_id) for server_id in named))
            rows = await self._servers.for_request(workspace_id, organization_id, swapped, attached=attached)
            views = await self.seen_from(workspace_id, rows, include_hidden=True)
            hidden = {view.id for view in views if not view.visible}
        skipped = {given for given, target in targets.items() if target in hidden}
        names = {server_id: targets.get(server_id, server_id) for server_id in named if server_id not in skipped}
        return [view for view in views if view.visible], names

    async def swap_aliases(self, workspace_id: uuid.UUID, server_ids: Collection[uuid.UUID]) -> list[uuid.UUID]:
        ids = list(dict.fromkeys(server_ids))
        targets = await self._aliases.targets(workspace_id, ids) if ids else {}
        return list(dict.fromkeys(targets.get(server_id, server_id) for server_id in ids))

    async def every(
        self, workspace_id: uuid.UUID, organization_id: uuid.UUID, *, include_hidden: bool = False
    ) -> list[McpServerInWorkspace]:
        rows = await self._servers.in_workspace(workspace_id, organization_id)
        return await self.seen_from(workspace_id, rows, include_hidden=include_hidden)

    async def enabled(self, workspace_id: uuid.UUID, organization_id: uuid.UUID) -> list[McpServerInWorkspace]:
        rows = await self._servers.enabled_in_workspace(workspace_id, organization_id)
        return [view for view in await self.seen_from(workspace_id, rows) if view.enabled]
