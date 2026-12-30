from __future__ import annotations

import asyncio
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gateway.exceptions.tools_exceptions import (
    McpServerConfigurationError,
    McpServerDeclarationError,
    RequestMcpServersDisallowedError,
)
from gateway.log_config import logger
from gateway.models.mcp import McpServerConfig
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError
from gateway.services.url_safety import UnsafeURLError, mcp_private_hosts, validate_mcp_url

if TYPE_CHECKING:
    from gateway.services._tool_loop import ToolBackend
    from gateway.services.model_access import McpAccess
    from gateway.services.tenancy.workspace_mcp_server_service import WorkspaceMcpServers
    from gateway.services.tools._mcp_sign_in import McpSignInNeeded

MCP_SERVER_TOKEN_UNREADABLE_DETAIL = "A configured MCP server's authorization token could not be read"
MCP_SERVER_URL_UNSAFE_DETAIL = "A configured MCP server's URL failed its safety check"
MCP_SERVER_NAME_COLLIDES_WITH_STORED_DETAIL = (
    "A request-supplied MCP server name collides with one of this workspace's stored servers"
)
MCP_SERVER_NAMES_NOT_UNIQUE_DETAIL = "Configured MCP servers do not have unique names"
INLINE_MCP_SERVER_REFUSED_DETAIL = (
    "This workspace does not let a request name MCP servers by URL. Use a stored server through mcp_server_ids, "
    "or ask a workspace admin to turn on Allow servers outside this list under MCP servers "
    "(request_mcp_servers_allowed)."
)
MCP_TOOL_SHADOWS_BUILTIN_DETAIL_TEMPLATE = (
    "An MCP server exposes a tool named {name!r}, which this request also declares as a gateway tool. "
    "Leave it out of the server's allowed_tools, or drop one of the two from the request."
)


def duplicate_mcp_server_name_detail(name: str) -> str:
    return f"Duplicate MCP server name {name!r}. mcp_servers entries must have unique names."


async def _validate_mcp_server_urls(
    mcp_servers: list[McpServerConfig],
    *,
    stored: bool = False,
    workspace_id: uuid.UUID | None = None,
) -> None:
    """A stored server's rejection is a fixed 500 detail with the reason logged, since echoing its
    host would leak endpoints.
    """
    try:
        await asyncio.gather(
            *(
                validate_mcp_url(
                    server.url,
                    has_authorization_token=bool(server.authorization_token),
                    private_hosts=mcp_private_hosts(),
                )
                for server in mcp_servers
            )
        )
    except UnsafeURLError as exc:
        if not stored:
            raise McpServerDeclarationError(str(exc)) from exc
        logger.error("Configured MCP server URL failed its safety check for workspace %s: %s", workspace_id, exc)
        raise McpServerConfigurationError(MCP_SERVER_URL_UNSAFE_DETAIL) from exc


async def _safe_attached(servers: list[McpServerConfig], workspace_id: uuid.UUID) -> list[McpServerConfig]:
    """A host that stops resolving to a public address is left out and logged, so it does not refuse
    every request of its workspace.
    """

    budget = next((server.attached_budget for server in servers if server.attached_budget is not None), None)
    left = budget.left() if budget is not None else None

    async def check(server: McpServerConfig) -> None:
        async with asyncio.timeout(left):
            await validate_mcp_url(
                server.url, has_authorization_token=bool(server.authorization_token), private_hosts=mcp_private_hosts()
            )

    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        checks = await asyncio.gather(*(check(server) for server in servers), return_exceptions=True)
    finally:
        # The checks run together, so the shared budget pays for their wall time once.
        if budget is not None:
            budget.charge(loop.time() - started)
    safe: list[McpServerConfig] = []
    for server, outcome in zip(servers, checks, strict=True):
        if isinstance(outcome, TimeoutError):
            logger.warning(
                "Attached MCP server left out for workspace %s server_id=%s: its URL check ran past the budget",
                workspace_id,
                server.stored_server_id,
            )
        elif isinstance(outcome, UnsafeURLError):
            logger.warning(
                "Attached MCP server left out for workspace %s server_id=%s: %s",
                workspace_id,
                server.stored_server_id,
                outcome,
            )
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            safe.append(server)
    return safe


# Tool fields through which a provider is handed MCP servers to dial itself: Gemini's ``Tool.mcp_servers``, in
# either of the spellings its SDK accepts.
_PROVIDER_MCP_FIELDS = frozenset({"mcp_servers", "mcpServers"})


def declares_provider_mcp(tools: Sequence[object] | None) -> bool:
    """An empty or null Gemini field carries none, so a tool declaring one alongside Google Search
    is not refused.
    """
    return any(
        isinstance(tool, dict) and (tool.get("type") == "mcp" or any(tool.get(field) for field in _PROVIDER_MCP_FIELDS))
        for tool in tools or ()
    )


@dataclass(frozen=True, slots=True)
class AdmittedMcpServers:
    servers: list[McpServerConfig] | None = None
    sign_in: list[McpSignInNeeded] = field(default_factory=list)


async def admit_mcp_servers(
    inline_servers: list[McpServerConfig] | None,
    server_ids: list[uuid.UUID] | None,
    *,
    servers: WorkspaceMcpServers,
    workspace_id: uuid.UUID,
    access: McpAccess,
    provider_mcp: bool = False,
    attach: bool = False,
) -> AdmittedMcpServers:
    """A stored ID whose access list grants the caller nothing is answered as unknown; an unsigned-
    in per-user server comes back in ``sign_in``.
    """
    mcp_servers = inline_servers
    if (mcp_servers or provider_mcp) and not access.may_declare_servers:
        raise RequestMcpServersDisallowedError(INLINE_MCP_SERVER_REFUSED_DETAIL)
    for inline in mcp_servers or []:
        inline.caller_tool_patterns = None
        inline.caller_access_source = None
        inline.stored_server_id = None
        inline.attached = False
        inline.renew_token = None
    # Each source is checked on its own, because a stored server's refusal carries a fixed detail. A
    # duplicate name collapses two servers into one client session.
    inline_names: set[str] = set()
    if mcp_servers:
        # Before the URL check, which resolves DNS for each server.
        for server in mcp_servers:
            if server.name in inline_names:
                raise McpServerDeclarationError(duplicate_mcp_server_name_detail(server.name))
            inline_names.add(server.name)
        await _validate_mcp_server_urls(mcp_servers)
    sign_in: list[McpSignInNeeded] = []
    if server_ids or attach:
        try:
            resolved = await servers.resolve_for_request(workspace_id, list(server_ids or []), access, attach=attach)
        except (SecretBoxUnavailableError, SecretDecryptionError) as exc:
            # The operator's problem, not the caller's, and the underlying message
            # names the environment variable, so it stays in the log.
            logger.error("MCP server token could not be decrypted for workspace %s: %s", workspace_id, exc)
            raise McpServerConfigurationError(MCP_SERVER_TOKEN_UNREADABLE_DETAIL) from exc
        # An attached server gives way to one the request brought under the same name, and never refuses it.
        stored_servers = [
            server for server in resolved.servers if not (server.attached and server.name in inline_names)
        ]
        sign_in = [need for need in resolved.sign_in if not (need.attached and need.name in inline_names)]
        named_servers = [server for server in stored_servers if not server.attached]
        await _validate_mcp_server_urls(named_servers, stored=True, workspace_id=workspace_id)
        stored_servers = named_servers + await _safe_attached(
            [server for server in stored_servers if server.attached], workspace_id
        )
        stored_name_counts = Counter(server.name for server in stored_servers)
        if len(stored_name_counts) != len(stored_servers):
            logger.error(
                "Stored MCP servers do not have unique names for workspace %s: %s",
                workspace_id,
                sorted(name for name, count in stored_name_counts.items() if count > 1),
            )
            raise McpServerConfigurationError(MCP_SERVER_NAMES_NOT_UNIQUE_DETAIL)
        # Gotcha: the detail does not repeat a stored name, but a caller can still guess one by probing.
        # A named server waiting on a sign-in collides as a connected one does; an attached one was dropped above.
        if inline_names & (stored_name_counts.keys() | {need.name for need in sign_in}):
            raise McpServerDeclarationError(MCP_SERVER_NAME_COLLIDES_WITH_STORED_DETAIL)
        if stored_servers or mcp_servers:
            mcp_servers = (mcp_servers or []) + stored_servers
    return AdmittedMcpServers(servers=mcp_servers, sign_in=sign_in)


def refuse_shadowed_builtin_tools(pool: ToolBackend, builtin_names: Iterable[str]) -> None:
    """Runs once the servers are connected, since only then are their tool names known. Neither tool
    is renamed: the model, the caps and the bill all know each one by its name.
    """
    for name in sorted(builtin_names):
        if pool.owns_tool(name):
            raise McpServerDeclarationError(MCP_TOOL_SHADOWS_BUILTIN_DETAIL_TEMPLATE.format(name=name))
