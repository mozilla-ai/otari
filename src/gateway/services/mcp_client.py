from __future__ import annotations

import asyncio
import contextlib
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import anyio
import anyio.lowlevel
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import ListToolsResult, PaginatedRequestParams

from gateway.exceptions.tools_exceptions import (
    McpServerDeclarationError,
    McpSessionsInterruptedError,
    McpSignInRequiredError,
)
from gateway.log_config import logger
from gateway.models.mcp import AttachedTimeBudget, is_mcp_tool_exposed
from gateway.services.mcp_stateless import (
    CODE_TOOL_NOT_ALLOWED,
    DISCOVERY_MAX_PAGES,
    catalog_of,
    closed_with,
    failure_class,
    refuse_rejected_token,
    refused_token,
)
from gateway.services.model_access import is_mcp_tool_allowed
from gateway.services.tool_usage import TOOL_BUDGET_EXCEEDED_TEXT, TOOL_ERROR_SENTINEL, ToolUsageTally
from gateway.services.traces import RequestTrace, ToolSpans
from gateway.services.url_safety import mcp_private_hosts

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import TracebackType

    from mcp.types import CallToolResult
    from mcp.types import Tool as MCPTool

    from gateway.models.mcp import McpServerConfig
    from gateway.services.mcp_stateless import ContactObserver


ATTACHED_CONNECT_DEADLINE_S = 10.0
ATTACHED_CONNECT_BUDGET_S = 15.0

# A name in ``allowed_tools`` the server does not offer matches nothing, so the 400 says why and
# lists the catalog.
MCP_ALLOWED_TOOLS_NOT_OFFERED_DETAIL = (
    "MCP server {server!r} does not offer {names}, listed in its allowed_tools. {offered} "
    "Remove the name from allowed_tools, or use a tool the server offers."
)

MCP_OFFERED_NAMES_SHOWN = 20


def _offered_sentence(names: Iterable[str]) -> str:
    offered = sorted(names)
    listed = offered[:MCP_OFFERED_NAMES_SHOWN]
    if not listed:
        return "It offers no tools."
    named = ", ".join(repr(name) for name in listed)
    rest = len(offered) - len(listed)
    return f"It offers {named}{f', and {rest} more' if rest else ''}."


def _declaration_refusal(exc: BaseException) -> McpServerDeclarationError | None:
    """A closing anyio task group wraps the refusal, which routes would answer as a failed
    connection rather than a 400, so the pool unwraps it.
    """
    if not isinstance(exc, BaseExceptionGroup):
        return None
    matches = exc.subgroup(McpServerDeclarationError)
    if matches is None:
        return None
    # ``subgroup`` keeps the nesting a match arrived in, so the refusal is its first leaf.
    found: BaseException = matches
    while isinstance(found, BaseExceptionGroup):
        found = found.exceptions[0]
    return cast(McpServerDeclarationError, found)


def _cancelling() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def _effective_port(url: httpx2.URL) -> int | None:
    if url.port is not None:
        return url.port
    return {"http": 80, "https": 443}.get(url.scheme)


def _is_allowed_mcp_redirect(base: httpx2.URL, target: httpx2.URL) -> bool:
    same_host = base.host == target.host
    same_origin = same_host and base.scheme == target.scheme and _effective_port(base) == _effective_port(target)
    https_upgrade = (
        same_host
        and base.scheme == "http"
        and _effective_port(base) == 80
        and target.scheme == "https"
        and _effective_port(target) == 443
    )
    return same_origin or https_upgrade


def _origin_bound_http_client(
    base_url: str,
    headers: dict[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
    auth: httpx2.Auth | None = None,
) -> httpx2.AsyncClient:
    """Every request, a redirect included, dials only the public address just checked, so a name re-
    pointed after admission reaches nothing internal.
    """
    # At call time: the providers package reaches this module's imports through model access.
    from gateway.services.providers import OwnedEndpointHttpx2Transport

    base = httpx2.URL(base_url)

    async def enforce_origin(request: httpx2.Request) -> None:
        if not _is_allowed_mcp_redirect(base, request.url):
            raise httpx2.RequestError("MCP redirect target is outside the validated origin", request=request)

    return httpx2.AsyncClient(
        transport=OwnedEndpointHttpx2Transport(private_hosts=mcp_private_hosts()),
        headers=headers,
        timeout=timeout if timeout is not None else httpx2.Timeout(30.0, read=300.0),
        auth=auth,
        event_hooks={"request": [enforce_origin], "response": [refuse_rejected_token]},
    )


CLOSE_TIMEOUT_SECONDS = 10.0
_ACCESS_NOTE_MAX_NAMES = 20
# The note is system text, so a tool name enters it only if it cannot carry instructions; a server lists any string.
_NOTE_SAFE_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_CANCEL_GRACE_SECONDS = 1.0
# A server can return any amount, which would crowd out the conversation or overflow the model's
# context window.
MCP_RESULT_MAX_CHARS = 100_000


def mcp_tool_to_openai(tool: MCPTool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    }


@dataclass(frozen=True)
class MCPToolCallOutcome:
    content: str
    activity_content: str
    is_error: bool
    transport_error: bool = False


@dataclass
class _ConnectedServer:
    name: str
    session: ClientSession
    tools: list[dict[str, Any]] = field(default_factory=list)
    purpose_hint: str | None = None
    stored_server_id: str | None = None
    not_granted: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _DeniedTool:
    server: str
    decided_by: str
    server_id: str | None = None


async def _list_all_tools(session: ClientSession, server_name: str) -> ListToolsResult:
    """On a repeated cursor or the page cap the tools read so far are kept, with ``next_cursor`` set
    so it is not taken for the whole catalog.
    """
    listed = await session.list_tools()
    cursor = getattr(listed, "next_cursor", None)
    if cursor is None:
        return listed
    tools = list(listed.tools)
    seen_cursors: set[str] = set()
    for _ in range(DISCOVERY_MAX_PAGES - 1):
        seen_cursors.add(cursor)
        page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
        tools.extend(page.tools)
        cursor = page.next_cursor
        if cursor is None or cursor in seen_cursors:
            break
    if cursor is not None:
        logger.warning(
            "MCP server %s tool list cut short at %d tools: too many pages or a repeated cursor",
            server_name,
            len(tools),
        )
    return ListToolsResult(tools=tools, next_cursor=cursor)


class MCPClientPool:
    """The MCP transport's anyio task group must exit in the task that entered it, so sessions open
    and close in a task the pool owns.
    """

    def __init__(
        self,
        configs: list[McpServerConfig],
        *,
        tally: ToolUsageTally | None = None,
        trace: RequestTrace | None = None,
        ceded_tool_names: Iterable[str] = (),
        builtin_tool_names: Iterable[str] = (),
        contacts: ContactObserver | None = None,
    ):
        self._configs = configs
        self._stack = AsyncExitStack()
        self._servers: dict[str, _ConnectedServer] = {}
        self._tool_owner: dict[str, str] = {}
        # A call to a denied tool is claimed and refused here, unless the request declares a tool of
        # that name itself (client tool or built-in).
        self._denied: dict[str, _DeniedTool] = {}
        builtins = frozenset(builtin_tool_names)
        self._ceded = frozenset(ceded_tool_names) - builtins
        self._declared = self._ceded | builtins
        self._tally = tally
        self._trace = trace
        self._spans = ToolSpans(trace, "mcp")
        self._contacts = contacts
        self.signed_out: list[tuple[McpServerConfig, McpSignInRequiredError]] = []
        self._owner: asyncio.Task[None] | None = None
        self._release = asyncio.Event()

    @property
    def trace(self) -> RequestTrace | None:
        return self._trace

    async def __aenter__(self) -> MCPClientPool:
        if self._owner is not None:
            raise RuntimeError("An MCP client pool opens only once")
        opened: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        owner = asyncio.create_task(self._hold_sessions(opened), name="mcp-client-pool")
        self._owner = owner
        try:
            await asyncio.wait((opened, owner), return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            # The release comes first, so an owner that ignores the cancellation still ends once it opens.
            self._release.set()
            owner.cancel()
            try:
                await _wait_for_owner(owner)
            finally:
                _retrieve_failure(owner)
            raise
        if not opened.done():
            if owner.cancelled():
                raise McpSessionsInterruptedError
            try:
                owner.result()
            except BaseExceptionGroup as group:
                if (refusal := _declaration_refusal(group)) is not None:
                    raise refusal from group
                raise
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """After a provider error or a vanished client nothing waits on the sessions' work, so the
        owner task is cancelled.
        """
        owner = self._owner
        if owner is None:
            return
        abandon = exc is not None
        self._release.set()
        if abandon:
            owner.cancel()
        try:
            in_time = await _wait_for_owner(owner)
        except asyncio.CancelledError:
            if (failure := _retrieve_failure(owner)) is not None:
                logger.warning("MCP sessions failed to close: %s", failure_class(failure))
            raise
        if not in_time:
            _retrieve_failure(owner)
            return
        if owner.cancelled():
            if not abandon:
                logger.warning("MCP sessions were canceled before they closed")
            return
        owner.result()

    async def _hold_sessions(self, opened: asyncio.Future[None]) -> None:
        loop = asyncio.get_running_loop()
        fallback = AttachedTimeBudget(ATTACHED_CONNECT_BUDGET_S)
        async with self._stack:
            for cfg in self._configs:
                if cfg.name in self._servers:
                    raise ValueError(f"Duplicate MCP server name {cfg.name!r}")
                started = datetime.now(UTC)
                expires_at: float | None = None
                budget = cfg.attached_budget or fallback
                cut_short = False
                if cfg.attached:
                    cut_short = budget.left() < ATTACHED_CONNECT_DEADLINE_S
                    expires_at = loop.time() + min(ATTACHED_CONNECT_DEADLINE_S, budget.left())
                connecting = loop.time()
                try:
                    server = await self._connect(cfg, expires_at)
                except BaseException as exc:
                    if cfg.attached:
                        budget.charge(loop.time() - connecting)
                    if self._trace is not None:
                        self._trace.record_mcp_connect(server=cfg.name, tool_count=None, started=started, ok=False)
                    self._report_failure(cfg, exc, cut_short=cut_short)
                    if isinstance(exc, McpSignInRequiredError):
                        self.signed_out.append((cfg, exc))
                        continue
                    if not cfg.attached or not isinstance(exc, Exception | asyncio.CancelledError):
                        raise
                    # An unreachable attached server is left out; a cancellation aimed at the
                    # request itself is passed on.
                    if isinstance(exc, asyncio.CancelledError) and (self._release.is_set() or _cancelling()):
                        raise
                    logger.warning(
                        "Attached MCP server left out of the request server_id=%s reason=%s",
                        cfg.stored_server_id,
                        failure_class(exc),
                    )
                    continue
                if cfg.attached:
                    budget.charge(loop.time() - connecting)
                if self._trace is not None:
                    self._trace.record_mcp_connect(
                        server=cfg.name, tool_count=len(server.tools), started=started, ok=True
                    )
                self._servers[cfg.name] = server
            opened.set_result(None)
            await self._release.wait()

    async def _connect(self, cfg: McpServerConfig, expires_at: float | None = None) -> _ConnectedServer:
        """The session opens on a stack of its own, joined to the pool's once up, so a refused
        attempt leaves nothing to close.
        """
        loop = asyncio.get_running_loop()
        retried = False
        while True:
            stack = AsyncExitStack()
            try:
                left = None if expires_at is None else expires_at - loop.time()
                if left is not None and left <= 0:
                    raise TimeoutError
                session, listed = await self._open(stack, cfg, left)
            except BaseException as exc:
                failure = await closed_with(stack, exc)
                if retried or cfg.renew_token is None or not refused_token(failure):
                    raise failure from None
                # The renewal is shielded and stores its answer even when this wait gives up on it.
                async with asyncio.timeout_at(expires_at):
                    token = await cfg.renew_token(cfg.authorization_token or "")
                cfg = cfg.model_copy(update={"authorization_token": token})
                retried = True
                continue
            await self._stack.enter_async_context(stack)
            return self._connected(cfg, session, listed)

    async def _open(
        self, stack: AsyncExitStack, cfg: McpServerConfig, deadline: float | None = None
    ) -> tuple[ClientSession, ListToolsResult]:
        headers: dict[str, str] | None = None
        if cfg.authorization_token:
            headers = {"Authorization": f"Bearer {cfg.authorization_token}"}
        client = await stack.enter_async_context(_origin_bound_http_client(cfg.url, headers))
        read, write = await stack.enter_async_context(streamable_http_client(cfg.url, http_client=client))
        session = await stack.enter_async_context(ClientSession(read, write))
        # An attached server joins every request of its workspace, so one that accepts the
        # connection and never answers is given up on quickly.
        with anyio.fail_after(deadline) if deadline is not None else contextlib.nullcontext():
            await session.initialize()
            return session, await _list_all_tools(session, cfg.name)

    def _report_failure(self, cfg: McpServerConfig, exc: BaseException, *, cut_short: bool = False) -> None:
        """A cancelled request says nothing about the server, nor does an attached server timing out
        on what others left of the budget.
        """
        if self._contacts is None or cfg.stored_server_id is None:
            return
        if isinstance(exc, asyncio.CancelledError) and (self._release.is_set() or _cancelling()):
            return
        if cut_short and isinstance(exc, TimeoutError):
            return
        self._contacts.failed(cfg.stored_server_id, cfg.url, exc, credential_mode=cfg.credential_mode)

    def _connected(self, cfg: McpServerConfig, session: ClientSession, listed: ListToolsResult) -> _ConnectedServer:
        whole = listed.next_cursor is None
        if self._contacts is not None and cfg.stored_server_id is not None:
            self._contacts.reached(
                cfg.stored_server_id,
                cfg.url,
                catalog_of(listed.tools) if whole else None,
                credential_mode=cfg.credential_mode,
            )
        allowed = set(cfg.allowed_tools) if cfg.allowed_tools is not None else None
        offered = {tool.name for tool in listed.tools}
        if allowed is not None and cfg.stored_server_id is None and whole:
            # Only the request's own server, once its whole catalog is read: a stored server's
            # allow-list is workspace config the caller cannot fix.
            not_listed = [name for name in dict.fromkeys(cfg.allowed_tools or ()) if name not in offered]
            if not_listed:
                raise McpServerDeclarationError(
                    MCP_ALLOWED_TOOLS_NOT_OFFERED_DETAIL.format(
                        server=cfg.name,
                        names=", ".join(repr(name) for name in not_listed),
                        offered=_offered_sentence(offered),
                    )
                )
        openai_tools: list[dict[str, Any]] = []
        not_granted: list[str] = []
        for tool in listed.tools:
            if tool.name in self._ceded:
                continue
            if not is_mcp_tool_exposed(tool.name, allowed_tools=allowed, blocked_tools=cfg.blocked_tools):
                self._deny(tool.name, cfg.name, "mcp_server", cfg.stored_server_id)
                continue
            if cfg.caller_tool_patterns is not None and not is_mcp_tool_allowed(cfg.caller_tool_patterns, tool.name):
                self._deny(tool.name, cfg.name, cfg.caller_access_source or "mcp_everyone", cfg.stored_server_id)
                not_granted.append(tool.name)
                continue
            if tool.name in self._tool_owner:
                # Tool-name collision: the first server wins and later servers' tools of that name
                # are dropped with a warning, since overlap is legitimate.
                logger.warning(
                    "MCP tool name collision on %r; %s already owns it, %s skipped",
                    tool.name,
                    self._tool_owner[tool.name],
                    cfg.name,
                )
                continue
            openai_tools.append(mcp_tool_to_openai(tool))
            self._tool_owner[tool.name] = cfg.name

        return _ConnectedServer(
            name=cfg.name,
            session=session,
            tools=openai_tools,
            purpose_hint=cfg.purpose_hint,
            stored_server_id=cfg.stored_server_id,
            not_granted=not_granted,
        )

    def _deny(self, name: str, server: str, decided_by: str, server_id: str | None) -> None:
        if name not in self._declared and name not in self._denied:
            self._denied[name] = _DeniedTool(server=server, decided_by=decided_by, server_id=server_id)

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return [t for s in self._servers.values() for t in s.tools]

    def owns_tool(self, name: str) -> bool:
        return name in self._tool_owner or name in self._denied

    def purpose_hints(self) -> list[tuple[str, str]]:
        hints: list[tuple[str, str]] = []
        for server in self._servers.values():
            parts = [server.purpose_hint] if server.purpose_hint else []
            if note := self._access_note(server):
                parts.append(note)
            if parts:
                hints.append((server.name, " ".join(parts)))
        return hints

    def _access_note(self, server: _ConnectedServer) -> str | None:
        withheld = [
            name
            for name in server.not_granted
            if name not in self._tool_owner and name not in self._declared and _NOTE_SAFE_TOOL_NAME.fullmatch(name)
        ]
        if not withheld:
            return None
        named = ", ".join(withheld[:_ACCESS_NOTE_MAX_NAMES])
        if len(withheld) > _ACCESS_NOTE_MAX_NAMES:
            named += f" and {len(withheld) - _ACCESS_NOTE_MAX_NAMES} more"
        granted = (
            ", ".join(name for t in server.tools if _NOTE_SAFE_TOOL_NAME.fullmatch(name := t["function"]["name"]))
            or "none of its tools"
        )
        return (
            f"The user may use {granted} here. {named} {'exists' if len(withheld) == 1 else 'exist'} "
            f"but {'is' if len(withheld) == 1 else 'are'} not granted to the user: "
            "if asked for what only those do, say the user lacks access and a workspace admin can grant it, "
            "instead of trying."
        )

    def server_name_for_tool(self, name: str) -> str | None:
        denied = self._denied.get(name)
        return self._tool_owner.get(name) or (denied.server if denied is not None else None)

    def _refuse(self, name: str, denied: _DeniedTool, arguments: dict[str, Any]) -> MCPToolCallOutcome:
        if self._trace is not None:
            self._trace.record_tool_call(
                tool_name=name,
                tool_type="mcp",
                started=datetime.now(UTC),
                ok=False,
                arguments=arguments,
                mcp_server=denied.server,
                mcp_server_id=denied.server_id,
                decided_by=denied.decided_by,
                refused=True,
            )
        detail = f"{CODE_TOOL_NOT_ALLOWED}: {name} on {denied.server} is not granted to you; ask a workspace admin"
        return MCPToolCallOutcome(content=f"{TOOL_ERROR_SENTINEL} {detail}", activity_content=detail, is_error=True)

    async def _call_tool_result(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        owner = self._tool_owner.get(name)
        if owner is None:
            raise KeyError(f"No MCP server owns tool {name!r}")
        started = datetime.now(UTC)
        try:
            result = await self._servers[owner].session.call_tool(name, arguments)
        except Exception as exc:
            if self._tally is not None:
                self._tally.record_failure(name)
            self._spans.record(
                started,
                ok=False,
                arguments=arguments,
                tool_name=name,
                mcp_server=owner,
                mcp_server_id=self._servers[owner].stored_server_id,
                error_type=failure_class(exc),
            )
            raise
        self._spans.record(
            started,
            ok=not result.is_error,
            arguments=arguments,
            result=_result_text(result),
            tool_name=name,
            mcp_server=owner,
            mcp_server_id=self._servers[owner].stored_server_id,
        )
        return result

    async def call_tool_outcome(self, name: str, arguments: dict[str, Any]) -> MCPToolCallOutcome:
        """Transport failures are converted here so their URLs, headers or credentials cannot reach
        logs or a model provider through any API format.
        """
        if name not in self._tool_owner:
            if (denied := self._denied.get(name)) is not None:
                return self._refuse(name, denied, arguments)
            raise KeyError(f"No MCP server owns tool {name!r}")
        if self._tally is not None and not await self._tally.admit(name):
            self._tally.record_failure(name)
            return MCPToolCallOutcome(
                content=TOOL_BUDGET_EXCEEDED_TEXT,
                activity_content=TOOL_BUDGET_EXCEEDED_TEXT.removeprefix(f"{TOOL_ERROR_SENTINEL} "),
                is_error=True,
            )
        try:
            result = await self._call_tool_result(name, arguments)
        except Exception as exc:
            logger.warning("MCP tool %s execution failed: %s", name, type(exc).__name__)
            return MCPToolCallOutcome(
                content="[tool error] MCP tool execution failed",
                activity_content="MCP tool execution failed",
                is_error=True,
                transport_error=True,
            )
        flattened = _bounded(_result_text(result))
        rendered = f"[tool error] {flattened}" if result.is_error else flattened
        if self._tally is not None:
            self._tally.record_result(name, rendered)
        return MCPToolCallOutcome(
            content=rendered,
            activity_content=flattened,
            is_error=bool(result.is_error),
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        return (await self.call_tool_outcome(name, arguments)).content


async def _wait_for_owner(owner: asyncio.Task[None]) -> bool:
    """Cancelling the wait never cancels ``owner``, so a cancelled close still closes every session."""
    loop = asyncio.get_running_loop()
    # The shield stops an anyio scope from redelivering its cancellation on every loop pass.
    with anyio.CancelScope(shield=True):
        cancellation = await _wait_until_done(owner, loop.time() + CLOSE_TIMEOUT_SECONDS)
        in_time = owner.done()
        if not in_time:
            logger.warning("MCP sessions did not close within %s seconds", CLOSE_TIMEOUT_SECONDS)
            owner.cancel()
            cancellation = await _wait_until_done(owner, loop.time() + _CANCEL_GRACE_SECONDS) or cancellation
            if not owner.done():
                owner.add_done_callback(_log_late_failure)
    if cancellation is not None:
        raise cancellation
    await anyio.lowlevel.checkpoint_if_cancelled()
    return in_time


async def _wait_until_done(task: asyncio.Task[None], deadline: float) -> asyncio.CancelledError | None:
    loop = asyncio.get_running_loop()
    cancellation: asyncio.CancelledError | None = None
    while not task.done() and (remaining := deadline - loop.time()) > 0:
        try:
            await asyncio.wait((task,), timeout=remaining)
        except asyncio.CancelledError as exc:
            cancellation = exc
    return cancellation


def _log_late_failure(task: asyncio.Task[None]) -> None:
    """Log only the type of why an abandoned owner failed, so asyncio never logs its message."""
    if (failure := _retrieve_failure(task)) is not None:
        logger.warning("Abandoned MCP sessions failed to close: %s", failure_class(failure))


def _retrieve_failure(task: asyncio.Task[None]) -> BaseException | None:
    """Reading the exception marks it retrieved, so asyncio does not log it as lost."""
    if not task.done() or task.cancelled():
        return None
    return task.exception()


def _render_content_block(block: Any) -> str:
    text = getattr(block, "text", None)
    if isinstance(text, str):
        return text
    btype = getattr(block, "type", None) or type(block).__name__.lower()
    if btype in ("image", "image_content", "imagecontent"):
        mime = getattr(block, "mimeType", None) or getattr(block, "mime_type", None) or "image"
        data = getattr(block, "data", None)
        size = len(data) if isinstance(data, (str, bytes)) else "?"
        return f"[image type={mime} bytes_b64={size}]"
    if btype in ("resource", "embedded_resource", "embeddedresource"):
        resource = getattr(block, "resource", None)
        uri = getattr(resource, "uri", None) if resource else None
        resource_text = getattr(resource, "text", None)
        if isinstance(resource_text, str):
            return f"[resource uri={uri or '?'}]\n{resource_text}"
        blob = getattr(resource, "blob", None)
        if isinstance(blob, str):
            mime = (
                getattr(resource, "mimeType", None)
                or getattr(resource, "mime_type", None)
                or "application/octet-stream"
            )
            return f"[resource uri={uri or '?'} type={mime} bytes_b64={len(blob)}]"
        return f"[resource uri={uri or '?'}]"
    if btype == "resource_link":
        return f"[resource_link uri={getattr(block, 'uri', None) or '?'} name={getattr(block, 'name', None) or '?'}]"
    return f"[content type={btype}]"


def _result_text(result: CallToolResult) -> str:
    return "\n".join(part for part in (_render_content_block(block) for block in result.content) if part)


def _bounded(text: str) -> str:
    if len(text) <= MCP_RESULT_MAX_CHARS:
        return text
    return (
        f"{text[:MCP_RESULT_MAX_CHARS]}\n[truncated: the tool returned {len(text)} characters; "
        f"only the first {MCP_RESULT_MAX_CHARS} are shown]"
    )
