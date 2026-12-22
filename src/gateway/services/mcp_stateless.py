from __future__ import annotations

import asyncio
import hashlib
import json
import ssl
import unicodedata
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import PaginatedRequestParams

from gateway.core.error_codes import MCP_SIGN_IN_REQUIRED
from gateway.exceptions.tools_exceptions import McpConnectionUnavailableError, McpSignInRequiredError
from gateway.log_config import logger
from gateway.services.url_safety import mcp_private_hosts

if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator, MutableMapping

    from mcp.types import CallToolResult
    from mcp.types import Tool as MCPTool

    from gateway.models.mcp import ResolvedMcpServer


TOOL_NAME_MAX_LENGTH = 256
ARGUMENTS_MAX_BYTES = 256 * 1024
ARGUMENTS_MAX_DEPTH = 32

REVISION_PATTERN = r"^[A-Za-z0-9._:\-]{1,128}$"

TOOL_DESCRIPTION_MAX_BYTES = 4 * 1024
SCHEMA_MAX_BYTES = 64 * 1024
SCHEMA_MAX_DEPTH = 32
TOOL_ANNOTATIONS_MAX_BYTES = 16 * 1024

SCHEMA_MAX_PROPERTIES = 1000

# A breach refuses the whole response, since a partial catalog would read as complete.
DISCOVERY_MAX_PAGES = 20
DISCOVERY_MAX_EXAMINED = 1000
DISCOVERY_MAX_TOOLS = 200
DISCOVERY_RESPONSE_MAX_BYTES = 1024 * 1024

TRANSPORT_MAX_BYTES = 1024 * 1024
RESULT_MAX_BYTES = 1024 * 1024

CONNECT_TIMEOUT_S = 5.0
CALL_TIMEOUT_S = 30.0
CLEANUP_TIMEOUT_S = 2.0
DISCOVERY_TOTAL_TIMEOUT_S = 15.0
EXECUTION_TOTAL_TIMEOUT_S = 45.0

DISCOVERY_CONCURRENCY = 4
DISCOVERY_ADMISSION_TIMEOUT_S = 5.0
CHECK_CONCURRENCY = 4
EXECUTION_CONCURRENCY = 8
EXECUTION_ADMISSION_TIMEOUT_S = 5.0


WARN_NAME_UNSUPPORTED = "mcp_tool_name_unsupported"
WARN_SCHEMA_UNSUPPORTED = "mcp_tool_schema_unsupported"
WARN_DESCRIPTION_TOO_LARGE = "mcp_tool_description_too_large"
WARN_ANNOTATIONS_TOO_LARGE = "mcp_tool_annotations_too_large"

CODE_CONNECTION_FAILED = "mcp_connection_failed"
CODE_OUTCOME_UNKNOWN = "mcp_outcome_unknown"
CODE_RESULT_TOO_LARGE = "mcp_result_too_large"
CODE_CAPACITY_UNAVAILABLE = "mcp_capacity_unavailable"
CODE_DISCOVERY_LIMIT_EXCEEDED = "mcp_discovery_limit_exceeded"
CODE_DISCOVERY_CAPACITY_UNAVAILABLE = "mcp_discovery_capacity_unavailable"
CODE_RESOLUTION_FAILED = "mcp_resolution_failed"
CODE_SERVER_NOT_FOUND = "mcp_server_not_found"
CODE_SERVER_CHANGED = "mcp_server_changed"
CODE_TOOL_NOT_ALLOWED = "mcp_tool_not_allowed"
CODE_UNSAFE_URL = "unsafe_mcp_url"
CODE_CREDENTIALS_UNAVAILABLE = "mcp_credentials_unavailable"
CODE_SIGN_IN_REQUIRED = MCP_SIGN_IN_REQUIRED
CODE_AUTHENTICATION_FAILED = "authentication_failed"
CODE_MISDIRECTED_REQUEST = "misdirected_request"
CODE_PAYMENT_REQUIRED = "payment_required"
CODE_FORBIDDEN = "forbidden"
CODE_RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
CODE_SERVICE_UNAVAILABLE = "service_unavailable"
CODE_INVALID_REQUEST = "invalid_request"


T = TypeVar("T")


class McpDiscoveryRefused(Exception):
    """Carries no message: the only detail worth attaching would describe the remote server's
    catalog.
    """


class TransportResponseTooLarge(Exception): ...


class McpCapacityUnavailable(Exception): ...


class ExecutionState(StrEnum):
    """Whether the remote tool may have run.

    A retry-safety classification, not a description of how the HTTP request
    went. ``NOT_STARTED`` is Otari saying it knows the tool did not run;
    ``OUTCOME_UNKNOWN`` is Otari saying it cannot know, which is the only honest
    answer once the transport has begun writing ``tools/call``.
    """

    NOT_STARTED = "not_started"
    OUTCOME_UNKNOWN = "outcome_unknown"
    COMPLETED = "completed"


class McpExecutionError(Exception):
    """Carries no message: anything the remote server or the exception said about why must not reach
    the caller.
    """

    def __init__(
        self, code: str, execution_state: ExecutionState, status_code: int, *, sign_in_url: str | None = None
    ) -> None:
        super().__init__(code)
        self.code = code
        self.execution_state = execution_state
        self.status_code = status_code
        self.sign_in_url = sign_in_url


_FAILURE_GROUP_MAX_DEPTH = 4


def failure_class(exc: BaseException, _depth: int = 0) -> str:
    """The MCP SDK wraps transport failures in an ExceptionGroup, so leaf types are logged, never
    messages, which can hold the URL or credential.
    """
    if isinstance(exc, BaseExceptionGroup) and _depth < _FAILURE_GROUP_MAX_DEPTH:
        leaves = sorted({failure_class(leaf, _depth + 1) for leaf in exc.exceptions})
        return "+".join(leaves) if leaves else type(exc).__name__
    return type(exc).__name__


def _oversized(value: Any, ceiling: int) -> bool:
    """Sized as encoded, which is the size it occupies in the discovery response; a value that
    cannot encode is oversized.
    """
    if value is None:
        return False
    try:
        encoded = _encode(value)
    except (TypeError, ValueError):
        return True
    return len(encoded) > ceiling


def _encode(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), default=_as_jsonable).encode()


def _as_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    raise TypeError(type(value).__name__)


def _walk(schema: dict[str, Any]) -> tuple[int, int, bool]:
    """A $ref is local only when it is a fragment of this schema; anything else is refused rather
    than fetched.
    """
    max_depth = 0
    properties = 0
    external_ref = False
    stack: list[tuple[Any, int]] = [(schema, 1)]
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and not ref.startswith("#"):
                external_ref = True
            for key, value in node.items():
                if key == "properties" and isinstance(value, dict):
                    properties += len(value)
                stack.append((value, depth + 1))
        elif isinstance(node, list):
            stack.extend((item, depth + 1) for item in node)
    return max_depth, properties, external_ref


def reads_as_pattern(name: str) -> bool:
    """Tool names are untrusted: wildcards, commas and whitespace (U+0085 included) would widen an
    allow-list, so such names are never offered.
    """
    return (
        not name
        or "*" in name
        or "," in name
        or name.startswith("@")
        or any(char.isspace() or unicodedata.category(char)[0] in "CZ" for char in name)
    )


def screen_tool(tool: MCPTool) -> str | None:
    """The schema is untrusted data and passes through unchanged; a descriptor Otari cannot return
    safely or a non-local $ref is refused.
    """
    if not tool.name or len(tool.name) > TOOL_NAME_MAX_LENGTH or reads_as_pattern(tool.name):
        return WARN_NAME_UNSUPPORTED
    if _oversized(tool.description, TOOL_DESCRIPTION_MAX_BYTES):
        return WARN_DESCRIPTION_TOO_LARGE
    if tool.annotations is not None and _oversized(tool.annotations, TOOL_ANNOTATIONS_MAX_BYTES):
        return WARN_ANNOTATIONS_TOO_LARGE
    if not _schema_is_supported(tool.input_schema):
        return WARN_SCHEMA_UNSUPPORTED
    return None


def _schema_is_supported(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    if _oversized(schema, SCHEMA_MAX_BYTES):
        return False
    depth, properties, external_ref = _walk(schema)
    return depth <= SCHEMA_MAX_DEPTH and properties <= SCHEMA_MAX_PROPERTIES and not external_ref


def arguments_within_bounds(arguments: dict[str, Any]) -> bool:
    if _oversized(arguments, ARGUMENTS_MAX_BYTES):
        return False
    depth, _, _ = _walk(arguments)
    return depth <= ARGUMENTS_MAX_DEPTH


async def enforce_content_length(response: httpx2.Response) -> None:
    """Compressed responses are refused before reading because one encoded chunk can expand past the
    ceiling; identity streams are counted.
    """
    content_encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if content_encoding not in {"", "identity"}:
        raise TransportResponseTooLarge

    declared = response.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError:
            pass
        else:
            if length > TRANSPORT_MAX_BYTES:
                raise TransportResponseTooLarge

    if not isinstance(response.stream, httpx2.AsyncByteStream):  # pragma: no cover - async client invariant
        raise TypeError("Expected an asynchronous HTTP response stream")
    response.stream = _BoundedResponseStream(response.stream, TRANSPORT_MAX_BYTES)


class _BoundedResponseStream(httpx2.AsyncByteStream):
    def __init__(self, stream: httpx2.AsyncByteStream, ceiling: int) -> None:
        self._stream = stream
        self._ceiling = ceiling

    async def __aiter__(self) -> AsyncIterator[bytes]:
        consumed = 0
        async for chunk in self._stream:
            consumed += len(chunk)
            if consumed > self._ceiling:
                raise TransportResponseTooLarge
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


def build_http_client_factory(*, screen_answers: bool = False) -> Callable[..., httpx2.AsyncClient]:
    """Redirects are off because the SDK follows same-origin ones whatever follow_redirects says;
    each request resolves and checks the host.
    """
    # Imported at call time because the providers package imports this module through model access.
    from gateway.services.providers import OwnedEndpointHttpx2Transport

    response_hooks: list[Callable[[httpx2.Response], Coroutine[Any, Any, None]]] = [enforce_content_length]
    response_hooks.insert(0, refuse_unusable_answer if screen_answers else refuse_rejected_token)

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
    ) -> httpx2.AsyncClient:
        client_headers = dict(headers or {})
        client_headers["Accept-Encoding"] = "identity"
        kwargs: dict[str, Any] = {
            "transport": OwnedEndpointHttpx2Transport(private_hosts=mcp_private_hosts()),
            "follow_redirects": False,
            "max_redirects": 0,
            "timeout": timeout if timeout is not None else httpx2.Timeout(CONNECT_TIMEOUT_S, read=CALL_TIMEOUT_S),
            "event_hooks": {"response": list(response_hooks)},
            "headers": client_headers,
        }
        if auth is not None:
            kwargs["auth"] = auth
        return httpx2.AsyncClient(**kwargs)

    return factory


def result_exceeds_bound(result: CallToolResult) -> bool:
    """A decoded result over the bound is outcome_unknown: the tool ran and may have mutated
    something.
    """
    return _oversized(result, RESULT_MAX_BYTES)


def discovery_response_exceeds_bound(response: Any) -> bool:
    try:
        value = response.model_dump(mode="json") if hasattr(response, "model_dump") else response
        return len(_encode(value)) > DISCOVERY_RESPONSE_MAX_BYTES
    except (TypeError, ValueError):
        return True


class ConcurrencyGate:
    """Discovery, execution and checks hold separate gates so one cannot starve another."""

    def __init__(self, *, limit: int, admission_timeout_s: float) -> None:
        self.limit = limit
        self._admission_timeout_s = admission_timeout_s
        self._semaphore = asyncio.Semaphore(limit)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        try:
            async with asyncio.timeout(self._admission_timeout_s):
                await self._semaphore.acquire()
        except TimeoutError:
            raise McpCapacityUnavailable from None
        try:
            yield
        finally:
            self._semaphore.release()


DISCOVERY_GATE = ConcurrencyGate(limit=DISCOVERY_CONCURRENCY, admission_timeout_s=DISCOVERY_ADMISSION_TIMEOUT_S)
EXECUTION_GATE = ConcurrencyGate(limit=EXECUTION_CONCURRENCY, admission_timeout_s=EXECUTION_ADMISSION_TIMEOUT_S)
CHECK_GATE = ConcurrencyGate(limit=CHECK_CONCURRENCY, admission_timeout_s=DISCOVERY_ADMISSION_TIMEOUT_S)


async def _run_in_owner_task(operation: Coroutine[Any, Any, T]) -> T:
    owner = asyncio.create_task(operation)
    try:
        return await asyncio.shield(owner)
    except asyncio.CancelledError:
        owner.cancel()
        return await owner


@asynccontextmanager
async def open_session(server: ResolvedMcpServer, *, screen_answers: bool = False) -> AsyncIterator[ClientSession]:
    """Connection and initialize share one deadline so a server that never answers initialize cannot
    hold a slot for the call deadline.
    """
    retried = False
    while True:
        stack = AsyncExitStack()
        try:
            session = await _enter_session(stack, server, screen_answers=screen_answers)
        except BaseException as exc:
            failure = await closed_with(stack, exc)
            if retried or server.renew_token is None or not refused_token(failure):
                raise failure from None
            server = server.model_copy(update={"authorization_token": await _renewed(server)})
            retried = True
            continue
        async with stack:
            yield session
        return


async def _enter_session(stack: AsyncExitStack, server: ResolvedMcpServer, *, screen_answers: bool) -> ClientSession:
    headers = {"Authorization": f"Bearer {server.authorization_token}"} if server.authorization_token else None
    async with asyncio.timeout(CONNECT_TIMEOUT_S):
        client = await stack.enter_async_context(build_http_client_factory(screen_answers=screen_answers)(headers))
        read, write = await stack.enter_async_context(streamable_http_client(server.url, http_client=client))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
    return session


async def closed_with(stack: AsyncExitStack, failure: BaseException) -> BaseException:
    bound = asyncio.timeout(CLEANUP_TIMEOUT_S)
    try:
        async with bound:
            await stack.aclose()
    except BaseException as closed:
        if bound.expired():
            logger.warning("Stateless MCP cleanup timed out after a failed open error_class=%s", failure_class(failure))
            return failure
        return closed
    return failure


def refused_token(failure: BaseException) -> bool:
    """The SDK reports a 401 as a status-less protocol error, so response hooks name it first."""
    return any(
        (isinstance(leaf, httpx2.HTTPStatusError) and leaf.response.status_code == 401)
        or (isinstance(leaf, _UnusableAnswer) and leaf.http_status == 401)
        for leaf in _leaves(failure)
    )


async def _renewed(server: ResolvedMcpServer) -> str:
    assert server.renew_token is not None
    try:
        return await server.renew_token(server.authorization_token or "")
    except McpSignInRequiredError:
        raise McpExecutionError(CODE_SIGN_IN_REQUIRED, ExecutionState.NOT_STARTED, 403) from None
    except McpConnectionUnavailableError:
        raise McpExecutionError(CODE_CREDENTIALS_UNAVAILABLE, ExecutionState.NOT_STARTED, 503) from None


@dataclass(frozen=True, slots=True)
class DiscoveredCatalog:
    """warnings carry no schema fragment or validator text, only the code that omitted the tool."""

    tools: list[MCPTool]
    warnings: list[tuple[str, str]]
    age_s: float = 0.0


class ContactObserver(Protocol):
    def reached(
        self,
        server_id: uuid.UUID | str | None,
        url: str,
        listing: ServerCheck | None = None,
        *,
        credential_mode: str | None = None,
    ) -> None: ...

    def failed(
        self, server_id: uuid.UUID | str | None, url: str, failure: BaseException, *, credential_mode: str | None = None
    ) -> None: ...


class ToolListings(Protocol):
    async def get_or_load(
        self,
        key: str,
        load: Callable[[], Awaitable[list[MCPTool]]],
        *,
        refresh: bool = False,
    ) -> tuple[list[MCPTool], float]: ...


def listing_key(server: ResolvedMcpServer) -> str:
    """A per-user server's revision is the same for every user, so the token the listing is read
    with is digested into the key.
    """
    token = server.authorization_token
    credential = "" if token is None else hashlib.sha256(token.encode()).hexdigest()
    return f"{server.id}:{server.revision}:{credential}"


async def discover_stored_tools(
    server: ResolvedMcpServer,
    admits: Callable[[str], bool] | None = None,
    *,
    contacts: ContactObserver | None = None,
    listings: ToolListings | None = None,
    refresh: bool = False,
    timings: MutableMapping[str, float] | None = None,
) -> DiscoveredCatalog:
    """The caller's filter runs before the ceilings on returned tools, so a server with many tools
    still answers a caller allowed a few.
    """
    if listings is None:
        listed, age_s = await _list_live(server, contacts, timings), 0.0
    else:
        listed, age_s = await listings.get_or_load(
            listing_key(server), lambda: _list_live(server, contacts, timings), refresh=refresh
        )
    catalog = _screened(listed, admits)
    return DiscoveredCatalog(tools=catalog.tools, warnings=catalog.warnings, age_s=age_s)


async def _list_live(
    server: ResolvedMcpServer, contacts: ContactObserver | None, timings: MutableMapping[str, float] | None = None
) -> list[MCPTool]:
    admission_started = monotonic()
    try:
        async with DISCOVERY_GATE.slot():
            if timings is not None:
                timings["admission_ms"] = (monotonic() - admission_started) * 1000
            return await _run_in_owner_task(_list_once(server, contacts))
    except McpCapacityUnavailable:
        raise McpExecutionError(CODE_DISCOVERY_CAPACITY_UNAVAILABLE, ExecutionState.NOT_STARTED, 503) from None
    except McpExecutionError:
        raise
    except BaseException as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task is not None and task.cancelling():
            raise
        # Catches BaseException shapes too: a cancelled task group raises a bare CancelledError,
        # which is not an Exception.
        logger.warning("Stateless MCP discovery failed error_class=%s", failure_class(exc))
        if contacts is not None:
            contacts.failed(server.id, server.url, exc, credential_mode=server.credential_mode)
        raise McpExecutionError(CODE_CONNECTION_FAILED, ExecutionState.NOT_STARTED, 502) from None


async def _list_once(server: ResolvedMcpServer, contacts: ContactObserver | None) -> list[MCPTool]:
    stack = AsyncExitStack()
    try:
        session = await stack.enter_async_context(open_session(server))
        try:
            listed = await collect_tools(session, allowed_tools=server.allowed_tools)
        except McpDiscoveryRefused:
            raise McpExecutionError(CODE_DISCOVERY_LIMIT_EXCEEDED, ExecutionState.NOT_STARTED, 502) from None
        if contacts is not None:
            # An allow-list stops the listing early, so only a server without one was read in full.
            contacts.reached(
                server.id,
                server.url,
                catalog_of(listed) if server.allowed_tools is None else None,
                credential_mode=server.credential_mode,
            )
        blocked = set(server.blocked_tools or ())
        return [tool for tool in listed if tool.name not in blocked]
    finally:
        await _close_bounded(stack)


def _screened(listed: list[MCPTool], admits: Callable[[str], bool] | None) -> DiscoveredCatalog:
    if admits is not None:
        listed = [tool for tool in listed if admits(tool.name)]

    tools: list[MCPTool] = []
    warnings: list[tuple[str, str]] = []
    for tool in listed:
        code = screen_tool(tool)
        if code is None:
            tools.append(tool)
        else:
            warnings.append((tool.name, code))

    if len(tools) > DISCOVERY_MAX_TOOLS:
        raise McpExecutionError(CODE_DISCOVERY_LIMIT_EXCEEDED, ExecutionState.NOT_STARTED, 502)
    if _oversized(tools, DISCOVERY_RESPONSE_MAX_BYTES):
        raise McpExecutionError(CODE_DISCOVERY_LIMIT_EXCEEDED, ExecutionState.NOT_STARTED, 502)
    return DiscoveredCatalog(tools=tools, warnings=warnings)


async def collect_tools(session: Any, *, allowed_tools: list[str] | None) -> list[MCPTool]:
    """Pagination stops once every allowlisted name is seen; the returned-tool ceiling applies after
    screening so omitted tools do not displace valid ones.
    """
    allowed = None if allowed_tools is None else set(allowed_tools)
    collected: dict[str, MCPTool] = {}
    examined = 0
    cursor: str | None = None
    seen_cursors: set[str] = set()

    for _ in range(DISCOVERY_MAX_PAGES):
        page = await session.list_tools(params=None if cursor is None else PaginatedRequestParams(cursor=cursor))
        tools = getattr(page, "tools", None)
        if not isinstance(tools, list):
            raise McpDiscoveryRefused
        for tool in tools:
            name = getattr(tool, "name", None)
            if not isinstance(name, str):
                raise McpDiscoveryRefused
            examined += 1
            if examined > DISCOVERY_MAX_EXAMINED:
                raise McpDiscoveryRefused
            if allowed is not None and name not in allowed:
                continue
            previous = collected.get(name)
            if previous is not None:
                # Two different tools under one name are refused: an application maps a model's
                # proposal back to a name.
                if previous != tool:
                    raise McpDiscoveryRefused
                continue
            collected[name] = tool

        if allowed is not None and allowed.issubset(collected):
            break
        cursor = getattr(page, "next_cursor", None)
        if cursor is None:
            break
        if not isinstance(cursor, str) or cursor in seen_cursors:
            # A repeated cursor is refused: the server is broken or trying to hold the session open
            # past every other bound.
            raise McpDiscoveryRefused
        seen_cursors.add(cursor)
    else:
        raise McpDiscoveryRefused

    return list(collected.values())


class CheckFailure(StrEnum):
    """Why a stored server failed its connection check.

    Stored on the server's row and shown to whoever manages it, so each value
    names a cause an operator can act on, and none carries anything the remote
    server said. The first two are decided before any connection is opened.
    """

    UNSAFE_URL = "unsafe_url"
    CREDENTIALS_UNAVAILABLE = "credentials_unavailable"
    UNREACHABLE = "unreachable"
    TLS_FAILED = "tls_failed"
    TIMEOUT = "timeout"
    REDIRECTED = "redirected"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    SERVER_ERROR = "server_error"
    HTTP_ERROR = "http_error"
    NOT_MCP = "not_mcp"
    LIMITS_EXCEEDED = "limits_exceeded"
    CONNECTION_FAILED = "connection_failed"
    SIGN_IN_UNSUPPORTED = "sign_in_unsupported"
    SIGN_IN_UNAVAILABLE = "sign_in_unavailable"


@dataclass(frozen=True, slots=True)
class ServerCheck:
    """descriptions are untrusted text for a person to read, never to act on."""

    tool_names: list[str]
    failure: CheckFailure | None = None
    http_status: int | None = None
    read_only_hinted: list[str] = field(default_factory=list)
    descriptions: dict[str, str] = field(default_factory=dict)


class _UnusableAnswer(Exception):
    def __init__(self, failure: CheckFailure, http_status: int | None) -> None:
        super().__init__(failure.value)
        self.failure = failure
        self.http_status = http_status


_MCP_CONTENT_TYPES = frozenset({"application/json", "text/event-stream"})


def failure_for_status(http_status: int) -> CheckFailure:
    if 300 <= http_status < 400:
        return CheckFailure.REDIRECTED
    if http_status == 401:
        return CheckFailure.UNAUTHORIZED
    if http_status == 403:
        return CheckFailure.FORBIDDEN
    if http_status in {404, 405}:
        return CheckFailure.NOT_FOUND
    if http_status >= 500:
        return CheckFailure.SERVER_ERROR
    return CheckFailure.HTTP_ERROR


def _answers_a_request(request: httpx2.Request) -> bool:
    try:
        return "id" in json.loads(request.content)
    except (ValueError, TypeError, httpx2.RequestNotRead):
        return True


async def refuse_unusable_answer(response: httpx2.Response) -> None:
    """The SDK reports a 404 as session terminated and drops a non-JSON body while initialize times
    out, so this names the cause; POST only.
    """
    if response.request.method != "POST" or response.status_code == 202:
        return
    if not response.is_success:
        raise _UnusableAnswer(failure_for_status(response.status_code), response.status_code)
    content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type not in _MCP_CONTENT_TYPES and _answers_a_request(response.request):
        raise _UnusableAnswer(CheckFailure.NOT_MCP, None)


def _opens_a_session(request: httpx2.Request) -> bool:
    try:
        body = json.loads(request.content)
    except (ValueError, TypeError, httpx2.RequestNotRead):
        return False
    return isinstance(body, dict) and body.get("method") == "initialize"


async def refuse_rejected_token(response: httpx2.Response) -> None:
    """The SDK turns an initialize 401 into a status-less protocol error; only the handshake, since
    an opened session had its token accepted.
    """
    if response.status_code == 401 and response.request.method == "POST" and _opens_a_session(response.request):
        raise _UnusableAnswer(CheckFailure.UNAUTHORIZED, 401)


def _leaves(exc: BaseException, _depth: int = 0) -> Iterator[BaseException]:
    if isinstance(exc, BaseExceptionGroup) and _depth < _FAILURE_GROUP_MAX_DEPTH:
        for inner in exc.exceptions:
            yield from _leaves(inner, _depth + 1)
    else:
        yield exc


def _caused_by_tls(exc: BaseException) -> bool:
    cause = exc.__cause__ or exc.__context__
    for _ in range(_FAILURE_GROUP_MAX_DEPTH):
        if cause is None:
            return False
        if isinstance(cause, ssl.SSLError):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def classify_check_failure(exc: BaseException) -> tuple[CheckFailure, int | None]:
    """The cause arrives as a leaf of a group beside cancellations; what the server answered beats
    connection failure, which beats a deadline.
    """
    leaves = list(_leaves(exc))
    for leaf in leaves:
        if isinstance(leaf, _UnusableAnswer):
            return leaf.failure, leaf.http_status
        if isinstance(leaf, httpx2.HTTPStatusError):
            return failure_for_status(leaf.response.status_code), leaf.response.status_code
    for leaf in leaves:
        if isinstance(leaf, httpx2.ConnectError):
            return (CheckFailure.TLS_FAILED if _caused_by_tls(leaf) else CheckFailure.UNREACHABLE), None
    for leaf in leaves:
        if isinstance(leaf, (McpDiscoveryRefused, TransportResponseTooLarge)):
            return CheckFailure.LIMITS_EXCEEDED, None
        if isinstance(leaf, (httpx2.TimeoutException, TimeoutError)):
            return CheckFailure.TIMEOUT, None
        if isinstance(leaf, MCPError):
            return CheckFailure.NOT_MCP, None
    return CheckFailure.CONNECTION_FAILED, None


async def check_stored_server(server: ResolvedMcpServer) -> ServerCheck:
    """The catalog ignores the allowlist because the reader is choosing what to put on it."""
    deadline = asyncio.timeout(DISCOVERY_TOTAL_TIMEOUT_S)
    try:
        async with deadline, CHECK_GATE.slot():
            return await _run_in_owner_task(_check_once(server))
    except McpCapacityUnavailable:
        raise
    except BaseException as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task is not None and task.cancelling():
            raise
        failure, http_status = (CheckFailure.TIMEOUT, None) if deadline.expired() else classify_check_failure(exc)
        logger.info("Stored MCP server check failed outcome=%s error_class=%s", failure, failure_class(exc))
        return ServerCheck(tool_names=[], failure=failure, http_status=http_status)


async def _check_once(server: ResolvedMcpServer) -> ServerCheck:
    stack = AsyncExitStack()
    try:
        session = await stack.enter_async_context(open_session(server, screen_answers=True))
        return catalog_of(await collect_tools(session, allowed_tools=None))
    finally:
        await _close_bounded(stack)


def catalog_of(tools: Iterable[MCPTool]) -> ServerCheck:
    listed = [tool for tool in tools if not reads_as_pattern(tool.name)]
    return ServerCheck(
        tool_names=[tool.name for tool in listed],
        read_only_hinted=[
            tool.name for tool in listed if tool.annotations is not None and tool.annotations.read_only_hint is True
        ],
        descriptions={tool.name: summary for tool in listed if (summary := tool_summary(tool.description)) is not None},
    )


TOOL_SUMMARY_MAX_LENGTH = 200
"""Longest one-line summary of a tool's description that a check keeps."""


def tool_summary(description: str | None) -> str | None:
    if not description:
        return None
    line = next((line.strip() for line in description.splitlines() if line.strip()), "")
    if not line:
        return None
    return line if len(line) <= TOOL_SUMMARY_MAX_LENGTH else line[: TOOL_SUMMARY_MAX_LENGTH - 1].rstrip() + "…"


async def execute_stored_tool(
    server: ResolvedMcpServer,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    on_dispatch: Callable[[], None] | None = None,
    timings: MutableMapping[str, float] | None = None,
    contacts: ContactObserver | None = None,
) -> CallToolResult:
    """on_dispatch fires immediately before the transport begins writing, the boundary every outcome
    classification turns on.
    """
    record = timings if timings is not None else {}
    admission_started = monotonic()
    try:
        async with EXECUTION_GATE.slot():
            record["admission_ms"] = (monotonic() - admission_started) * 1000
            return await _run_in_owner_task(_execute_once(server, tool_name, arguments, on_dispatch, record, contacts))
    except McpCapacityUnavailable:
        record["admission_ms"] = (monotonic() - admission_started) * 1000
        raise McpExecutionError(CODE_CAPACITY_UNAVAILABLE, ExecutionState.NOT_STARTED, 503) from None


async def _execute_once(
    server: ResolvedMcpServer,
    tool_name: str,
    arguments: dict[str, Any],
    on_dispatch: Callable[[], None] | None,
    timings: MutableMapping[str, float],
    contacts: ContactObserver | None = None,
) -> CallToolResult:
    stack = AsyncExitStack()
    phase_started = monotonic()
    try:
        try:
            session = await stack.enter_async_context(open_session(server))
        except McpExecutionError:
            raise
        except BaseException as exc:
            # Catches BaseException: a dead server surfaces as a bare CancelledError or a group,
            # neither of which is an Exception.
            logger.warning("Stateless MCP connection failed error_class=%s", failure_class(exc))
            task = asyncio.current_task()
            cancelled = isinstance(exc, asyncio.CancelledError) and task is not None and task.cancelling()
            if contacts is not None and not cancelled:
                contacts.failed(server.id, server.url, exc, credential_mode=server.credential_mode)
            raise McpExecutionError(CODE_CONNECTION_FAILED, ExecutionState.NOT_STARTED, 502) from None

        timings["connect_ms"] = (monotonic() - phase_started) * 1000
        if contacts is not None:
            contacts.reached(server.id, server.url, credential_mode=server.credential_mode)
        if on_dispatch is not None:
            on_dispatch()
        phase_started = monotonic()
        try:
            async with asyncio.timeout(CALL_TIMEOUT_S):
                result = await session.call_tool(tool_name, arguments)
        except TimeoutError:
            raise McpExecutionError(CODE_OUTCOME_UNKNOWN, ExecutionState.OUTCOME_UNKNOWN, 504) from None
        except BaseException as exc:
            # Cancellations count as outcome unknown: a cancelled local transport says nothing about
            # whether the remote tool ran.
            logger.warning("Stateless MCP call failed after dispatch error_class=%s", failure_class(exc))
            raise McpExecutionError(CODE_OUTCOME_UNKNOWN, ExecutionState.OUTCOME_UNKNOWN, 502) from None

        finally:
            timings["call_ms"] = (monotonic() - phase_started) * 1000

        if result_exceeds_bound(result):
            # The tool ran, so a result too large to carry is outcome_unknown, not a clean failure.
            raise McpExecutionError(CODE_RESULT_TOO_LARGE, ExecutionState.OUTCOME_UNKNOWN, 502)
        timings["result_bytes"] = len(_encode(result))
        return result
    finally:
        cleanup_started = monotonic()
        await _close_bounded(stack)
        timings["cleanup_ms"] = (monotonic() - cleanup_started) * 1000


async def _close_bounded(stack: AsyncExitStack) -> None:
    """Close runs in the owner task, and a transport that will not close must not replace a result
    already in hand.
    """
    try:
        async with asyncio.timeout(CLEANUP_TIMEOUT_S):
            await stack.aclose()
    except BaseException as exc:
        logger.warning("Stateless MCP cleanup failed error_class=%s", failure_class(exc))
