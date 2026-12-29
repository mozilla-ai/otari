import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Request
from mcp.server.auth.middleware.auth_context import AuthContextMiddleware, get_access_token
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.authentication import AuthCredentials
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from gateway.api.deps import build_personal_access_token_service, oauth_app_issuer, reading_through_mcp
from gateway.auth.models import MCP_ACCESS_TOKEN_PREFIX, PERSONAL_ACCESS_TOKEN_PREFIX
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.unit_of_work import create_unit_of_work
from gateway.version import __version__

MCP_PATH = "/mcp"
_RESOURCE_METADATA_PATH = "/.well-known/oauth-protected-resource"
_AUTHORIZATION_SERVER_METADATA_PATH = "/.well-known/oauth-authorization-server"
_MAX_RESULT_CHARS = 100_000
_LOOPBACK_BASE_URL = "http://otari.internal"
_LOOPBACK_TIMEOUT_SECONDS = 60

_INSTRUCTIONS = """\
Read-only access to an Otari AI gateway, as the person whose access token you hold: their \
organization's spend, usage, requests, budgets, keys and workspaces, exactly as their dashboard \
shows them. Dates are ISO 8601. Money is USD. Start with get_overview or get_usage_summary; use \
api_get for any other GET endpoint of the management API."""

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

WorkspaceId = Annotated[
    str | None, Field(description="Narrow to one workspace (a UUID from list_workspaces). Omit for every one.")
]
StartDate = Annotated[str | None, Field(description="Window start, inclusive (ISO 8601). Omit for the default.")]
EndDate = Annotated[str | None, Field(description="Window end, exclusive (ISO 8601). Omit for now.")]
Models = Annotated[
    list[str] | None,
    Field(description="Only these models, by ID without the provider: gpt-4o-mini, not openai:gpt-4o-mini."),
]
ApiKeyIds = Annotated[list[str] | None, Field(description="Only these API key IDs.")]
UserIds = Annotated[list[str] | None, Field(description="Only these user IDs.")]
Skip = Annotated[int, Field(ge=0, description="Rows to skip, for paging.")]
Limit = Annotated[int, Field(ge=1, le=200, description="Rows to return.")]


class _AccessTokenVerifier:
    async def verify_token(self, token: str) -> AccessToken | None:
        if not token.startswith((PERSONAL_ACCESS_TOKEN_PREFIX, MCP_ACCESS_TOKEN_PREFIX)):
            return None
        async with create_unit_of_work() as uow:
            owner = await build_personal_access_token_service(uow).authenticate(token)
        if owner is None:
            return None
        return AccessToken(token=token, client_id="personal-access-token", scopes=[], subject=str(owner.id))


def _params(**values: Any) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _truncate(text: str) -> str:
    if len(text) <= _MAX_RESULT_CHARS:
        return text
    return text[:_MAX_RESULT_CHARS] + f"\n[truncated: the answer was {len(text)} characters; page or filter it]"


def _document(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _render(document: Any) -> str:
    text = document if isinstance(document, str) else json.dumps(document, separators=(",", ":"), ensure_ascii=False)
    return _truncate(text)


def _refusal(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return f"Otari answered {response.status_code}: {detail if isinstance(detail, str) else response.reason_phrase}"


def build_mcp_server(app: ASGIApp) -> MCPServer[Any]:
    # MCPServer calls logging.basicConfig with a Rich handler on the root logger, so the root logger
    # is put back as it was.
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    server: MCPServer[Any] = MCPServer(
        name="otari",
        title="Otari",
        instructions=_INSTRUCTIONS,
        version=__version__,
    )
    root.handlers[:] = handlers
    root.setLevel(level)

    async def fetch(path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        access = get_access_token()
        if access is None:
            raise ToolError("Not authenticated")
        # ASGITransport awaits the app directly, so httpx's own timeout never fires here.
        try:
            with reading_through_mcp():
                async with (
                    asyncio.timeout(_LOOPBACK_TIMEOUT_SECONDS),
                    httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_LOOPBACK_BASE_URL) as client,
                ):
                    response = await client.get(
                        f"{API_ROOT}{path}", params=params, headers={"Authorization": f"Bearer {access.token}"}
                    )
        except TimeoutError:
            raise ToolError(f"Otari did not answer within {_LOOPBACK_TIMEOUT_SECONDS} seconds") from None
        if response.is_error:
            raise ToolError(_refusal(response))
        return response

    async def get(path: str, params: dict[str, Any] | None = None) -> str:
        return _render(_document(await fetch(path, params)))

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def get_context() -> str:
        return await get("/organizations/me")

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def list_workspaces(skip: Skip = 0, limit: Limit = 100) -> str:
        return await get("/workspaces", _params(skip=skip, limit=limit))

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def get_overview(workspace_id: WorkspaceId = None) -> str:
        return await get("/overview", _params(workspace_id=workspace_id))

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def get_usage_summary(
        start_date: StartDate = None,
        end_date: EndDate = None,
        workspace_id: WorkspaceId = None,
        model: Models = None,
        api_key_id: ApiKeyIds = None,
        user_id: UserIds = None,
        bucket: Annotated[str, Field(pattern="^(hour|day)$", description="Time-series granularity.")] = "day",
        dimensions: Annotated[
            list[str] | None,
            Field(
                description="Breakdowns to compute, each filling by_<value>: model, user, api_key, source, "
                "source_label, endpoint, provider, status_code, tool; or none for totals only. Omit for all."
            ),
        ] = None,
    ) -> str:
        return await get(
            "/organizations/me/usage/summary",
            _params(
                start_date=start_date,
                end_date=end_date,
                workspace_id=workspace_id,
                model=model,
                api_key_id=api_key_id,
                user_id=user_id,
                bucket=bucket,
                dimensions=dimensions,
            ),
        )

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def list_requests(
        start_date: StartDate = None,
        end_date: EndDate = None,
        workspace_id: WorkspaceId = None,
        model: Models = None,
        api_key_id: ApiKeyIds = None,
        user_id: UserIds = None,
        status: Annotated[
            str | None, Field(pattern="^(success|error|absorbed)$", description="Only this outcome.")
        ] = None,
        skip: Skip = 0,
        limit: Limit = 50,
    ) -> str:
        return await get(
            "/organizations/me/usage",
            _params(
                start_date=start_date,
                end_date=end_date,
                workspace_id=workspace_id,
                model=model,
                api_key_id=api_key_id,
                user_id=user_id,
                status=status,
                skip=skip,
                limit=limit,
            ),
        )

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def get_request(
        request_id: Annotated[str, Field(min_length=1, max_length=200, description="An Otari-Request-ID.")],
    ) -> str:
        return await get(f"/organizations/me/traces/requests/{quote(request_id, safe='')}")

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def list_budgets(skip: Skip = 0, limit: Limit = 100) -> str:
        params = _params(skip=skip, limit=limit)
        budgets = await fetch("/organizations/me/budgets", params)
        ceilings = await fetch("/organizations/me/spend-ceilings", params)
        # One document, rendered and truncated as one: two rendered answers spliced together would
        # be cut apart mid-object.
        return _render({"budgets": _document(budgets), "spend_ceilings": _document(ceilings)})

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def list_api_keys(workspace_id: WorkspaceId = None, skip: Skip = 0, limit: Limit = 100) -> str:
        return await get("/organizations/me/keys", _params(workspace_id=workspace_id, skip=skip, limit=limit))

    @server.tool(annotations=_READ_ONLY, structured_output=False)
    async def api_get(
        path: Annotated[
            str,
            Field(
                pattern=r"^/[A-Za-z0-9._~!$&'()*+,;=:@%/-]*$",
                max_length=500,
                description="A management API path below /api/v1, such as /organizations/me/members.",
            ),
        ],
        query: Annotated[
            dict[str, str | list[str]] | None, Field(description="Query parameters; a list repeats the name.")
        ] = None,
    ) -> str:
        if "/../" in f"{path}/" or "//" in path:
            raise ToolError("The path must be a plain path below /api/v1")
        return await get(path, query)

    return server


class McpEndpoint:
    """It authenticates every call itself because the 401 names metadata at the address the caller
    reached; the SDK session manager runs once per instance.
    """

    def __init__(self, server: MCPServer[Any], config: GatewayConfig) -> None:
        self._server, self._config = server, config
        self._verifier = _AccessTokenVerifier()
        self._app: ASGIApp | None = None

    @asynccontextmanager
    async def serving(self) -> AsyncIterator[None]:
        app = self._server.streamable_http_app(
            streamable_http_path=MCP_PATH,
            json_response=True,
            stateless_http=True,
            # A bearer token, never a cookie, authenticates every call, so there is no ambient
            # credential to ride; the SDK default allows only localhost.
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )
        async with self._server.session_manager.run():
            self._app = AuthContextMiddleware(app)
            try:
                yield
            finally:
                self._app = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._app is None:
            await JSONResponse({"detail": "The MCP server is not running"}, status_code=503)(scope, receive, send)
            return
        request = Request(scope)
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        access = await self._verifier.verify_token(token.strip()) if scheme.lower() == "bearer" else None
        if access is None:
            metadata = oauth_app_issuer(request, self._config) + _RESOURCE_METADATA_PATH + MCP_PATH
            challenge = f'Bearer resource_metadata="{metadata}"' + (', error="invalid_token"' if token else "")
            refusal = JSONResponse(
                {"error": "invalid_token", "error_description": "A live Otari access token is required"},
                status_code=401,
                headers={"WWW-Authenticate": challenge},
            )
            await refusal(scope, receive, send)
            return
        scope["user"], scope["auth"] = AuthenticatedUser(access), AuthCredentials(access.scopes)
        await self._app(scope, receive, send)


def mount_mcp_server(app: FastAPI, config: GatewayConfig) -> McpEndpoint:
    endpoint = McpEndpoint(build_mcp_server(app), config)
    app.router.routes.append(Route(MCP_PATH, endpoint, methods=["GET", "POST", "DELETE"], include_in_schema=False))

    async def resource_metadata(request: Request) -> JSONResponse:
        issuer = oauth_app_issuer(request, config)
        return JSONResponse(
            {
                "resource": issuer + MCP_PATH,
                "authorization_servers": [issuer],
                "bearer_methods_supported": ["header"],
                "resource_name": "Otari",
            }
        )

    async def authorization_server_metadata(request: Request) -> JSONResponse:
        issuer = oauth_app_issuer(request, config)
        oauth = f"{issuer}{API_ROOT}/oauth/apps"
        return JSONResponse(
            {
                "issuer": issuer,
                "authorization_endpoint": f"{oauth}/authorize",
                "token_endpoint": f"{oauth}/token",
                "registration_endpoint": f"{oauth}/register",
                "revocation_endpoint": f"{oauth}/revoke",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": ["none"],
                "revocation_endpoint_auth_methods_supported": ["none"],
                "authorization_response_iss_parameter_supported": True,
            }
        )

    # The resource's own path first (RFC 9728 section 3.1), and the bare path for clients that try it.
    for path in (_RESOURCE_METADATA_PATH + MCP_PATH, _RESOURCE_METADATA_PATH):
        app.add_api_route(path, resource_metadata, methods=["GET"], include_in_schema=False)
    app.add_api_route(
        _AUTHORIZATION_SERVER_METADATA_PATH, authorization_server_metadata, methods=["GET"], include_in_schema=False
    )
    return endpoint
