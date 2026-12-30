"""Per-user MCP connections: the sign-in, the token a request carries, its renewal, and every way one ends.

Exercised at the service layer, as `test_workspace_mcp_servers.py` is, because the cases that matter
need identities and users the one bootstrap operator cannot be. The wire is stood in for at the
functions of `_mcp_oauth`, whose own behavior `tests/unit/test_mcp_oauth.py` covers.
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import col

from gateway.api.deps import build_mcp_server_fold
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.tools_exceptions import (
    McpCheckSignInRequiredError,
    McpConnectionFlowError,
    McpConnectionModeError,
    McpConnectionNotFoundError,
    McpConnectionSetupError,
    McpConnectionUnavailableError,
    McpConnectionUpstreamError,
    McpOAuthIssuerChangedError,
    McpSignInLinkOtherUserError,
    McpSignInLinkUsedError,
    McpSignInRequiredError,
    WorkspaceMcpServerNotFoundError,
    WorkspaceMcpServerUnsafeUrlError,
)
from gateway.models.mcp import ResolvedMcpServer
from gateway.models.tenancy import Organization, User, Workspace, WorkspaceMember
from gateway.models.tools import (
    McpCredentialMode,
    McpOAuthFlow,
    McpSignInLinkUse,
    McpUserConnection,
    WorkspaceMcpServer,
)
from gateway.models.users import User as BillingUser
from gateway.repositories.organizations import OrganizationRepositories
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.tools import (
    McpOAuthFlowRepository,
    McpServerAliasRepository,
    McpSignInLinkUseRepository,
    McpUserConnectionRepository,
    WorkspaceMcpServerGrantRepository,
    WorkspaceMcpServerOverrideRepository,
    WorkspaceMcpServerRepository,
)
from gateway.services import mcp_stateless
from gateway.services.mcp_stateless import CheckFailure, McpCapacityUnavailable, ServerCheck
from gateway.services.model_access import McpAccess, mcp_read_tools, revoke_user_mcp_grants
from gateway.services.organizations import OrganizationReach, UserAccess
from gateway.services.secret_box import SecretDecryptionError, decrypt_secret, encrypt_secret, generate_secret_key
from gateway.services.tenancy import workspace_mcp_server_service
from gateway.services.tenancy.workspace_mcp_server_service import (
    WorkspaceMcpConnectionEligibility,
    WorkspaceMcpServerCheckRequest,
    WorkspaceMcpServerCreate,
    WorkspaceMcpServerPublic,
    WorkspaceMcpServers,
    WorkspaceMcpServerService,
    WorkspaceMcpServerUpdate,
)
from gateway.services.tools import (
    AttachedMcpServerIndex,
    McpConnectionService,
    McpGrantMembershipListener,
    McpServerContact,
    McpServerContacts,
    McpSignInReason,
    McpUserTokens,
    McpWorkspaceServers,
    _mcp_connections,
    _mcp_oauth,
)
from gateway.services.tools._mcp_connections import (
    CompletedConnection,
    McpServerRef,
    checked_return_to,
    client_metadata,
    read_sign_in_link,
    sign_in_link,
    stored_oauth_client,
)
from gateway.services.tools._mcp_oauth import (
    AUTH_METHOD_BASIC,
    AUTH_METHOD_POST,
    McpOAuthClient,
    McpOAuthDiscoveryError,
    McpOAuthMetadata,
    McpOAuthPkceUnsupportedError,
    McpOAuthRegistrationError,
    McpOAuthTokenError,
    McpOAuthTokens,
)
from gateway.services.tools._mcp_server_health import ATTACHED_COOLDOWN_S

from .conftest import _to_async_url

pytestmark = pytest.mark.asyncio

PUBLIC_URL = "https://93.184.216.34/mcp"
OTHER_PUBLIC_URL = "https://93.184.216.35/mcp"
ISSUER = "https://93.184.216.36"
# The token a browser holds for a sign-in it started outside a dashboard session.
BROWSER = "browser-token"
ORIGIN = "https://otari.example.com"
CALLBACK = f"{ORIGIN}{API_ROOT}/mcp-connections/callback"


class _Wire:
    """Stands in for the authorization server: what it publishes, registers and issues, and what it was sent."""

    def __init__(self) -> None:
        self.metadata = McpOAuthMetadata(
            authorization_endpoint=f"{ISSUER}/authorize",
            token_endpoint=f"{ISSUER}/token",
            registration_endpoint=f"{ISSUER}/register",
            revocation_endpoint=f"{ISSUER}/revoke",
            scope="files:read",
            resource=PUBLIC_URL,
            issuer=ISSUER,
        )
        self.registrations: list[str] = []
        self.exchanges: list[dict[str, object]] = []
        self.refreshes: list[tuple[McpOAuthClient, str]] = []
        self.revoked: list[str] = []
        self.issue = McpOAuthTokens(access_token="access-1", refresh_token="refresh-1", expires_in=3600)
        self.refresh_error: McpOAuthTokenError | None = None
        self.refresh_gate: asyncio.Event | None = None

    async def discover(self, server_url: str) -> McpOAuthMetadata:
        return self.metadata

    async def register_client(self, registration_endpoint: str, redirect_uri: str) -> McpOAuthClient:
        self.registrations.append(redirect_uri)
        return McpOAuthClient(
            client_id=f"dynamic-{len(self.registrations)}", client_secret="dynamic-secret", auth_method=AUTH_METHOD_POST
        )

    async def exchange_code(
        self,
        token_endpoint: str,
        client: McpOAuthClient,
        *,
        code: str,
        redirect_uri: str,
        verifier: str,
        resource: str | None,
    ) -> McpOAuthTokens:
        if code == "refused":
            raise McpOAuthTokenError("The authorization server refused the code exchange", status_code=400)
        self.exchanges.append(
            {"client": client, "code": code, "redirect_uri": redirect_uri, "verifier": verifier, "resource": resource}
        )
        return self.issue

    async def refresh(
        self,
        token_endpoint: str,
        client: McpOAuthClient,
        *,
        refresh_token: str,
        resource: str | None,
        deadline: float | None = None,
    ) -> McpOAuthTokens:
        self.refreshes.append((client, refresh_token))
        if self.refresh_gate is not None:
            # As the wire does: the deadline covers waiting for the answer, and nothing after it.
            try:
                await asyncio.wait_for(self.refresh_gate.wait(), deadline)
            except TimeoutError:
                raise McpOAuthTokenError("The token endpoint did not answer in time") from None
        if self.refresh_error is not None:
            raise self.refresh_error
        count = len(self.refreshes)
        return McpOAuthTokens(access_token=f"renewed-{count}", refresh_token=f"rotated-{count}", expires_in=3600)

    async def revoke(self, revocation_endpoint: str, client: McpOAuthClient, *, token: str) -> bool:
        self.revoked.append(token)
        return True


@pytest.fixture(autouse=True)
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    fake = _Wire()
    for name in ("discover", "register_client", "exchange_code", "refresh", "revoke"):
        monkeypatch.setattr(_mcp_oauth, name, getattr(fake, name))
    return fake


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    yield


@pytest.fixture(autouse=True)
def checks(monkeypatch: pytest.MonkeyPatch) -> list[ResolvedMcpServer]:
    """Stands in for the connection check, and keeps the server each one was run with."""
    seen: list[ResolvedMcpServer] = []

    async def check(server: ResolvedMcpServer) -> ServerCheck:
        seen.append(server)
        return ServerCheck(tool_names=["list_files"])

    monkeypatch.setattr(mcp_stateless, "check_stored_server", check)
    return seen


@pytest.fixture
def config(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> GatewayConfig:
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)
    return test_config


@pytest_asyncio.fixture
async def tokens(async_db: AsyncSession, postgres_url: str) -> AsyncGenerator[McpUserTokens, None]:
    """The request path's token reader, renewing in a session of its own as it does in a running gateway."""
    engine = create_async_engine(_to_async_url(postgres_url))
    factory = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def unit_of_work() -> AsyncIterator[UnitOfWork]:
        async with factory() as session:
            yield UnitOfWork(session)

    try:
        yield McpUserTokens(McpUserConnectionRepository(async_db), unit_of_work=unit_of_work)
    finally:
        await engine.dispose()


def _connections(db: AsyncSession, config: GatewayConfig) -> McpConnectionService:
    uow = UnitOfWork(db)
    return McpConnectionService(
        uow,
        WorkspaceMcpServerRepository(uow),
        McpUserConnectionRepository(uow),
        McpOAuthFlowRepository(uow),
        McpSignInLinkUseRepository(uow),
        config,
        eligibility=WorkspaceMcpConnectionEligibility(
            uow,
            WorkspaceRepository(uow),
            WorkspaceMemberRepository(uow),
            OrganizationMemberRepository(uow),
            UserRepository(uow),
        ),
        users=UserAccess(OrganizationRepositories.on(uow)),
        views=McpWorkspaceServers(
            WorkspaceMcpServerRepository(uow), WorkspaceMcpServerOverrideRepository(uow), McpServerAliasRepository(uow)
        ),
    )


def _reach(uow: UnitOfWork) -> OrganizationReach:
    return OrganizationReach(
        WorkspaceRepository(uow), WorkspaceMemberRepository(uow), OrganizationMemberRepository(uow)
    )


def _service(db: AsyncSession, config: GatewayConfig) -> WorkspaceMcpServerService:
    return WorkspaceMcpServerService(
        db, connections=_connections(db, config), fold=build_mcp_server_fold(db), config=config
    )


async def _organization(db: AsyncSession) -> Organization:
    return await OrganizationRepository(db).create_organization(name="Acme", slug="acme", created_by_user_id=None)


async def _member(db: AsyncSession, organization: Organization, *, role: str, name: str) -> User:
    user = await UserRepository(db).create_local_identity(full_name=name, active_organization_id=organization.id)
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role=role
    )
    return user


class _World:
    """One workspace with an owner, a plain member, and a per-user server."""

    def __init__(self, workspace: Workspace, owner: User, member: User, server: WorkspaceMcpServerPublic) -> None:
        self.workspace = workspace
        self.owner = owner
        self.member = member
        self.server = server


async def _world(db: AsyncSession, config: GatewayConfig, **server: object) -> _World:
    organization = await _organization(db)
    owner = await _member(db, organization, role="owner", name="Owner")
    member = await _member(db, organization, role="member", name="Member")
    workspace = await WorkspaceRepository(db).create_workspace(
        name="Default", organization_id=organization.id, created_by_user_id=owner.id
    )
    await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=member.id, role="member")
    fields: dict[str, object] = {"name": "drive", "url": PUBLIC_URL, "credential_mode": "per_user"}
    fields.update(server)
    created = await _service(db, config).create_server(
        user=owner,
        workspace_id=workspace.id,
        request=WorkspaceMcpServerCreate(**fields),  # type: ignore[arg-type]
    )
    return _World(workspace, owner, member, created)


def _state(authorization_url: str) -> str:
    return parse_qs(urlsplit(authorization_url).query)["state"][0]


async def _sign_in(db: AsyncSession, config: GatewayConfig, world: _World, user: User) -> None:
    service = _service(db, config)
    started = await service.start_connection(
        user=user, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    await service.complete_connection(user=user, state=_state(started.authorization_url), code="code")


async def _row(db: AsyncSession, server_id: uuid.UUID) -> WorkspaceMcpServer:
    row = await db.get(WorkspaceMcpServer, server_id, populate_existing=True)
    assert row is not None
    return row


async def _connection(db: AsyncSession, server_id: uuid.UUID, user_id: str) -> McpUserConnection | None:
    return (
        await db.execute(
            select(McpUserConnection)
            .where(McpUserConnection.server_id == server_id, McpUserConnection.user_id == user_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()


async def _expire(
    db: AsyncSession,
    server_id: uuid.UUID,
    *,
    ago: timedelta = timedelta(minutes=1),
    issued_ago: timedelta = timedelta(hours=1),
) -> None:
    """Move a connection's token to an hour-long one that expired ``ago`` (or, negative, expires that far ahead)."""
    now = datetime.now(UTC)
    await db.execute(
        update(McpUserConnection)
        .where(McpUserConnection.server_id == server_id)
        .values(expires_at=now - ago, updated_at=now - issued_ago)
    )
    await db.commit()


# --------------------------------------------------------------------------- #
# The credential mode
# --------------------------------------------------------------------------- #


async def test_a_server_is_shared_unless_it_says_otherwise(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, credential_mode="shared", authorization_token="shared-token")

    assert world.server.credential_mode == "shared"
    assert world.server.has_token is True
    assert (await _row(async_db, world.server.id)).credential_mode == "shared"
    with pytest.raises(McpConnectionModeError):
        await _service(async_db, config).start_connection(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )


async def test_a_per_user_server_takes_no_shared_token_and_needs_https(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    with pytest.raises(ValueError, match="takes no authorization_token"):
        WorkspaceMcpServerCreate(
            name="x", url=PUBLIC_URL, credential_mode=McpCredentialMode.PER_USER, authorization_token="t"
        )
    # A shared server takes a client too: its manager may sign in for everyone through it.
    assert WorkspaceMcpServerCreate(name="x", url=PUBLIC_URL, oauth_client_id="client").oauth_client_id == "client"

    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await _world(async_db, config, url="http://93.184.216.34/mcp")


async def test_per_user_mode_needs_a_public_base_url_and_a_secret_key(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "public_base_url", None)
    with pytest.raises(McpConnectionSetupError, match="public_base_url"):
        await _world(async_db, config)
    await async_db.rollback()

    monkeypatch.setattr(config, "public_base_url", ORIGIN)
    monkeypatch.delenv("OTARI_SECRET_KEY")
    with pytest.raises(SecretBoxUnavailableTenancyError):
        await _world(async_db, config)


async def test_a_per_user_server_is_checked_through_a_sign_in_that_connects_nothing(
    async_db: AsyncSession, config: GatewayConfig, checks: list[ResolvedMcpServer], wire: _Wire
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}

    assert world.server.health is None, "nobody has checked it yet, which is not a failure"
    assert checks == []
    with pytest.raises(McpCheckSignInRequiredError) as refused:
        await service.check_server(user=world.owner, **ids)
    assert str(world.server.id) not in str(refused.value), "a plain sentence, not the server's id"
    assert refused.value.status_code == 409
    with pytest.raises(McpConnectionSetupError):
        await service.check_connection(
            user=world.owner,
            workspace_id=world.workspace.id,
            request=WorkspaceMcpServerCheckRequest(url=PUBLIC_URL, server_id=world.server.id),
        )

    # The owner's own connection, made before the check, which the check must neither use nor touch.
    await _sign_in(async_db, config, world, world.owner)
    own = await _connection(async_db, world.server.id, str(world.owner.id))
    assert own is not None
    own_token = own.encrypted_access_token

    wire.issue = McpOAuthTokens(access_token="check-access", refresh_token="check-refresh", expires_in=3600)
    started = await service.start_check_sign_in(user=world.owner, return_to="/mcp-servers", **ids)
    done = await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")

    assert done.checked
    assert checks[-1].authorization_token == "check-access", "checked with the check's own sign-in"
    row = await _row(async_db, world.server.id)
    assert row.health is not None and row.health["status"] == "healthy"
    after = await _connection(async_db, world.server.id, str(world.owner.id))
    assert after is not None and after.encrypted_access_token == own_token, "the owner's connection is untouched"
    await asyncio.sleep(0)
    assert wire.revoked == ["check-refresh"], "the check's tokens are revoked, not kept"


async def test_a_check_sign_in_whose_server_moved_after_the_callback_sends_its_token_nowhere(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, checks: list[ResolvedMcpServer]
) -> None:
    """The sign-in was approved for one URL; an edit landing before the check must not get the token."""
    world = await _world(async_db, config)
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    started = await service.start_check_sign_in(user=world.owner, return_to=None, **ids)
    connections = service._connection_service()
    complete = connections.complete

    async def complete_then_move(**kwargs: Any) -> CompletedConnection:
        done = await complete(**kwargs)
        await async_db.execute(
            update(WorkspaceMcpServer).where(col(WorkspaceMcpServer.id) == world.server.id).values(url=OTHER_PUBLIC_URL)
        )
        await async_db.commit()
        return done

    connections.complete = complete_then_move  # type: ignore[method-assign]
    service._connection_service = lambda: connections  # type: ignore[method-assign]
    before = len(checks)

    with pytest.raises(McpConnectionFlowError):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")

    assert len(checks) == before, "no check ran with the token"


async def test_a_token_signed_in_for_another_url_than_the_request_resolved_is_withheld(
    async_db: AsyncSession, config: GatewayConfig, tokens: McpUserTokens
) -> None:
    """The request read the old URL; a URL edit and a new sign-in landed before it read the token."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    resolved = McpServerRef.of(await _row(async_db, world.server.id))
    await async_db.execute(
        update(McpUserConnection)
        .where(McpUserConnection.server_id == world.server.id)
        .values(server_url=OTHER_PUBLIC_URL)
    )
    await async_db.commit()

    with pytest.raises(McpConnectionUnavailableError):
        await tokens.token_for(resolved, str(world.member.id))
    with pytest.raises(McpConnectionUnavailableError):
        await tokens.renew_rejected(resolved, str(world.member.id), "access-1")


async def test_a_failed_listing_after_one_users_sign_in_keeps_the_read_hints_for_everyone(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With unset labels, '@read' follows the hints; one user's 403 must not take '@read' from everyone."""
    world = await _world(async_db, config)
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(
            health={
                "status": "healthy",
                "checked_at": datetime.now(UTC).isoformat(),
                "tools": ["list_files", "delete_file"],
                "read_only_hinted_tools": ["list_files"],
                "tool_count": 2,
            },
            read_tools_hinted=["list_files"],
        )
    )
    await async_db.commit()

    async def refused(server: ResolvedMcpServer) -> ServerCheck:
        return ServerCheck(tool_names=[], failure=CheckFailure.FORBIDDEN, http_status=403)

    monkeypatch.setattr(mcp_stateless, "check_stored_server", refused)
    await _sign_in(async_db, config, world, world.member)

    row = await _row(async_db, world.server.id)
    assert row.health is not None and row.health["status"] == "failing"
    assert row.health["read_only_hinted_tools"] == ["list_files"]


async def test_an_allow_list_edit_keeps_the_read_hints_a_check_cannot_list_again(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    """A per-user server's check after the edit reaches only its sign-in setup; '@read' must not go empty."""
    world = await _world(async_db, config, everyone_tools=["@read"])
    checked_at = datetime.now(UTC).isoformat()
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(
            health={
                "status": "healthy",
                "checked_at": checked_at,
                "tools": ["list_files", "delete_file"],
                "read_only_hinted_tools": ["list_files"],
                "tool_count": 2,
            },
            read_tools_hinted=["list_files"],
        )
    )
    await async_db.commit()

    await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(allowed_tools=["list_files", "rename_file"]),
    )

    row = await _row(async_db, world.server.id)
    assert row.read_tools is None and row.health is not None
    assert (row.health["read_only_hinted_tools"], row.health["checked_at"]) == (["list_files"], checked_at)
    assert (row.health["tool_count"], row.health["missing_allowed_tools"]) == (1, ["rename_file"])
    assert mcp_read_tools(row.read_tools, row.read_tools_hinted) == ["list_files"]

    # Another URL is another server: what the old one offered says nothing about it.
    await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=PUBLIC_URL + "/v2"),
    )
    moved = await _row(async_db, world.server.id)
    assert (moved.health, moved.read_tools_hinted) == (None, None)


async def test_a_check_sign_in_never_becomes_a_connection(
    async_db: AsyncSession, config: GatewayConfig, checks: list[ResolvedMcpServer]
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}

    with pytest.raises(NotAuthorizedError):
        await service.start_check_sign_in(user=world.member, return_to=None, **ids)

    started = await service.start_check_sign_in(user=world.owner, return_to=None, **ids)
    await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")

    assert await _connection(async_db, world.server.id, str(world.owner.id)) is None
    assert (await service.my_connections(user=world.owner, workspace_id=world.workspace.id)).data == []
    with pytest.raises(McpConnectionFlowError):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")


def _catalog(monkeypatch: pytest.MonkeyPatch, seen: list[ResolvedMcpServer]) -> None:
    """A server offering three tools, two of them described."""

    async def check(server: ResolvedMcpServer) -> ServerCheck:
        seen.append(server)
        return ServerCheck(
            tool_names=["list_files", "read_file", "delete_file"],
            descriptions={
                "list_files": "List the files in a folder.\nIncludes hidden files.",
                "delete_file": "Delete one file.",
            },
        )

    monkeypatch.setattr(mcp_stateless, "check_stored_server", check)


async def test_a_member_sees_the_tools_their_own_rule_admits(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[ResolvedMcpServer] = []
    _catalog(monkeypatch, seen)
    world = await _world(async_db, config, everyone_tools=["list_*", "read_file"])
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}

    unknown = await service.my_tools(user=world.member, **ids)
    assert (unknown.known, unknown.access, unknown.tools) == (False, "some", []), "never checked, never connected"
    assert seen == [], "nothing is listed for someone with no connection"

    started = await service.start_check_sign_in(user=world.owner, return_to=None, **ids)
    await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")
    everyone = await service.my_tools(user=world.member, **ids)
    assert everyone.known and everyone.decided_by == "everyone"
    assert [(tool.name, tool.description) for tool in everyone.tools] == [
        ("list_files", "List the files in a folder.\nIncludes hidden files."),
        ("read_file", None),
    ]

    await _sign_in(async_db, config, world, world.member)
    await WorkspaceMcpServerGrantRepository(async_db).put(
        await _row(async_db, world.server.id),
        workspace_id=world.workspace.id,
        api_key_ids=[],
        user_ids=[str(world.member.id)],
        tools=["delete_file"],
    )
    await async_db.commit()
    own = await service.my_tools(user=world.member, **ids)
    assert own.decided_by == "user"
    assert [tool.name for tool in own.tools] == ["delete_file"]
    assert [tool.name for tool in (await service.my_tools(user=world.owner, **ids)).tools] == [
        "list_files",
        "read_file",
    ], "each caller gets their own rule, never another's"

    await service.update_server(user=world.owner, request=WorkspaceMcpServerUpdate(enabled=False), **ids)
    disabled = await service.my_tools(user=world.member, **ids)
    assert (disabled.decided_by, disabled.access, disabled.tools) == ("server", "none", [])


async def test_a_connected_member_gets_the_tools_listed_with_their_own_account(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[ResolvedMcpServer] = []
    _catalog(monkeypatch, seen)
    world = await _world(async_db, config, everyone_tools=["*"])
    service = _service(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    listed = await service.my_tools(user=world.member, workspace_id=world.workspace.id, server_id=world.server.id)

    assert listed.known and listed.access == "all"
    assert [tool.name for tool in listed.tools] == ["list_files", "read_file", "delete_file"]
    assert seen[-1].authorization_token == "access-1"


async def test_a_members_sign_in_lists_the_server_once_and_records_it_as_a_check_does(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[ResolvedMcpServer] = []
    _catalog(monkeypatch, seen)
    world = await _world(async_db, config)
    assert (await _row(async_db, world.server.id)).health is None

    await _sign_in(async_db, config, world, world.member)

    assert [server.authorization_token for server in seen] == ["access-1"], "listed once, with the fresh sign-in"
    health = (await _row(async_db, world.server.id)).health
    assert health is not None
    assert (health["status"], health["tools"]) == ("healthy", ["list_files", "read_file", "delete_file"])
    assert health["checked_at"]


async def test_one_person_s_listing_is_not_recorded_on_an_organization_s_per_user_server(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every workspace of the organization reads the server's health, and one account lists what that account may."""
    seen: list[ResolvedMcpServer] = []
    _catalog(monkeypatch, seen)
    world = await _world(async_db, config)
    row = await _row(async_db, world.server.id)
    row.workspace_id = None
    await async_db.commit()

    await _sign_in(async_db, config, world, world.member)
    assert seen == []
    assert (await _row(async_db, world.server.id)).health is None

    # Nor what a request through that person's connection listed: it still says the server answered.
    @asynccontextmanager
    async def unit_of_work() -> AsyncIterator[UnitOfWork]:
        async with AsyncSession(async_db.bind, expire_on_commit=False) as session:
            yield UnitOfWork(session)

    listing = ServerCheck(tool_names=["list_files", "delete_file"])
    contact = McpServerContact(server_id=world.server.id, url=PUBLIC_URL, listing=listing)
    assert await McpServerContacts(unit_of_work=unit_of_work)._store(contact) == "decided"
    health = (await _row(async_db, world.server.id)).health
    assert health is not None
    assert (health["status"], health.get("tools", [])) == ("healthy", [])


async def test_a_contact_made_before_the_server_switched_credential_mode_is_not_recorded(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """A personal account's listing that lands after a switch to shared would otherwise read as everyone's."""
    world = await _world(async_db, config)
    row = await _row(async_db, world.server.id)
    row.credential_mode = McpCredentialMode.SHARED
    await async_db.commit()

    @asynccontextmanager
    async def unit_of_work() -> AsyncIterator[UnitOfWork]:
        async with AsyncSession(async_db.bind, expire_on_commit=False) as session:
            yield UnitOfWork(session)

    contacts = McpServerContacts(unit_of_work=unit_of_work)
    listing = ServerCheck(tool_names=["list_files"])
    personal = McpServerContact(
        server_id=world.server.id, url=PUBLIC_URL, listing=listing, credential_mode=McpCredentialMode.PER_USER
    )
    assert await contacts._store(personal) == "stale"
    assert (await _row(async_db, world.server.id)).health is None

    shared = dataclasses.replace(personal, credential_mode=McpCredentialMode.SHARED)
    assert await contacts._store(shared) == "decided"
    health = (await _row(async_db, world.server.id)).health
    assert health is not None and health["tools"] == ["list_files"]


async def test_a_listing_that_fails_right_after_a_sign_in_is_recorded_and_does_not_fail_the_sign_in(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)

    async def failing(server: ResolvedMcpServer) -> ServerCheck:
        return ServerCheck(tool_names=[], failure=CheckFailure.SERVER_ERROR, http_status=500)

    monkeypatch.setattr(mcp_stateless, "check_stored_server", failing)
    await _sign_in(async_db, config, world, world.member)

    assert await _connection(async_db, world.server.id, str(world.member.id)) is not None
    health = (await _row(async_db, world.server.id)).health
    assert health is not None
    assert (health["status"], health["error"]) == ("failing", "server_error")

    async def busy(server: ResolvedMcpServer) -> ServerCheck:
        raise McpCapacityUnavailable

    # No check slot free: the sign-in still finishes, and the health stays as it was.
    monkeypatch.setattr(mcp_stateless, "check_stored_server", busy)
    await _sign_in(async_db, config, world, world.owner)
    assert await _connection(async_db, world.server.id, str(world.owner.id)) is not None


async def test_a_member_of_another_workspace_cannot_read_a_servers_tools(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    organization = await OrganizationRepository(async_db).create_organization(
        name="Other", slug="other", created_by_user_id=None
    )
    stranger = await _member(async_db, organization, role="owner", name="Stranger")

    with pytest.raises(TenancyError):
        await _service(async_db, config).my_tools(
            user=stranger, workspace_id=world.workspace.id, server_id=world.server.id
        )


# --------------------------------------------------------------------------- #
# Signing in
# --------------------------------------------------------------------------- #


async def test_a_sign_in_registers_a_client_once_and_stores_only_ciphertext(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)

    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to="/mcp-servers"
    )

    query = {key: value[0] for key, value in parse_qs(urlsplit(started.authorization_url).query).items()}
    assert started.authorization_url.startswith(f"{ISSUER}/authorize?")
    assert query["redirect_uri"] == CALLBACK
    assert query["client_id"] == "dynamic-1"
    assert query["code_challenge_method"] == "S256"
    assert query["resource"] == PUBLIC_URL
    flow = (await async_db.execute(select(McpOAuthFlow))).scalar_one()
    assert query["state"] not in (flow.state_hash, flow.encrypted_code_verifier)
    assert _mcp_oauth.code_challenge(decrypt_secret(flow.encrypted_code_verifier)) == query["code_challenge"]
    assert (flow.user_id, flow.identity_id, flow.return_to) == (
        str(world.member.id),
        world.member.id,
        "/mcp-servers",
    )
    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.dynamic and client.redirect_uri == CALLBACK
    assert client.encrypted_secret is not None and decrypt_secret(client.encrypted_secret) == "dynamic-secret"

    done = await service.complete_connection(user=world.member, state=query["state"], code="the-code")

    assert (done.server_id, done.workspace_id, done.server_name, done.return_to) == (
        world.server.id,
        world.workspace.id,
        "drive",
        "/mcp-servers",
    )
    assert wire.exchanges[0]["code"] == "the-code"
    assert wire.exchanges[0]["resource"] == PUBLIC_URL
    assert wire.exchanges[0]["client"] == McpOAuthClient("dynamic-1", "dynamic-secret", AUTH_METHOD_POST)
    connection = await _connection(async_db, world.server.id, str(world.member.id))
    assert connection is not None
    assert "access-1" not in connection.encrypted_access_token
    assert decrypt_secret(connection.encrypted_access_token) == "access-1"
    assert connection.encrypted_refresh_token is not None
    assert decrypt_secret(connection.encrypted_refresh_token) == "refresh-1"
    assert connection.expires_at is not None and connection.expires_at > datetime.now(UTC) + timedelta(minutes=50)
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None

    await _sign_in(async_db, config, world, world.owner)
    assert wire.registrations == [CALLBACK], "the second person signs in through the client the first registered"


async def test_a_manager_reads_how_many_users_connected_and_a_member_does_not(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)

    async def counts(user: User) -> list[int | None]:
        listed = await service.list_servers(user=user, workspace_id=world.workspace.id)
        one = await service.get_server(user=user, workspace_id=world.workspace.id, server_id=world.server.id)
        return [listed.data[0].connected_users, one.connected_users]

    assert await counts(world.owner) == [0, 0]
    await _sign_in(async_db, config, world, world.owner)
    await _sign_in(async_db, config, world, world.member)

    assert await counts(world.owner) == [2, 2]
    assert await counts(world.member) == [None, None]


async def test_a_managers_own_connection_heads_the_first_page_of_who_is_connected(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)
    # The owner connected last, so oldest-first alone would put them on the second page.
    members = await _connection(async_db, world.server.id, str(world.member.id))
    owners = await _connection(async_db, world.server.id, str(world.owner.id))
    assert members is not None and owners is not None
    owners.created_at = members.created_at + timedelta(minutes=1)
    await async_db.commit()

    async def page(skip: int) -> list[str]:
        listed = await service.server_connections(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, skip=skip, limit=1
        )
        assert listed.count == 2
        return [row.user_id for row in listed.data]

    assert await page(0) == [str(world.owner.id)]
    assert await page(1) == [str(world.member.id)]


async def test_the_public_shape_never_carries_a_secret(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    service = _service(async_db, config)
    await _sign_in(async_db, config, world, world.owner)

    server = await service.get_server(user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id)
    mine = await service.my_connections(user=world.owner, workspace_id=world.workspace.id)
    theirs = await service.server_connections(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
    )

    assert (server.oauth_client_id, server.has_oauth_client_secret) == ("my-client", True)
    assert [connection.server_id for connection in mine.data] == [world.server.id]
    assert mine.data[0].renewable is True
    dumped = server.model_dump_json() + mine.model_dump_json() + theirs.model_dump_json()
    for secret in ("my-secret", "access-1", "refresh-1"):
        assert secret not in dumped


async def test_a_managers_client_is_never_sent_to_another_authorization_server_until_it_is_saved_again(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    assert (await _row(async_db, world.server.id)).oauth_client_issuer == ISSUER

    # The server now names another authorization server, which would be sent the secret.
    moved = "https://93.184.216.37"
    wire.metadata = dataclasses.replace(wire.metadata, issuer=moved, token_endpoint=f"{moved}/token")
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    with pytest.raises(McpOAuthIssuerChangedError) as refused:
        await service.start_connection(user=world.owner, return_to=None, **ids)
    assert refused.value.error_code == "mcp_oauth_issuer_changed"
    assert "A workspace admin must save the OAuth client again" in str(refused.value)
    assert len(wire.exchanges) == 1
    assert (await _row(async_db, world.server.id)).oauth_client_issuer == ISSUER

    # Saving the client again, even unchanged, approves the server the next sign-in finds.
    await service.update_server(
        user=world.owner, request=WorkspaceMcpServerUpdate(oauth_client_secret="my-secret"), **ids
    )
    assert (await _row(async_db, world.server.id)).oauth_client_issuer is None
    await _sign_in(async_db, config, world, world.owner)
    assert (await _row(async_db, world.server.id)).oauth_client_issuer == moved
    assert wire.registrations == []


async def test_a_moved_organization_server_sends_its_members_to_the_organizations_admins(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    """A workspace admin cannot save an organization's server, so the refusal names who can."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    row = await _row(async_db, world.server.id)
    row.workspace_id = None
    await async_db.commit()

    moved = "https://93.184.216.37"
    wire.metadata = dataclasses.replace(wire.metadata, issuer=moved, token_endpoint=f"{moved}/token")
    with pytest.raises(McpOAuthIssuerChangedError) as refused:
        await _service(async_db, config).start_connection(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
    assert "An organization owner or admin" in str(refused.value)
    assert "Organization > MCP servers" in str(refused.value)
    assert "workspace admin" not in str(refused.value)


async def test_a_managers_client_is_never_sent_to_a_moved_token_endpoint_under_the_same_issuer(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A server that is its own authorization server can keep its issuer and move the endpoint the secret goes to."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    assert (await _row(async_db, world.server.id)).oauth_client_token_endpoint == f"{ISSUER}/token"

    wire.metadata = dataclasses.replace(wire.metadata, token_endpoint="https://93.184.216.38/token")
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    with pytest.raises(McpOAuthIssuerChangedError):
        await service.start_connection(user=world.owner, return_to=None, **ids)

    assert len(wire.exchanges) == 1, "no code was exchanged, so the secret was not sent"
    row = await _row(async_db, world.server.id)
    assert (row.oauth_client_issuer, row.oauth_client_token_endpoint) == (ISSUER, f"{ISSUER}/token")


async def test_a_sign_in_started_before_the_client_was_saved_again_sends_it_nowhere(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    started = await service.start_connection(user=world.member, return_to=None, **ids)
    await service.update_server(
        user=world.owner, request=WorkspaceMcpServerUpdate(oauth_client_secret="new-secret"), **ids
    )

    with pytest.raises(McpConnectionFlowError):
        await service.complete_connection(user=world.member, state=_state(started.authorization_url), code="code")

    assert wire.exchanges == []


async def test_a_renewal_sends_no_secret_to_a_token_endpoint_the_client_is_no_longer_pinned_to(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(oauth_client_token_endpoint="https://93.184.216.38/token")
    )
    await async_db.commit()

    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(await _row(async_db, world.server.id), str(world.member.id))

    assert wire.refreshes == []
    assert await _connection(async_db, world.server.id, str(world.member.id)) is not None


async def test_a_renewal_after_the_secret_was_saved_again_waits_for_a_sign_in_to_approve_its_endpoint(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """Saving the client clears what it was approved for, so the new secret goes nowhere until a sign-in pins it."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="old-secret")
    await _sign_in(async_db, config, world, world.member)
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    await service.update_server(
        user=world.owner, request=WorkspaceMcpServerUpdate(oauth_client_secret="new-secret"), **ids
    )
    user_id = str(world.member.id)

    # Inside its lifetime the token is still used as it is, and nothing is sent anywhere.
    await _expire(async_db, world.server.id, ago=-timedelta(minutes=1))
    assert await tokens.token_for(await _row(async_db, world.server.id), user_id) == "access-1"
    await _expire(async_db, world.server.id)
    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(await _row(async_db, world.server.id), user_id)
    with pytest.raises(McpSignInRequiredError):
        await tokens.renew_rejected(await _row(async_db, world.server.id), user_id, "access-1")
    assert wire.refreshes == []
    assert await _connection(async_db, world.server.id, user_id) is not None

    # Another sign-in pins the client to the same token endpoint, and the kept connection renews again.
    await _sign_in(async_db, config, world, world.owner)
    assert await tokens.token_for(await _row(async_db, world.server.id), user_id) == "renewed-1"
    [(client, _)] = wire.refreshes
    assert client.client_secret == "new-secret"


async def test_a_managers_client_is_never_sent_to_a_moved_revocation_endpoint(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    assert (await _row(async_db, world.server.id)).oauth_client_revocation_endpoint == f"{ISSUER}/revoke"

    wire.metadata = dataclasses.replace(wire.metadata, revocation_endpoint="https://93.184.216.38/revoke")
    with pytest.raises(McpOAuthIssuerChangedError):
        await _service(async_db, config).start_connection(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
    assert len(wire.exchanges) == 1


@pytest.mark.parametrize("pinned", [None, "https://93.184.216.38/revoke"])
async def test_a_revocation_sends_nothing_to_an_endpoint_the_client_is_not_approved_for(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, pinned: str | None
) -> None:
    """Saved again (no pin) or pinned elsewhere: the connection still goes, and nothing is sent to revoke it."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(oauth_client_revocation_endpoint=pinned)
    )
    await async_db.commit()

    await _service(async_db, config).disconnect(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id
    )

    assert wire.revoked == []
    assert await _connection(async_db, world.server.id, str(world.member.id)) is None


async def test_a_removal_revokes_nothing_at_an_endpoint_the_client_is_not_approved_for(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    await _sign_in(async_db, config, world, world.member)
    service = _service(async_db, config)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}
    await service.update_server(
        user=world.owner, request=WorkspaceMcpServerUpdate(oauth_client_secret="new-secret"), **ids
    )

    await service.delete_server(user=world.owner, **ids)
    await _drain_revocations()

    assert wire.revoked == []


async def test_an_edit_waits_for_another_that_moved_the_url_and_decides_against_the_moved_server(
    async_db: AsyncSession, config: GatewayConfig, postgres_url: str
) -> None:
    """Otherwise a secret rotated on the old client lands beside the new URL, and is sent there."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    service = _service(async_db, config)
    server_id = world.server.id
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as other:
            await other.execute(
                select(WorkspaceMcpServer).where(col(WorkspaceMcpServer.id) == server_id).with_for_update()
            )
            rotating = asyncio.create_task(
                service.update_server(
                    user=world.owner,
                    workspace_id=world.workspace.id,
                    server_id=server_id,
                    request=WorkspaceMcpServerUpdate(oauth_client_secret="rotated"),
                )
            )
            await asyncio.sleep(0.2)
            assert not rotating.done(), "the edit waits for the row"
            await other.execute(
                update(WorkspaceMcpServer)
                .where(col(WorkspaceMcpServer.id) == server_id)
                .values(url=OTHER_PUBLIC_URL, oauth_client=None, oauth_client_issuer=None)
            )
            await other.commit()
            await asyncio.gather(rotating, return_exceptions=True)
    finally:
        await engine.dispose()

    row = await _row(async_db, server_id)
    assert row.url == OTHER_PUBLIC_URL
    assert row.oauth_client is None or row.oauth_client.get("client_id") != "my-client"


async def test_a_client_otari_registered_is_registered_again_with_a_new_authorization_server(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    moved = "https://93.184.216.37"
    wire.metadata = dataclasses.replace(wire.metadata, issuer=moved, token_endpoint=f"{moved}/token")

    await _sign_in(async_db, config, world, world.owner)

    row = await _row(async_db, world.server.id)
    assert len(wire.registrations) == 2
    assert row.oauth_client_issuer == moved
    assert row.oauth_client is not None and row.oauth_client["client_id"] == "dynamic-2"
    assert wire.exchanges[-1]["client"].client_id == "dynamic-2"  # type: ignore[attr-defined]


async def test_a_managers_own_client_is_used_and_none_is_registered(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")

    await _sign_in(async_db, config, world, world.member)

    assert wire.registrations == []
    # The metadata lists no methods, which RFC 8414 section 2 reads as client_secret_basic.
    assert wire.exchanges[0]["client"] == McpOAuthClient("my-client", "my-secret", AUTH_METHOD_BASIC)


async def test_a_server_that_registers_no_client_asks_for_a_client_id(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)

    async def refuse(registration_endpoint: str, redirect_uri: str) -> McpOAuthClient:
        raise McpOAuthRegistrationError("refused")

    monkeypatch.setattr(_mcp_oauth, "register_client", refuse)
    with pytest.raises(McpConnectionSetupError, match="OAuth client ID"):
        await service.start_connection(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )

    wire.metadata = McpOAuthMetadata(authorization_endpoint=f"{ISSUER}/authorize", token_endpoint=f"{ISSUER}/token")
    with pytest.raises(McpConnectionSetupError) as unpublished:
        await service.start_connection(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
    # It says what happened, and where a manager acts on it.
    assert "does not let Otari register itself" in str(unpublished.value)
    assert "open Settings" in str(unpublished.value)
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None


async def test_an_organization_server_that_registers_no_client_sends_members_to_the_organization(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    """A workspace cannot change its organization's server, so the refusal names who can."""
    world = await _world(async_db, config)
    row = await _row(async_db, world.server.id)
    row.workspace_id = None
    await async_db.commit()

    wire.metadata = McpOAuthMetadata(authorization_endpoint=f"{ISSUER}/authorize", token_endpoint=f"{ISSUER}/token")
    with pytest.raises(McpConnectionSetupError) as unpublished:
        await _service(async_db, config).start_connection(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
    assert "An organization owner or admin must add an OAuth client ID" in str(unpublished.value)
    assert "Organization > MCP servers" in str(unpublished.value)


def _refusing_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """An authorization server that publishes a registration endpoint and then refuses every registration."""

    async def refuse(registration_endpoint: str, redirect_uri: str) -> McpOAuthClient:
        raise McpOAuthRegistrationError("refused", status_code=403, error_code="access_denied")

    monkeypatch.setattr(_mcp_oauth, "register_client", refuse)


async def test_a_refused_registration_says_it_was_refused_and_not_that_the_server_registers_nobody(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Railway: its metadata publishes a registration endpoint that answers 403 access_denied to every client."""
    world = await _world(async_db, config, url="https://93.184.216.34/")
    _refusing_registration(monkeypatch)
    # Where the authorization server could not read a document from: the tester's own machine.
    monkeypatch.setattr(config, "public_base_url", "http://localhost:8000")
    wire.metadata = dataclasses.replace(wire.metadata, takes_client_metadata=True)

    with pytest.raises(McpConnectionSetupError) as refused:
        await _service(async_db, config).start_connection(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )

    message = str(refused.value)
    assert "refused to register Otari as a client (HTTP 403, access_denied)" in message
    assert "public https address" in message
    assert "open Settings" in message
    assert "does not register clients on its own" not in message
    assert (await _row(async_db, world.server.id)).oauth_client is None


async def test_a_server_that_reads_client_metadata_gets_otaris_own_document_as_the_client(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)
    _refusing_registration(monkeypatch)
    wire.metadata = dataclasses.replace(wire.metadata, takes_client_metadata=True)
    document_url = f"{ORIGIN}{API_ROOT}/mcp-connections/client-metadata"

    started = await _service(async_db, config).start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )

    assert parse_qs(urlsplit(started.authorization_url).query)["client_id"] == [document_url]
    stored = stored_oauth_client(await _row(async_db, world.server.id))
    assert stored is not None
    assert (stored.client_id, stored.dynamic, stored.encrypted_secret, stored.auth_method) == (
        document_url,
        True,
        None,
        "none",
    )
    assert client_metadata(config) == {
        "client_id": document_url,
        "client_name": "Otari",
        "redirect_uris": [CALLBACK],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }


@pytest.mark.parametrize(
    "base",
    ["http://otari.example.com", "https://localhost", "https://otari.localhost", "https://10.0.0.5", "https://gateway"],
)
async def test_a_deployment_an_authorization_server_cannot_read_offers_no_client_document(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch, base: str
) -> None:
    monkeypatch.setattr(config, "public_base_url", base)
    assert client_metadata(config) is None


async def test_a_registered_client_that_expired_or_is_refused_is_registered_again(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    assert wire.registrations == [CALLBACK]

    # Its secret's stated expiry has passed.
    row = await _row(async_db, world.server.id)
    row.oauth_client = {**(row.oauth_client or {}), "secret_expires_at": 1}
    await async_db.commit()
    await _sign_in(async_db, config, world, world.owner)
    assert len(wire.registrations) == 2

    # The authorization server no longer knows it.
    async def refuse(*args: object, **kwargs: object) -> McpOAuthTokens:
        raise McpOAuthTokenError("refused", status_code=401, error_code="invalid_client")

    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_mcp_oauth, "exchange_code", refuse)
        with pytest.raises(McpConnectionUpstreamError):
            await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="c")
    assert (await _row(async_db, world.server.id)).oauth_client is None
    await _sign_in(async_db, config, world, world.owner)
    assert len(wire.registrations) == 3


async def test_a_managers_own_client_is_kept_when_the_authorization_server_refuses_it(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client")
    service = _service(async_db, config)

    async def refuse(*args: object, **kwargs: object) -> McpOAuthTokens:
        raise McpOAuthTokenError("refused", status_code=401, error_code="invalid_client")

    monkeypatch.setattr(_mcp_oauth, "exchange_code", refuse)
    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    with pytest.raises(McpConnectionUpstreamError):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="c")

    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.client_id == "my-client"


async def test_a_sign_in_is_not_stored_against_a_server_edited_while_it_was_in_flight(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manager moves the server to another URL while a member's sign-in is discovering or exchanging."""
    world = await _world(async_db, config, oauth_client_id="my-client")
    service = _service(async_db, config)
    engine = create_async_engine(_to_async_url(postgres_url))

    async def edit_meanwhile(url: str) -> None:
        async with async_sessionmaker(engine, expire_on_commit=False)() as other:
            await _service(other, config).update_server(
                user=world.owner,
                workspace_id=world.workspace.id,
                server_id=world.server.id,
                request=WorkspaceMcpServerUpdate(url=url),
            )

    async def discover_then_edit(server_url: str) -> McpOAuthMetadata:
        await edit_meanwhile(OTHER_PUBLIC_URL)
        return wire.metadata

    async def exchange_then_edit(*args: object, **kwargs: object) -> McpOAuthTokens:
        await edit_meanwhile(PUBLIC_URL)
        return wire.issue

    try:
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_mcp_oauth, "discover", discover_then_edit)
            with pytest.raises(McpConnectionFlowError, match="changed"):
                await service.start_connection(
                    user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
                )
        assert (await async_db.execute(select(McpOAuthFlow))).first() is None
        # The refusal rolled this session back, which expires what it had loaded.
        for loaded in (world.owner, world.member, world.workspace):
            await async_db.refresh(loaded)

        started = await service.start_connection(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
        monkeypatch.setattr(_mcp_oauth, "exchange_code", exchange_then_edit)
        with pytest.raises(McpConnectionFlowError, match="changed"):
            await service.complete_connection(user=world.member, state=_state(started.authorization_url), code="code")
    finally:
        await engine.dispose()

    assert (await async_db.execute(select(McpUserConnection))).first() is None


async def test_a_sign_in_whose_verifier_can_no_longer_be_read_is_refused_cleanly(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OTARI_SECRET_KEY changed between starting and finishing: a refusal, with nothing sent to the server."""
    world = await _world(async_db, config)
    started = await _service(async_db, config).start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    with pytest.raises(McpConnectionFlowError, match="no longer be finished"):
        await _connections(async_db, config).complete(
            state=_state(started.authorization_url), code="c", identity_id=world.owner.id
        )

    assert wire.exchanges == []
    outcome = await _connections(async_db, config).receive_callback(state="never", code="c", error=None)
    assert outcome.error == "unknown_state"


async def test_a_state_finishes_one_sign_in_only(async_db: AsyncSession, config: GatewayConfig, wire: _Wire) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    state = _state(started.authorization_url)

    await service.complete_connection(user=world.owner, state=state, code="code")
    with pytest.raises(McpConnectionFlowError, match="unknown or was already finished"):
        await service.complete_connection(user=world.owner, state=state, code="code")
    with pytest.raises(McpConnectionFlowError):
        await service.complete_connection(user=world.owner, state="never-issued", code="code")

    assert len(wire.exchanges) == 1


async def test_a_sign_in_finishes_only_for_the_person_who_started_it(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    state = _state(started.authorization_url)

    with pytest.raises(McpConnectionFlowError, match="another person"):
        await service.complete_connection(user=world.owner, state=state, code="code")
    with pytest.raises(McpConnectionFlowError, match="unknown or was already finished"):
        await service.complete_connection(user=world.member, state=state, code="code")

    # With no session at all, as the bare callback has: the state alone finishes nothing a session started.
    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    with pytest.raises(McpConnectionFlowError, match="another person"):
        await _connections(async_db, config).complete(state=_state(started.authorization_url), code="code")

    assert wire.exchanges == []
    assert await _connection(async_db, world.server.id, str(world.owner.id)) is None
    assert await _connection(async_db, world.server.id, str(world.member.id)) is None


async def test_an_expired_or_refused_sign_in_connects_nothing(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    await async_db.execute(update(McpOAuthFlow).values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
    await async_db.commit()

    with pytest.raises(McpConnectionFlowError, match="too long"):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")

    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    with pytest.raises(McpConnectionUpstreamError):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="refused")

    assert await _connection(async_db, world.server.id, str(world.owner.id)) is None


async def test_a_request_plane_user_whose_id_is_a_uuid_but_no_dashboard_account_connects(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """``create_user`` takes any id. A UUID-shaped one with no account behind it belongs to no workspace."""
    world = await _world(async_db, config)
    user_id = str(uuid.uuid4())
    async_db.add(BillingUser(user_id=user_id))
    await async_db.commit()
    connections = _connections(async_db, config)

    url = await connections.start(server_id=world.server.id, user_id=user_id, browser_token=BROWSER)
    await connections.complete(state=_state(url), code="code")

    assert await _connection(async_db, world.server.id, user_id) is not None


async def test_a_sign_in_started_outside_a_session_is_bound_to_a_browser_instead(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """The entry point a sign-in link starts through: a user, a server, and the browser that confirmed it."""
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    with pytest.raises(McpConnectionSetupError, match="only one"):
        await connections.start(server_id=world.server.id, user_id="alice")

    url = await connections.start(
        server_id=world.server.id, user_id="alice", return_to="/playground", browser_token=BROWSER
    )
    landing = await connections.landing(_state(url))
    done = await connections.complete(state=_state(url), code="code")

    assert (landing.known, landing.needs_dashboard) == (True, False)
    assert done.return_to == "/playground"
    assert await _connection(async_db, world.server.id, "alice") is not None
    assert (await connections.landing("never-issued")).known is False
    with pytest.raises(McpConnectionSetupError, match="default"):
        await connections.start(server_id=world.server.id, user_id="default")


@pytest.mark.parametrize(
    "return_to", ["https://evil.example/", "//evil.example/", "tools", "/\\evil.example", "/a\nb", "/" + "a" * 2048]
)
async def test_a_return_link_outside_the_dashboard_is_refused(return_to: str) -> None:
    with pytest.raises(McpConnectionSetupError):
        checked_return_to(return_to)


async def test_a_dashboard_path_is_kept_as_the_return_link() -> None:
    assert checked_return_to("/mcp-servers/1?tab=access") == "/mcp-servers/1?tab=access"
    assert checked_return_to(None) is None
    assert checked_return_to("") is None


async def test_only_a_member_who_sees_the_workspace_may_sign_in(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    other = await OrganizationRepository(async_db).create_organization(
        name="Other", slug="other", created_by_user_id=None
    )
    outsider = await _member(async_db, other, role="owner", name="Outsider")
    service = _service(async_db, config)

    with pytest.raises(Exception) as raised:  # noqa: PT011
        await service.start_connection(
            user=outsider, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )
    assert getattr(raised.value, "status_code", None) == 404
    with pytest.raises(NotAuthorizedError):
        await service.server_connections(user=world.member, workspace_id=world.workspace.id, server_id=world.server.id)
    with pytest.raises(NotAuthorizedError):
        await service.remove_connection(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, user_id=str(world.owner.id)
        )


# --------------------------------------------------------------------------- #
# What a request carries
# --------------------------------------------------------------------------- #


def _access(user_id: str | None) -> McpAccess:
    return McpAccess(user_id=user_id)


async def test_a_request_carries_its_users_own_token(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db)

    [resolved] = await servers.resolve_many(world.workspace.id, [world.server.id], _access(str(world.member.id)))
    one = await servers.resolve_one(world.workspace.id, world.server.id, _access(str(world.member.id)))

    assert resolved.authorization_token == "access-1"
    assert one is not None and one.authorization_token == "access-1"


async def test_a_user_who_has_not_signed_in_gets_a_result_of_its_own_naming_the_server(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db)
    owner_id = str(world.owner.id)

    with pytest.raises(McpSignInRequiredError) as many:
        await servers.resolve_many(world.workspace.id, [world.server.id], _access(owner_id))
    with pytest.raises(McpSignInRequiredError) as one:
        await servers.resolve_one(world.workspace.id, world.server.id, _access(owner_id))

    for raised in (many.value, one.value):
        assert (raised.mcp_server_id, raised.name, raised.user_id) == (world.server.id, "drive", owner_id)
        assert raised.error_code == "mcp_sign_in_required"
        assert raised.status_code == 403
        assert "drive" in raised.message
    listed = await servers.list_reachable(world.workspace.id, _access(owner_id))
    assert [(server.id, server.sign_in_required) for server in listed] == [(world.server.id, True)]
    listed = await servers.list_reachable(world.workspace.id, _access(str(world.member.id)))
    assert [(server.id, server.sign_in_required) for server in listed] == [(world.server.id, False)]


async def test_a_key_with_no_user_cannot_use_a_per_user_server(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db)

    for access in (_access(None), McpAccess(unrestricted=True)):
        with pytest.raises(WorkspaceMcpServerNotFoundError):
            await servers.resolve_many(world.workspace.id, [world.server.id], access)
        assert await servers.resolve_one(world.workspace.id, world.server.id, access) is None
        assert await servers.list_reachable(world.workspace.id, access) == []


async def test_a_caller_with_no_access_is_told_the_server_does_not_exist_signed_in_or_not(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config, everyone_tools=[])
    servers = WorkspaceMcpServers(async_db)

    for user in (world.owner, world.member):
        with pytest.raises(WorkspaceMcpServerNotFoundError) as raised:
            await servers.resolve_many(world.workspace.id, [world.server.id], _access(str(user.id)))
        assert not isinstance(raised.value, McpSignInRequiredError)
        with pytest.raises(WorkspaceMcpServerNotFoundError):
            await servers.resolve_one(world.workspace.id, world.server.id, _access(str(user.id)))
        assert await servers.list_reachable(world.workspace.id, _access(str(user.id))) == []


async def test_a_shared_server_is_untouched_by_who_is_calling(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, credential_mode="shared", authorization_token="shared-token")
    servers = WorkspaceMcpServers(async_db)

    for access in (_access(None), _access("anyone"), McpAccess(unrestricted=True)):
        [resolved] = await servers.resolve_many(world.workspace.id, [world.server.id], access)
        assert resolved.authorization_token == "shared-token"
        [listed] = await servers.list_reachable(world.workspace.id, access)
        assert listed.sign_in_required is False


# --------------------------------------------------------------------------- #
# Renewal
# --------------------------------------------------------------------------- #


async def test_an_expiring_token_is_renewed_and_the_rotated_refresh_token_kept(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    servers = WorkspaceMcpServers(async_db, tokens)
    before = await servers.resolve_one(world.workspace.id, world.server.id, _access(user_id))

    assert await tokens.token_for(row, user_id) == "access-1"
    assert wire.refreshes == [], "a token well inside its lifetime is used as it is"

    await _expire(async_db, world.server.id, ago=timedelta(minutes=-2))
    assert await tokens.token_for(row, user_id) == "renewed-1"

    assert wire.refreshes == [(McpOAuthClient("dynamic-1", "dynamic-secret", AUTH_METHOD_POST), "refresh-1")]
    connection = await _connection(async_db, world.server.id, user_id)
    assert connection is not None and connection.encrypted_refresh_token is not None
    assert decrypt_secret(connection.encrypted_access_token) == "renewed-1"
    assert decrypt_secret(connection.encrypted_refresh_token) == "rotated-1"
    assert connection.expires_at is not None and connection.expires_at > datetime.now(UTC) + timedelta(minutes=50)
    after = await servers.resolve_one(world.workspace.id, world.server.id, _access(user_id))
    assert before is not None and after is not None
    assert after.authorization_token == "renewed-1"
    assert after.revision == before.revision, "a renewal is not a change to the server's configuration"


async def test_a_short_lived_token_is_not_renewed_on_every_request(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A five-minute token is inside a fixed five-minute margin from the moment it is issued."""
    world = await _world(async_db, config)
    wire.issue = McpOAuthTokens(access_token="short", refresh_token="refresh-1", expires_in=300)
    await _sign_in(async_db, config, world, world.member)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)

    assert await tokens.token_for(row, user_id) == "short"
    assert await tokens.token_for(row, user_id) == "short"
    assert wire.refreshes == []

    # In its last quarter it is renewed.
    await _expire(async_db, world.server.id, ago=timedelta(seconds=-60), issued_ago=timedelta(seconds=240))
    assert await tokens.token_for(row, user_id) == "renewed-1"


async def test_a_request_hands_its_connection_back_before_waiting_on_a_renewal(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    order: list[str] = []

    async def release() -> None:
        order.append("released")
        await async_db.commit()

    async def refresh(*args: object, **kwargs: object) -> McpOAuthTokens:
        order.append("refreshed")
        assert not async_db.in_transaction(), "the request's connection is back in the pool"
        return McpOAuthTokens(access_token="renewed", refresh_token="rotated", expires_in=3600)

    wire.refresh = refresh  # type: ignore[method-assign]
    releasing = McpUserTokens(McpUserConnectionRepository(async_db), unit_of_work=tokens._unit_of_work, release=release)

    assert await releasing.token_for(row, user_id) == "access-1"
    assert order == [], "a token that needs no renewal costs the request nothing"

    await _expire(async_db, world.server.id)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_mcp_oauth, "refresh", refresh)
        assert await releasing.token_for(row, user_id) == "renewed"
    assert order == ["released", "refreshed"]


async def test_a_renewal_that_hangs_is_given_up_on(
    async_db: AsyncSession,
    config: GatewayConfig,
    wire: _Wire,
    tokens: McpUserTokens,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    wire.refresh_gate = asyncio.Event()
    monkeypatch.setattr(_mcp_connections, "RENEWAL_DEADLINE_SECONDS", 0.05)

    with pytest.raises(McpConnectionUnavailableError):
        await tokens.token_for(await _row(async_db, world.server.id), str(world.member.id))

    assert await _connection(async_db, world.server.id, str(world.member.id)) is not None


async def test_a_token_that_expires_while_its_renewal_fails_is_not_handed_out(
    async_db: AsyncSession,
    config: GatewayConfig,
    wire: _Wire,
    tokens: McpUserTokens,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its expiry is read after the renewal, which can take as long as its deadline."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id, ago=-timedelta(milliseconds=300))
    wire.refresh_gate = asyncio.Event()
    monkeypatch.setattr(_mcp_connections, "RENEWAL_DEADLINE_SECONDS", 0.6)

    with pytest.raises(McpConnectionUnavailableError):
        await tokens.token_for(await _row(async_db, world.server.id), str(world.member.id))

    assert len(wire.refreshes) == 1


async def test_concurrent_requests_spend_a_refresh_token_once(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens, postgres_url: str
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    wire.refresh_gate = asyncio.Event()
    # A second reader on a session of its own, as a second request has.
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as other_session:
            other = McpUserTokens(McpUserConnectionRepository(other_session), unit_of_work=tokens._unit_of_work)
            first = asyncio.create_task(tokens.token_for(row, user_id))
            second = asyncio.create_task(other.token_for(row, user_id))
            while not wire.refreshes:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            wire.refresh_gate.set()
            results = await asyncio.gather(first, second)
    finally:
        await engine.dispose()

    assert list(results) == ["renewed-1", "renewed-1"]
    assert len(wire.refreshes) == 1


async def test_a_dead_grant_ends_the_connection_and_asks_for_a_new_sign_in(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    wire.refresh_error = McpOAuthTokenError("refused", status_code=400, error_code="invalid_grant")

    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(await _row(async_db, world.server.id), user_id)

    assert await _connection(async_db, world.server.id, user_id) is None
    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(await _row(async_db, world.server.id), user_id)
    assert len(wire.refreshes) == 1, "a connection that is gone is not renewed again"


async def test_a_refused_client_of_a_managers_keeps_every_connection_until_it_is_fixed(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A manager who saves a wrong client secret has a setting to fix, and nobody signs in again for it."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="right")
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    wire.refresh_error = McpOAuthTokenError("refused", status_code=401, error_code="invalid_client")

    with pytest.raises(McpConnectionUnavailableError):
        await tokens.token_for(await _row(async_db, world.server.id), user_id)

    assert await _connection(async_db, world.server.id, user_id) is not None
    wire.refresh_error = None
    assert await tokens.token_for(await _row(async_db, world.server.id), user_id) == "renewed-2"


async def test_a_refused_client_otari_registered_ends_its_grants_and_is_registered_again(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    wire.refresh_error = McpOAuthTokenError("refused", status_code=401, error_code="invalid_client")

    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(await _row(async_db, world.server.id), user_id)

    assert await _connection(async_db, world.server.id, user_id) is None
    assert (await _row(async_db, world.server.id)).oauth_client is None
    await _sign_in(async_db, config, world, world.member)
    assert len(wire.registrations) == 2


async def test_a_refused_client_is_dropped_only_after_the_connection_lock_is_released(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens, postgres_url: str
) -> None:
    """A disconnection locks the server row, then the connection; the renewal must not hold them the other way round."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    await async_db.commit()
    wire.refresh_error = McpOAuthTokenError("refused", status_code=401, error_code="invalid_client")
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        async with AsyncSession(engine) as holder, AsyncSession(engine) as prober:
            # Holds the server row, as a disconnection does before it locks the connection.
            await holder.execute(select(WorkspaceMcpServer.id).where(WorkspaceMcpServer.id == row.id).with_for_update())
            renewal = asyncio.create_task(tokens.token_for(row, user_id))
            await prober.execute(text("SET lock_timeout = '2s'"))
            for _ in range(100):
                # Before the fix, this waits on the connection row the renewal holds and times out.
                held = (
                    await prober.execute(
                        select(McpUserConnection.id)
                        .where(McpUserConnection.server_id == row.id, McpUserConnection.user_id == user_id)
                        .with_for_update()
                    )
                ).first()
                await prober.rollback()
                if held is None:
                    break
                await asyncio.sleep(0.05)
            assert held is None, "the connection's removal committed while the server row was held"
            assert not renewal.done(), "the client is dropped under the server row's lock, after the connection's"
            await holder.rollback()
            with pytest.raises(McpSignInRequiredError):
                await renewal
    finally:
        await engine.dispose()

    assert (await _row(async_db, world.server.id)).oauth_client is None


async def test_a_renewal_that_fails_for_now_keeps_the_connection(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    wire.refresh_error = McpOAuthTokenError("unavailable", status_code=503)

    await _expire(async_db, world.server.id, ago=timedelta(minutes=-2))
    assert await tokens.token_for(row, user_id) == "access-1", "still inside its lifetime, so it is used"

    await _expire(async_db, world.server.id)
    with pytest.raises(McpConnectionUnavailableError):
        await tokens.token_for(row, user_id)

    assert await _connection(async_db, world.server.id, user_id) is not None
    wire.refresh_error = None
    assert await tokens.token_for(row, user_id) == "renewed-3"


async def test_an_expired_token_with_no_refresh_token_asks_for_a_new_sign_in(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    wire.issue = McpOAuthTokens(access_token="access-only", refresh_token=None, expires_in=None)
    await _sign_in(async_db, config, world, world.member)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)

    assert await tokens.token_for(row, user_id) == "access-only", "no stated lifetime: used until refused"
    await _expire(async_db, world.server.id)
    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(row, user_id)

    assert wire.refreshes == []
    assert await _connection(async_db, world.server.id, user_id) is None


# --------------------------------------------------------------------------- #
# Ending a connection
# --------------------------------------------------------------------------- #


async def test_a_user_disconnects_and_the_tokens_are_revoked(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)
    service = _service(async_db, config)

    await service.disconnect(user=world.member, workspace_id=world.workspace.id, server_id=world.server.id)

    assert wire.revoked == ["refresh-1"]
    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    assert await _connection(async_db, world.server.id, str(world.owner.id)) is not None
    with pytest.raises(McpConnectionNotFoundError):
        await service.disconnect(user=world.member, workspace_id=world.workspace.id, server_id=world.server.id)


async def test_a_manager_sees_who_is_connected_and_removes_one(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    async_db.add(BillingUser(user_id="service-user"))
    await async_db.commit()
    connections = _connections(async_db, config)
    url = await connections.start(server_id=world.server.id, user_id="service-user", browser_token=BROWSER)
    await connections.complete(state=_state(url), code="code")
    service = _service(async_db, config)

    listed = await service.server_connections(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
    )
    assert [(entry.user_id, entry.full_name) for entry in listed.data] == [
        (str(world.member.id), "Member"),
        ("service-user", None),
    ]
    assert listed.count == 2
    page = await service.server_connections(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, skip=1, limit=1
    )
    assert ([entry.user_id for entry in page.data], page.count) == (["service-user"], 2)

    await service.remove_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, user_id=str(world.member.id)
    )

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    assert await _connection(async_db, world.server.id, "service-user") is not None
    assert wire.revoked == ["refresh-1"]


async def test_deleting_the_server_ends_every_connection(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    service = _service(async_db, config)
    await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )

    await service.delete_server(user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id)

    assert (await async_db.execute(select(McpUserConnection))).first() is None
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None


async def test_deleting_a_user_ends_their_connections_and_pending_sign_ins(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)
    service = _service(async_db, config)
    await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )

    await revoke_user_mcp_grants(async_db, str(world.member.id))
    await _connections(async_db, config).end_for_deleted_user(str(world.member.id))

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    assert await _connection(async_db, world.server.id, str(world.owner.id)) is not None
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None


async def test_leaving_the_workspace_ends_a_members_connections_to_its_servers(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)
    await _service(async_db, config).start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    uow = UnitOfWork(async_db)

    async with uow:
        await McpGrantMembershipListener(uow, _reach(uow)).member_lost_workspaces(world.member.id, [world.workspace.id])

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    assert await _connection(async_db, world.server.id, str(world.owner.id)) is not None
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None


@pytest.mark.parametrize(
    "change",
    [
        WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL),
        WorkspaceMcpServerUpdate(credential_mode=McpCredentialMode.SHARED),
        WorkspaceMcpServerUpdate(oauth_client_id="another-client"),
    ],
    ids=["url", "mode", "client"],
)
async def test_a_change_the_tokens_do_not_fit_ends_every_connection(
    async_db: AsyncSession, config: GatewayConfig, change: WorkspaceMcpServerUpdate
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    service = _service(async_db, config)

    await service.update_server(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, request=change
    )

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is None or not client.dynamic, "the client Otari registered went with the tokens"


async def test_a_change_that_leaves_the_tokens_valid_keeps_the_connections(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="old-secret")
    await _sign_in(async_db, config, world, world.member)
    service = _service(async_db, config)

    for change in (
        WorkspaceMcpServerUpdate(name="renamed", enabled=False),
        WorkspaceMcpServerUpdate(oauth_client_secret="new-secret"),
        WorkspaceMcpServerUpdate(oauth_client_id="my-client"),
    ):
        await service.update_server(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, request=change
        )

    assert await _connection(async_db, world.server.id, str(world.member.id)) is not None
    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.encrypted_secret is not None
    assert (client.client_id, decrypt_secret(client.encrypted_secret)) == ("my-client", "new-secret")


async def test_moving_a_shared_server_to_per_user_drops_its_shared_token(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config, credential_mode="shared", authorization_token="shared-token")
    service = _service(async_db, config)
    workspace_id, owner_id = world.workspace.id, str(world.owner.id)

    with pytest.raises(McpConnectionSetupError, match="takes no authorization_token"):
        await service.update_server(
            user=world.owner,
            workspace_id=workspace_id,
            server_id=world.server.id,
            request=WorkspaceMcpServerUpdate(credential_mode=McpCredentialMode.PER_USER, authorization_token="another"),
        )
    updated = await service.update_server(
        user=world.owner,
        workspace_id=workspace_id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(credential_mode=McpCredentialMode.PER_USER),
    )

    assert (updated.credential_mode, updated.has_token) == ("per_user", False)
    assert (await _row(async_db, world.server.id)).encrypted_token is None
    with pytest.raises(McpSignInRequiredError):
        await WorkspaceMcpServers(async_db).resolve_many(workspace_id, [world.server.id], _access(owner_id))


async def test_a_connection_whose_client_the_server_no_longer_holds_cannot_be_renewed(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A client change ends connections, and one that survived it is still not renewed with another client."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    row = await _row(async_db, world.server.id)
    row.oauth_client = {"client_id": "another", "encrypted_secret": encrypt_secret("s"), "dynamic": False}
    await async_db.commit()

    with pytest.raises(McpSignInRequiredError):
        await tokens.token_for(row, str(world.member.id))

    assert wire.refreshes == []


# --------------------------------------------------------------------------- #
# Closing the gaps an independent review found
# --------------------------------------------------------------------------- #


async def _drain_revocations() -> None:
    """Wait for the revocations a removal sent in the background."""
    while _mcp_connections._revocation_tasks:
        await asyncio.gather(*list(_mcp_connections._revocation_tasks))


async def test_a_sign_in_finishing_after_the_member_left_connects_nothing(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    member_id = str(world.member.id)
    await async_db.execute(
        delete(WorkspaceMember).where(
            col(WorkspaceMember.workspace_id) == world.workspace.id, col(WorkspaceMember.user_id) == world.member.id
        )
    )
    await async_db.commit()

    with pytest.raises(McpConnectionFlowError, match="no longer have access"):
        await service.complete_connection(user=world.member, state=_state(started.authorization_url), code="code")

    assert await _connection(async_db, world.server.id, member_id) is None


async def test_a_sign_in_finishing_after_the_user_was_deleted_connects_nothing(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    owner_id = str(world.owner.id)
    await async_db.execute(
        update(BillingUser).where(BillingUser.user_id == owner_id).values(deleted_at=datetime.now(UTC))
    )
    await async_db.commit()

    with pytest.raises(McpConnectionFlowError, match="no longer have access"):
        await service.complete_connection(user=world.owner, state=_state(started.authorization_url), code="code")

    assert await _connection(async_db, world.server.id, owner_id) is None


async def test_an_organization_manager_outside_the_workspace_may_still_connect(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """An organization owner reaches every workspace without a row in it, as the Playground lets them."""
    world = await _world(async_db, config)
    await async_db.execute(
        delete(WorkspaceMember).where(
            col(WorkspaceMember.workspace_id) == world.workspace.id, col(WorkspaceMember.user_id) == world.owner.id
        )
    )
    await async_db.commit()

    await _sign_in(async_db, config, world, world.owner)

    assert await _connection(async_db, world.server.id, str(world.owner.id)) is not None


@pytest.mark.parametrize(
    ("sends_iss", "iss", "connects"),
    [
        (True, ISSUER, True),
        (True, ISSUER + "/", False),
        (True, None, False),
        (True, "https://93.184.216.99", False),
        (False, None, True),
        (False, "https://93.184.216.99", False),
    ],
)
async def test_a_callback_naming_another_issuer_is_refused(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, sends_iss: bool, iss: str | None, connects: bool
) -> None:
    """RFC 9207: one redirect URI serves every server, so the answer's own issuer tells them apart."""
    wire.metadata = McpOAuthMetadata(
        authorization_endpoint=f"{ISSUER}/authorize",
        token_endpoint=f"{ISSUER}/token",
        registration_endpoint=f"{ISSUER}/register",
        issuer=ISSUER,
        sends_iss=sends_iss,
    )
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    state = _state(started.authorization_url)

    if connects:
        await service.complete_connection(user=world.member, state=state, code="code", iss=iss)
    else:
        with pytest.raises(McpConnectionFlowError, match="did not come from"):
            await service.complete_connection(user=world.member, state=state, code="code", iss=iss)
        assert wire.exchanges == [], "no code is spent on an answer from the wrong server"

    assert (await _connection(async_db, world.server.id, str(world.member.id)) is not None) is connects


async def test_the_callback_passes_iss_on_to_the_dashboard(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config)
    started = await _service(async_db, config).start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    state = _state(started.authorization_url)

    outcome = await _connections(async_db, config).receive_callback(state=state, code="c", error=None, iss=ISSUER)

    assert outcome.query() == {"state": state, "code": "c", "iss": ISSUER}


@pytest.mark.parametrize(
    ("url", "kept"),
    [
        (OTHER_PUBLIC_URL, False),
        # A new path on the same host can be another tenant's on a host that routes by path, and a sign-in
        # through it goes wherever that path's metadata names.
        ("https://93.184.216.34/other-path", False),
        ("https://93.184.216.34:443/mcp", False),
        ("https://93.184.216.34:8443/mcp", False),
        (PUBLIC_URL, True),
    ],
    ids=["other-origin", "same-origin", "default-port-written-out", "other-port", "unchanged"],
)
async def test_a_managers_client_does_not_follow_the_server_to_another_url(
    async_db: AsyncSession, config: GatewayConfig, url: str, kept: bool
) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")
    service = _service(async_db, config)

    updated = await service.update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=url),
    )

    assert (updated.oauth_client_id == "my-client") is kept
    assert (stored_oauth_client(await _row(async_db, world.server.id)) is not None) is kept


@pytest.mark.parametrize(
    "url",
    [OTHER_PUBLIC_URL, "https://93.184.216.34/other-path"],
    ids=["other-origin", "same-origin"],
)
async def test_a_managers_client_with_no_secret_follows_the_server_to_another_url(
    async_db: AsyncSession, config: GatewayConfig, url: str
) -> None:
    """A public client has no secret to send anywhere, so a move keeps it, as the dashboard leaves it unsent.

    It still forgets the authorization server it was pinned to: its next sign-in approves what the new
    URL's metadata names.
    """
    world = await _world(async_db, config, oauth_client_id="public-client")
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(oauth_client_issuer="https://93.184.216.38", oauth_client_token_endpoint="https://93.184.216.38/t")
    )
    await async_db.commit()

    updated = await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=url),
    )

    assert (updated.oauth_client_id, updated.has_oauth_client_secret) == ("public-client", False)
    row = await _row(async_db, world.server.id)
    client = stored_oauth_client(row)
    assert client is not None and (client.client_id, client.encrypted_secret) == ("public-client", None)
    assert (row.oauth_client_issuer, row.oauth_client_token_endpoint) == (None, None)


async def test_a_client_otari_registered_does_not_follow_the_server_to_another_url(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """Registered with the old URL's authorization server, it is no client of the new one's."""
    world = await _world(async_db, config)
    await async_db.execute(
        update(WorkspaceMcpServer)
        .where(col(WorkspaceMcpServer.id) == world.server.id)
        .values(oauth_client={"client_id": "registered", "dynamic": True, "redirect_uri": "https://otari.example/cb"})
    )
    await async_db.commit()

    await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url="https://93.184.216.34/other-path"),
    )

    assert stored_oauth_client(await _row(async_db, world.server.id)) is None


async def test_a_new_host_with_a_new_client_keeps_the_new_client(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="my-secret")

    updated = await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL, oauth_client_id="their-client"),
    )

    assert (updated.oauth_client_id, updated.has_oauth_client_secret) == ("their-client", False)


async def test_deleting_a_server_revokes_its_connections_upstream(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)

    await _service(async_db, config).delete_server(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
    )
    await _drain_revocations()

    assert wire.revoked == ["refresh-1", "refresh-1"]


async def test_changing_the_url_revokes_the_connections_it_ends(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL),
    )
    await _drain_revocations()

    assert wire.revoked == ["refresh-1"]


async def test_deleting_a_user_revokes_their_connections_once_committed(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    await _connections(async_db, config).end_for_deleted_user(str(world.member.id))
    await _drain_revocations()

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None
    assert wire.revoked == ["refresh-1"]


async def test_a_failed_revocation_fails_nothing(async_db: AsyncSession, config: GatewayConfig, wire: _Wire) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    async def refuse(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("the authorization server fell over")

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_mcp_oauth, "revoke", refuse)
        await _service(async_db, config).delete_server(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
        )
        await _drain_revocations()

    assert (await async_db.execute(select(McpUserConnection))).first() is None


async def test_a_refused_token_is_renewed_whatever_its_recorded_expiry(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A token with no stated lifetime, or revoked early, is only found out by the server refusing it."""
    wire.issue = McpOAuthTokens(access_token="access-1", refresh_token="refresh-1", expires_in=None)
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    row = await _row(async_db, world.server.id)

    assert await tokens.renew_rejected(row, str(world.member.id), "access-1") == "renewed-1"
    # A second caller refused the same old token uses the one already renewed, and sends nothing.
    assert await tokens.renew_rejected(row, str(world.member.id), "access-1") == "renewed-1"
    assert len(wire.refreshes) == 1


async def test_a_refused_token_with_nothing_to_renew_with_ends_the_connection(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    wire.issue = McpOAuthTokens(access_token="access-only", refresh_token=None, expires_in=None)
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    with pytest.raises(McpSignInRequiredError):
        await tokens.renew_rejected(await _row(async_db, world.server.id), str(world.member.id), "access-only")

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None


async def test_a_refused_token_whose_grant_ended_ends_the_connection(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    wire.refresh_error = McpOAuthTokenError("refused", status_code=400, error_code="invalid_grant")

    with pytest.raises(McpSignInRequiredError):
        await tokens.renew_rejected(await _row(async_db, world.server.id), str(world.member.id), "access-1")

    assert await _connection(async_db, world.server.id, str(world.member.id)) is None


async def test_a_request_that_goes_away_while_queued_for_the_renewal_sends_no_exchange(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """During an authorization server outage, nothing is stored, so a queued renewal would send its own exchange."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)
    wire.refresh_gate = asyncio.Event()
    wire.refresh_error = McpOAuthTokenError("unavailable", status_code=503)

    holding = asyncio.create_task(tokens.token_for(row, user_id))
    while not wire.refreshes:
        await asyncio.sleep(0.01)
    queued = asyncio.create_task(tokens.token_for(row, user_id))
    await asyncio.sleep(0.05)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    wire.refresh_gate.set()
    with pytest.raises(McpConnectionUnavailableError):
        await holding
    await asyncio.sleep(0.05)

    assert len(wire.refreshes) == 1, "the request that left while queued sent no exchange"
    wire.refresh_error = None
    assert await tokens.token_for(row, user_id) == "renewed-2", "the holder released the lock"


async def test_a_renewal_is_stored_even_when_the_request_waiting_on_it_goes_away(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """The authorization server rotated the refresh token, so only storing its answer keeps the grant."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    wire.refresh_gate = asyncio.Event()

    waiting = asyncio.create_task(tokens.token_for(await _row(async_db, world.server.id), user_id))
    while not wire.refreshes:
        await asyncio.sleep(0.01)
    waiting.cancel()
    wire.refresh_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    for _ in range(100):
        connection = await _connection(async_db, world.server.id, user_id)
        await async_db.commit()
        if connection is not None and connection.encrypted_refresh_token is not None:
            if decrypt_secret(connection.encrypted_refresh_token) == "rotated-1":
                break
        await asyncio.sleep(0.02)

    assert connection is not None and connection.encrypted_refresh_token is not None
    assert decrypt_secret(connection.encrypted_refresh_token) == "rotated-1"


async def test_a_server_whose_sign_in_cannot_work_says_so_when_saved(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No S256 PKCE: the manager sees it on the server, not the first user who tries to connect."""

    async def no_pkce(server_url: str) -> McpOAuthMetadata:
        raise McpOAuthPkceUnsupportedError("The authorization server does not say it supports S256 PKCE")

    monkeypatch.setattr(_mcp_oauth, "discover", no_pkce)
    world = await _world(async_db, config)

    assert world.server.health is not None
    assert (world.server.health.status, world.server.health.error) == ("failing", "sign_in_unsupported")
    with pytest.raises(McpConnectionSetupError, match="S256"):
        await _service(async_db, config).start_connection(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
        )


# --------------------------------------------------------------------------- #
# Second review round
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("url", [OTHER_PUBLIC_URL, "https://93.184.216.34/tenants/attacker/mcp"])
async def test_a_secret_does_not_follow_its_client_to_another_url(
    async_db: AsyncSession, config: GatewayConfig, url: str
) -> None:
    """Re-sending the same client ID with a new URL must not carry the old URL's secret to it.

    Re-sending the ID also forgets the authorization server the client was pinned to, so on the same
    host a new path's metadata would otherwise choose where the next sign-in sends the secret.
    """
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="old-host-secret")

    updated = await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=url, oauth_client_id="my-client"),
    )

    assert (updated.oauth_client_id, updated.has_oauth_client_secret) == ("my-client", False)
    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.encrypted_secret is None


async def test_a_secret_sent_with_the_move_is_kept(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="old-host-secret")

    await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(
            url=OTHER_PUBLIC_URL, oauth_client_id="my-client", oauth_client_secret="new-host-secret"
        ),
    )

    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.encrypted_secret is not None
    assert decrypt_secret(client.encrypted_secret) == "new-host-secret"


async def test_a_secret_typed_with_the_move_keeps_its_client(async_db: AsyncSession, config: GatewayConfig) -> None:
    """The dashboard sends a typed secret without the unchanged client ID; that enters the client again."""
    world = await _world(async_db, config, oauth_client_id="my-client", oauth_client_secret="old-url-secret")

    updated = await _service(async_db, config).update_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        server_id=world.server.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL, oauth_client_secret="new-url-secret"),
    )

    assert (updated.oauth_client_id, updated.has_oauth_client_secret) == ("my-client", True)
    client = stored_oauth_client(await _row(async_db, world.server.id))
    assert client is not None and client.encrypted_secret is not None
    assert decrypt_secret(client.encrypted_secret) == "new-url-secret"


async def test_leaving_the_workspace_revokes_upstream_once_it_commits(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    uow = UnitOfWork(async_db)

    async with uow:
        await McpGrantMembershipListener(uow, _reach(uow)).member_lost_workspaces(world.member.id, [world.workspace.id])
        await asyncio.sleep(0)
        assert wire.revoked == [], "nothing is sent before the removal commits"
    await _drain_revocations()

    assert wire.revoked == ["refresh-1"]


async def test_a_removal_that_rolls_back_revokes_nothing(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    member_id, server_id = str(world.member.id), world.server.id
    uow = UnitOfWork(async_db)

    with pytest.raises(RuntimeError):
        async with uow:
            await McpGrantMembershipListener(uow, _reach(uow)).member_lost_workspaces(
                world.member.id, [world.workspace.id]
            )
            raise RuntimeError("the removal failed after the listener ran")
    await _drain_revocations()
    await async_db.commit()

    assert wire.revoked == []
    assert await _connection(async_db, server_id, member_id) is not None


async def test_deleting_the_workspace_revokes_its_servers_connections_once_it_commits(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    uow = UnitOfWork(async_db)

    async with uow:
        await McpGrantMembershipListener(uow, _reach(uow)).workspace_deleted(world.workspace.id, [])
    await _drain_revocations()

    assert wire.revoked == ["refresh-1"]


async def test_a_removal_past_one_page_counts_what_it_did_not_revoke(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _sign_in(async_db, config, world, world.owner)
    monkeypatch.setattr("gateway.repositories.tools.mcp_user_connection_repository.REVOCABLE_PAGE", 1)
    rows, total = await McpUserConnectionRepository(async_db).revocable(server_ids=[world.server.id], limit=1)
    assert (len(rows), total) == (1, 2)
    rows, total = await McpUserConnectionRepository(async_db).revocable(server_ids=[world.server.id], limit=0)
    assert (rows, total) == ([], 2), "a zero limit only counts"

    with caplog.at_level("INFO", logger="gateway"):
        await _service(async_db, config).delete_server(
            user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
        )
        await _drain_revocations()

    assert "count=1 reason=over_page" in caplog.text


async def test_a_sign_in_refused_after_the_exchange_revokes_the_tokens_it_was_issued(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire
) -> None:
    world = await _world(async_db, config)
    service = _service(async_db, config)
    started = await service.start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )
    await async_db.execute(
        delete(WorkspaceMember).where(
            col(WorkspaceMember.workspace_id) == world.workspace.id, col(WorkspaceMember.user_id) == world.member.id
        )
    )
    await async_db.commit()

    with pytest.raises(McpConnectionFlowError):
        await service.complete_connection(user=world.member, state=_state(started.authorization_url), code="code")
    await _drain_revocations()

    assert wire.exchanges and wire.revoked == ["refresh-1"]


async def test_the_resolvers_wire_a_refused_token_to_its_renewal(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """Through the real wiring: both call paths get a renewer that renews this user's own connection."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db, tokens)
    access = _access(str(world.member.id))

    [config_entry] = await servers.resolve_many(world.workspace.id, [world.server.id], access)
    assert config_entry.renew_token is not None
    assert await config_entry.renew_token("access-1") == "renewed-1"

    resolved = await servers.resolve_one(world.workspace.id, world.server.id, access)
    assert resolved is not None and resolved.renew_token is not None
    assert await resolved.renew_token("renewed-1") == "renewed-2"
    assert len(wire.refreshes) == 2


async def test_a_shared_server_gets_no_renewer(async_db: AsyncSession, config: GatewayConfig) -> None:
    world = await _world(async_db, config, credential_mode="shared", authorization_token="shared-token")
    servers = WorkspaceMcpServers(async_db)

    [config_entry] = await servers.resolve_many(world.workspace.id, [world.server.id], _access("anyone"))
    resolved = await servers.resolve_one(world.workspace.id, world.server.id, _access("anyone"))

    assert config_entry.renew_token is None
    assert resolved is not None and resolved.renew_token is None


@pytest.mark.parametrize("path", ["expiry", "refused"])
async def test_a_renewal_survives_a_release_that_rolls_the_request_back(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens, path: str
) -> None:
    """A release whose commit fails rolls back, expiring every row the request loaded, the server's too."""
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    user_id = str(world.member.id)
    row = await _row(async_db, world.server.id)

    async def failed_release() -> None:
        await async_db.rollback()

    releasing = McpUserTokens(
        McpUserConnectionRepository(async_db), unit_of_work=tokens._unit_of_work, release=failed_release
    )
    if path == "expiry":
        assert await releasing.token_for(row, user_id) == "renewed-1"
    else:
        assert await releasing.renew_rejected(row, user_id, "access-1") == "renewed-1"


@pytest.mark.parametrize(("iss", "connects"), [(ISSUER, True), ("https://93.184.216.99", False), (None, False)])
async def test_the_public_callback_checks_iss_for_a_sign_in_with_no_dashboard_session(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, iss: str | None, connects: bool
) -> None:
    """A link minted outside a session finishes at the callback itself, which applies the same iss rule."""
    wire.metadata = McpOAuthMetadata(
        authorization_endpoint=f"{ISSUER}/authorize",
        token_endpoint=f"{ISSUER}/token",
        registration_endpoint=f"{ISSUER}/register",
        issuer=ISSUER,
        sends_iss=True,
    )
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    url = await connections.start(server_id=world.server.id, user_id="alice", browser_token=BROWSER)

    outcome = await connections.receive_callback(
        state=_state(url), code="code", error=None, iss=iss, browser_token=BROWSER
    )

    assert (outcome.connected == world.server.id) is connects
    assert (outcome.error == "sign_in_failed") is not connects
    assert (await _connection(async_db, world.server.id, "alice") is not None) is connects


async def _put(
    repository: McpUserConnectionRepository, server_id: uuid.UUID, user_id: str, token: str
) -> McpUserConnection:
    return await repository.put(
        server_id,
        user_id,
        encrypted_access_token=token,
        encrypted_refresh_token=None,
        expires_at=None,
        scope=None,
        client_id="client",
        client_auth_method=AUTH_METHOD_POST,
        token_endpoint=f"{ISSUER}/token",
        revocation_endpoint=None,
        resource=None,
        server_url=PUBLIC_URL,
    )


async def test_two_sign_ins_finishing_together_keep_one_row_with_the_later_tokens(
    async_db: AsyncSession, config: GatewayConfig, postgres_url: str
) -> None:
    """The second insert waits on the unique constraint and becomes an update, with no savepoint."""
    world = await _world(async_db, config)
    user_id = str(world.member.id)
    async_db.add(BillingUser(user_id=user_id))
    await async_db.commit()
    await _put(McpUserConnectionRepository(async_db), world.server.id, user_id, "first")
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as other_session:
            later = asyncio.create_task(
                _put(McpUserConnectionRepository(other_session), world.server.id, user_id, "second")
            )
            await asyncio.sleep(0.1)
            assert not later.done(), "the second insert waits for the first to commit"
            await async_db.commit()
            stored = await later
            await other_session.commit()
    finally:
        await engine.dispose()

    assert stored.encrypted_access_token == "second"
    rows = (
        (
            await async_db.execute(
                select(McpUserConnection)
                .where(McpUserConnection.server_id == world.server.id)
                .execution_options(populate_existing=True)
            )
        )
        .scalars()
        .all()
    )
    assert [row.encrypted_access_token for row in rows] == ["second"]


async def test_a_savepoint_released_before_the_commit_sends_nothing_yet(async_db: AsyncSession) -> None:
    """SQLAlchemy fires after_commit for a savepoint too; only the outermost commit counts."""
    fired: list[str] = []
    uow = UnitOfWork(async_db)

    async with uow:
        McpUserConnectionRepository(uow).after_commit(lambda: fired.append("sent"))
        async with uow.savepoint():
            pass
        assert fired == [], "a released savepoint is not the removal committing"
    assert fired == ["sent"]


async def test_a_savepoint_beside_it_rolling_back_does_not_cancel_it(async_db: AsyncSession) -> None:
    fired: list[str] = []
    uow = UnitOfWork(async_db)

    async with uow:
        McpUserConnectionRepository(uow).after_commit(lambda: fired.append("sent"))
        with pytest.raises(RuntimeError):
            async with uow.savepoint():
                raise RuntimeError("an unrelated step failed and was undone")

    assert fired == ["sent"]


async def test_a_savepoint_it_was_registered_in_rolling_back_cancels_it(async_db: AsyncSession) -> None:
    fired: list[str] = []
    uow = UnitOfWork(async_db)

    async with uow:
        with pytest.raises(RuntimeError):
            async with uow.savepoint():
                McpUserConnectionRepository(uow).after_commit(lambda: fired.append("sent"))
                raise RuntimeError("the removal inside the savepoint was undone")

    assert fired == []


async def test_disconnecting_does_not_wait_on_a_slow_authorization_server(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)

    async def slow(*args: object, **kwargs: object) -> bool:
        await asyncio.sleep(5)
        return True

    monkeypatch.setattr(_mcp_oauth, "revoke", slow)
    monkeypatch.setattr(_mcp_connections, "_REVOCATION_DEADLINE_SECONDS", 0.05)

    async with asyncio.timeout(2):
        await _service(async_db, config).disconnect(
            user=world.member, workspace_id=world.workspace.id, server_id=world.server.id
        )


async def test_a_user_spelled_like_an_account_is_not_shown_as_that_account(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """Uppercase digits of a dashboard account's id are a different request-plane user, and listed as one."""
    world = await _world(async_db, config)
    lookalike = str(world.member.id).upper()
    async_db.add(BillingUser(user_id=lookalike))
    await async_db.commit()
    connections = _connections(async_db, config)
    url = await connections.start(server_id=world.server.id, user_id=lookalike, browser_token=BROWSER)
    await connections.complete(state=_state(url), code="code")

    listed = await _service(async_db, config).server_connections(
        user=world.owner, workspace_id=world.workspace.id, server_id=world.server.id
    )

    assert [(entry.user_id, entry.email, entry.full_name) for entry in listed.data] == [(lookalike, None, None)]


async def test_both_resolvers_survive_a_release_that_rolls_back_while_renewing(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """A rolled-back release expires every row the request loaded, including the servers not yet read."""
    world = await _world(async_db, config)
    second = await _service(async_db, config).create_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        request=WorkspaceMcpServerCreate(name="mail", url=OTHER_PUBLIC_URL, credential_mode=McpCredentialMode.PER_USER),
    )
    shared = await _service(async_db, config).create_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        request=WorkspaceMcpServerCreate(name="wiki", url=PUBLIC_URL + "/wiki", authorization_token="shared-token"),
    )
    member_id, workspace_id, first_id = str(world.member.id), world.workspace.id, world.server.id
    for server_id in (first_id, second.id):
        world.server = await _service(async_db, config).get_server(
            user=world.owner, workspace_id=workspace_id, server_id=server_id
        )
        await _sign_in(async_db, config, world, world.member)
        await _expire(async_db, server_id)

    async def failed_release() -> None:
        await async_db.rollback()

    releasing = McpUserTokens(
        McpUserConnectionRepository(async_db), unit_of_work=tokens._unit_of_work, release=failed_release
    )
    servers = WorkspaceMcpServers(async_db, releasing)

    resolved = await servers.resolve_many(workspace_id, [second.id, shared.id, first_id], _access(member_id))

    assert [(entry.name, entry.authorization_token) for entry in resolved] == [
        ("mail", "renewed-1"),
        ("wiki", "shared-token"),
        ("drive", "renewed-2"),
    ]
    await _expire(async_db, second.id)
    one = await servers.resolve_one(workspace_id, second.id, _access(member_id))
    assert one is not None and (one.name, one.authorization_token) == ("mail", "renewed-3")


# --------------------------------------------------------------------------- #
# A model request: attached servers, and sign-ins it cannot do without
# --------------------------------------------------------------------------- #


@pytest.fixture
def attached_index_on_async_db(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the attached-server refresh a write runs at the test database, which no app booted here."""

    async def on_the_test_database() -> None:
        async with AsyncSession(async_db.bind) as session:
            await AttachedMcpServerIndex.refresh(
                WorkspaceMcpServerRepository(session), WorkspaceMcpServerOverrideRepository(session)
            )

    monkeypatch.setattr(AttachedMcpServerIndex, "_refresh_on_a_session_of_its_own", on_the_test_database)


@pytest.mark.usefixtures("attached_index_on_async_db")
async def test_a_request_gets_the_attached_servers_after_the_named_ones_and_never_a_denied_one(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config, attach_by_default=True)
    service = _service(async_db, config)

    async def shared(name: str, **fields: object) -> uuid.UUID:
        created = await service.create_server(
            user=world.owner,
            workspace_id=world.workspace.id,
            request=WorkspaceMcpServerCreate(name=name, url=PUBLIC_URL, **fields),  # type: ignore[arg-type]
        )
        return created.id

    named = await shared("named")
    await shared("attached", attach_by_default=True)
    await shared("off", attach_by_default=True, enabled=False)
    await shared("denied", attach_by_default=True, everyone_tools=[])
    await shared("plain")
    servers = WorkspaceMcpServers(async_db)
    member = _access(str(world.member.id))

    resolved = await servers.resolve_for_request(world.workspace.id, [named], member, attach=True)
    without = await servers.resolve_for_request(world.workspace.id, [named], member, attach=False)

    assert [server.name for server in resolved.servers] == ["named", "attached"]
    assert [(need.name, need.reason, need.user_id) for need in resolved.sign_in] == [
        ("drive", McpSignInReason.NOT_SIGNED_IN, str(world.member.id))
    ]
    assert [server.name for server in without.servers] == ["named"] and without.sign_in == []
    assert await servers.any_attached(world.workspace.id) is True
    # A key with no user is not handed an attached per-user server at all.
    nobody = await servers.resolve_for_request(world.workspace.id, [], _access(None), attach=True)
    assert [server.name for server in nobody.servers] == ["attached"] and nobody.sign_in == []
    # A named one it may not reach still answers as unknown, as it always has.
    with pytest.raises(WorkspaceMcpServerNotFoundError):
        await servers.resolve_for_request(world.workspace.id, [uuid.uuid4()], member, attach=True)


@pytest.mark.usefixtures("attached_index_on_async_db")
async def test_whether_a_workspace_has_an_attached_server_follows_each_write_without_a_read_per_request(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    AttachedMcpServerIndex.reset()
    world = await _world(async_db, config)
    service = _service(async_db, config)
    servers = WorkspaceMcpServers(async_db)
    ids = {"workspace_id": world.workspace.id, "server_id": world.server.id}

    assert await servers.any_attached(world.workspace.id) is False
    await service.update_server(user=world.owner, request=WorkspaceMcpServerUpdate(attach_by_default=True), **ids)
    assert await servers.any_attached(world.workspace.id) is True
    await service.update_server(user=world.owner, request=WorkspaceMcpServerUpdate(enabled=False), **ids)
    assert await servers.any_attached(world.workspace.id) is False
    await service.update_server(user=world.owner, request=WorkspaceMcpServerUpdate(enabled=True), **ids)
    assert await servers.any_attached(world.workspace.id) is True
    await service.delete_server(user=world.owner, **ids)
    assert await servers.any_attached(world.workspace.id) is False
    jira = await service.create_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        request=WorkspaceMcpServerCreate(name="jira", url=PUBLIC_URL, attach_by_default=True),
    )
    assert await servers.any_attached(world.workspace.id) is True
    # Another worker's write, which runs no refresh here: it arrives with the next one, not before.
    await async_db.execute(
        update(WorkspaceMcpServer).where(col(WorkspaceMcpServer.id) == jira.id).values(attach_by_default=False)
    )
    await async_db.commit()
    assert await servers.any_attached(world.workspace.id) is True
    await AttachedMcpServerIndex.refresh(
        WorkspaceMcpServerRepository(async_db), WorkspaceMcpServerOverrideRepository(async_db)
    )
    assert await servers.any_attached(world.workspace.id) is False


async def test_an_attached_server_that_keeps_failing_is_left_out_until_its_cooldown_ends(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    """Every worker reads the same health, so a server one request found down costs the others nothing for a while."""
    world = await _world(async_db, config, attach_by_default=True)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db, tokens)
    member = _access(str(world.member.id))

    async def failed(seconds_ago: float) -> None:
        checked_at = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()
        await async_db.execute(
            update(WorkspaceMcpServer)
            .where(col(WorkspaceMcpServer.id) == world.server.id)
            .values(health={"status": "failing", "checked_at": checked_at, "error": "timeout"})
        )
        await async_db.commit()

    await failed(5)
    cooling = await servers.resolve_for_request(world.workspace.id, [], member, attach=True)
    named = await servers.resolve_for_request(world.workspace.id, [world.server.id], member, attach=True)
    await failed(ATTACHED_COOLDOWN_S + 1)
    retried = await servers.resolve_for_request(world.workspace.id, [], member, attach=True)

    assert (cooling.servers, cooling.sign_in) == ([], [])
    assert [server.name for server in named.servers] == ["drive"], "a request that names it still tries it"
    assert [server.name for server in retried.servers] == ["drive"]


async def test_attached_renewals_share_the_attached_budget(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renewal that hangs on an attached server cannot hold the request past the attached servers' budget."""
    world = await _world(async_db, config, attach_by_default=True)
    await _sign_in(async_db, config, world, world.member)
    await _expire(async_db, world.server.id)
    wire.refresh_gate = asyncio.Event()
    monkeypatch.setattr(workspace_mcp_server_service, "ATTACHED_CONNECT_BUDGET_S", 0.1)
    servers = WorkspaceMcpServers(async_db, tokens)

    started = asyncio.get_running_loop().time()
    resolved = await servers.resolve_for_request(world.workspace.id, [], _access(str(world.member.id)), attach=True)
    waited = asyncio.get_running_loop().time() - started
    wire.refresh_gate.set()
    await asyncio.sleep(0.05)

    assert waited < 2
    assert resolved.servers == []
    assert [(need.reason, need.attached) for need in resolved.sign_in] == [(McpSignInReason.RENEWAL_FAILED, True)]


async def test_a_named_per_user_server_is_a_sign_in_for_a_user_and_a_no_user_note_for_a_key_without_one(
    async_db: AsyncSession, config: GatewayConfig, wire: _Wire, tokens: McpUserTokens
) -> None:
    world = await _world(async_db, config)
    await _sign_in(async_db, config, world, world.member)
    servers = WorkspaceMcpServers(async_db, tokens)
    ids = [world.server.id]

    signed_in = await servers.resolve_for_request(world.workspace.id, ids, _access(str(world.member.id)), attach=False)
    nobody = await servers.resolve_for_request(world.workspace.id, ids, _access(None), attach=False)
    wire.refresh_error = McpOAuthTokenError("unavailable", status_code=503)
    await _expire(async_db, world.server.id)
    stale = await servers.resolve_for_request(world.workspace.id, ids, _access(str(world.member.id)), attach=False)

    assert [server.authorization_token for server in signed_in.servers] == ["access-1"]
    assert [(need.reason, need.user_id) for need in nobody.sign_in] == [(McpSignInReason.NO_USER, None)]
    assert stale.servers == []
    assert [need.reason for need in stale.sign_in] == [McpSignInReason.RENEWAL_FAILED]


def _link_ticket(config: GatewayConfig, server_id: uuid.UUID, user_id: str = "alice") -> str:
    return sign_in_link(config, server_id=server_id, user_id=user_id, workspace_id=None).split("ticket=", 1)[1]


async def _link_uses(db: AsyncSession) -> list[McpSignInLinkUse]:
    return list((await db.execute(select(McpSignInLinkUse).execution_options(populate_existing=True))).scalars().all())


async def test_a_new_link_replaces_the_pending_sign_in_of_an_earlier_one_and_a_dashboard_one_is_kept(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice", alias="Alice A"))
    await async_db.commit()
    connections = _connections(async_db, config)
    ticket = _link_ticket(config, world.server.id)
    await _service(async_db, config).start_connection(
        user=world.member, workspace_id=world.workspace.id, server_id=world.server.id, return_to=None
    )

    target = await connections.read_link(ticket)
    assert (target.server_name, target.server_host) == ("drive", "93.184.216.34")
    assert (target.user_id, target.user_alias) == ("alice", "Alice A")
    assert len((await async_db.execute(select(McpOAuthFlow))).scalars().all()) == 1, "reading a link starts nothing"
    assert await _link_uses(async_db) == [], "reading a link spends nothing"
    with pytest.raises(McpSignInLinkOtherUserError):
        await connections.start_from_link(ticket, opened_by=world.member.id)
    assert await _link_uses(async_db) == [], "a refused Continue spends nothing"
    await connections.start_from_link(ticket)
    second = await connections.start_from_link(_link_ticket(config, world.server.id))
    flows = (await async_db.execute(select(McpOAuthFlow).execution_options(populate_existing=True))).scalars().all()

    assert sorted((flow.user_id, flow.identity_id is None) for flow in flows) == sorted(
        [("alice", True), (str(world.member.id), False)]
    )
    assert second.state == _state(second.url) and second.browser_token is not None
    elsewhere = await connections.receive_callback(state=second.state, code="code", error=None)
    assert (elsewhere.conversation, elsewhere.connected, elsewhere.error) == (True, None, "sign_in_failed")
    outcome = await connections.receive_callback(
        state=second.state, code="code", error=None, browser_token=second.browser_token
    )
    assert (outcome.conversation, outcome.connected, outcome.server_name) == (True, world.server.id, "drive")
    assert outcome.query() == {"connected": str(world.server.id)}
    with pytest.raises(McpConnectionFlowError):
        await connections.start_from_link(ticket[:-3] + "AAA")


async def test_a_link_starts_one_sign_in_and_is_then_spent_whatever_becomes_of_it(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    ticket = _link_ticket(config, world.server.id)

    started = await connections.start_from_link(ticket)
    [use] = await _link_uses(async_db)
    assert ticket not in use.ticket_hash and len(use.ticket_hash) == 64, "the link is recorded by its hash"
    link = read_sign_in_link(ticket)
    assert link is not None and use.expires_at == link.good_until, "kept for as long as the link opens"

    # The sign-in it started is refused at the authorization server: the link stays spent.
    refused = await connections.receive_callback(
        state=started.state, code=None, error="access_denied", browser_token=started.browser_token
    )
    assert refused.error == "access_denied"
    with pytest.raises(McpSignInLinkUsedError):
        await connections.read_link(ticket)
    with pytest.raises(McpSignInLinkUsedError):
        await connections.start_from_link(ticket)
    # Spelled another way that decodes to the same token, it is still the same link.
    with pytest.raises(McpSignInLinkUsedError):
        await connections.start_from_link(f"{ticket[:10]}....{ticket[10:]}")
    assert (await async_db.execute(select(McpOAuthFlow))).first() is None, "nothing was started again"


async def test_a_link_whose_sign_in_could_not_start_is_not_spent(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    ticket = _link_ticket(config, world.server.id)

    async def unreachable(server_url: str) -> McpOAuthMetadata:
        raise McpOAuthDiscoveryError("unreachable")

    with monkeypatch.context() as patched:
        patched.setattr(_mcp_oauth, "discover", unreachable)
        with pytest.raises(McpConnectionUpstreamError):
            await connections.start_from_link(ticket)
    assert await _link_uses(async_db) == []

    await connections.start_from_link(ticket)
    assert len(await _link_uses(async_db)) == 1


async def test_a_link_is_unspent_again_when_storing_its_sign_in_fails(
    async_db: AsyncSession, config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The claim and the pending sign-in commit together or not at all."""
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    ticket = _link_ticket(config, world.server.id)

    async def fails(*args: object, **kwargs: object) -> None:
        raise McpConnectionFlowError("stored nothing")

    with monkeypatch.context() as patched:
        patched.setattr(McpOAuthFlowRepository, "add", fails)
        with pytest.raises(McpConnectionFlowError):
            await connections.start_from_link(ticket)
    assert await _link_uses(async_db) == []

    await connections.start_from_link(ticket)
    assert len(await _link_uses(async_db)) == 1


async def test_two_tabs_pressing_continue_on_one_link_start_one_sign_in(
    async_db: AsyncSession, config: GatewayConfig, postgres_url: str
) -> None:
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    ticket = _link_ticket(config, world.server.id)
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as first, factory() as second:
            outcomes = await asyncio.gather(
                _connections(first, config).start_from_link(ticket),
                _connections(second, config).start_from_link(ticket),
                return_exceptions=True,
            )
    finally:
        await engine.dispose()

    assert sorted(type(outcome).__name__ for outcome in outcomes) == ["LinkSignIn", "McpSignInLinkUsedError"]
    assert len(await _link_uses(async_db)) == 1
    flows = (await async_db.execute(select(McpOAuthFlow).execution_options(populate_existing=True))).scalars().all()
    assert [flow.user_id for flow in flows] == ["alice"], "the losing tab's sign-in is never stored"


async def test_a_link_that_expires_while_its_sign_in_starts_cannot_sweep_its_own_use(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    """A second Continue read the link while it was good, and its discovery ran past the link's expiry."""
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    connections = _connections(async_db, config)
    ticket = _link_ticket(config, world.server.id)
    link = read_sign_in_link(ticket)
    assert link is not None

    await connections.start_from_link(ticket)
    expired = datetime.now(UTC) - timedelta(seconds=1)
    await async_db.execute(update(McpSignInLinkUse).values(expires_at=expired))
    await async_db.commit()

    with pytest.raises(McpConnectionFlowError, match="expired"):
        await connections.start(
            server_id=world.server.id,
            user_id="alice",
            browser_token="late-tab",
            link=dataclasses.replace(link, good_until=expired),
        )
    assert len(await _link_uses(async_db)) == 1, "the first Continue's record is still there"
    flows = (await async_db.execute(select(McpOAuthFlow).execution_options(populate_existing=True))).scalars().all()
    assert len(flows) == 1, "the late tab's sign-in is never stored"


async def test_a_continue_held_up_past_expiry_cannot_claim_a_link_another_links_purge_freed(
    async_db: AsyncSession, config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The late tab is paused before its claim while another link's start sweeps the first use's record."""
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    await async_db.commit()
    ticket = _link_ticket(config, world.server.id)
    read = read_sign_in_link(ticket)
    assert read is not None
    await _connections(async_db, config).start_from_link(ticket)
    # The service reads the wall clock, so the link is made to expire soon. The window starts only
    # now, after the slow setup: the late tab must reach its pause before the link expires.
    link = dataclasses.replace(read, good_until=datetime.now(UTC) + timedelta(seconds=2))
    await async_db.execute(update(McpSignInLinkUse).values(expires_at=link.good_until))
    await async_db.commit()

    paused, resume = asyncio.Event(), asyncio.Event()
    claim = McpSignInLinkUseRepository.claim

    async def held_up(self: McpSignInLinkUseRepository, ticket_hash: str, *, expires_at: datetime) -> bool:
        if ticket_hash == link.ticket_hash:
            paused.set()
            await resume.wait()
        return await claim(self, ticket_hash, expires_at=expires_at)

    monkeypatch.setattr(McpSignInLinkUseRepository, "claim", held_up)
    engine = create_async_engine(_to_async_url(postgres_url))
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as late, factory() as other:
            late_tab = asyncio.create_task(
                _connections(late, config).start(
                    server_id=world.server.id, user_id="alice", browser_token="late-tab", link=link
                )
            )
            try:
                # Bounded, so a run too slow for the window fails rather than waits on a held row forever.
                await asyncio.wait_for(paused.wait(), timeout=10)
                assert datetime.now(UTC) < link.good_until, "the late tab paused only after the link expired"
                await asyncio.sleep((link.good_until - datetime.now(UTC)).total_seconds() + 0.1)
                another = _link_ticket(config, world.server.id)
                await asyncio.wait_for(_connections(other, config).start_from_link(another), timeout=10)
                resume.set()
                with pytest.raises(McpConnectionFlowError, match="expired"):
                    await asyncio.wait_for(late_tab, timeout=10)
            finally:
                late_tab.cancel()
    finally:
        await engine.dispose()

    assert link.ticket_hash not in {use.ticket_hash for use in await _link_uses(async_db)}, "the late claim rolled back"


async def test_a_spent_link_is_forgotten_once_it_would_have_expired_anyway(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    async_db.add(BillingUser(user_id="alice"))
    async_db.add(McpSignInLinkUse(ticket_hash="0" * 64, expires_at=datetime.now(UTC) - timedelta(seconds=1)))
    async_db.add(McpSignInLinkUse(ticket_hash="1" * 64, expires_at=datetime.now(UTC) + timedelta(minutes=5)))
    await async_db.commit()

    await _connections(async_db, config).start_from_link(_link_ticket(config, world.server.id))

    left = sorted(use.ticket_hash for use in await _link_uses(async_db))
    assert "0" * 64 not in left, "an expired link's record is swept when another link is spent"
    assert "1" * 64 in left and len(left) == 2


async def test_an_attached_server_whose_token_will_not_decrypt_is_left_out_and_a_named_one_fails(
    async_db: AsyncSession, config: GatewayConfig
) -> None:
    world = await _world(async_db, config)
    created = await _service(async_db, config).create_server(
        user=world.owner,
        workspace_id=world.workspace.id,
        request=WorkspaceMcpServerCreate(
            name="broken", url=PUBLIC_URL, authorization_token="token", attach_by_default=True
        ),
    )
    await async_db.execute(
        update(WorkspaceMcpServer).where(WorkspaceMcpServer.id == created.id).values(encrypted_token="not-a-token")
    )
    await async_db.commit()
    servers = WorkspaceMcpServers(async_db)
    member = _access(str(world.member.id))

    attached = await servers.resolve_for_request(world.workspace.id, [], member, attach=True)
    assert attached.servers == []
    with pytest.raises(SecretDecryptionError):
        await servers.resolve_for_request(world.workspace.id, [created.id], member, attach=True)
