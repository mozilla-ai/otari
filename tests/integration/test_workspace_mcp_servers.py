"""Workspace-scoped MCP servers: CRUD, encryption at rest, and request-path resolution.

Exercised at the service layer, matching `test_org_provider_keys.py` and
`test_workspace_member_budget_policies.py`: the API can only ever act as the
one bootstrap operator identity a standalone deployment has, who is always an
owner, so the authorization rules that matter (a plain member refused, another
organization's workspace invisible) are only reachable by calling the service
with identities built at whatever role a case needs.

URLs here are IP literals in public ranges, or are rejected before any lookup
happens (a bad scheme, a token on ``http://``). ``validate_mcp_url`` resolves a
hostname through DNS, so a test naming one would pass or fail on whether the
runner has egress.
"""

import ipaddress
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from _unavailable_model_support import reporter_with_null_listener
from gateway.api.deps import ToolPorts, get_workspace_search_keys
from gateway.api.routes import chat, messages
from gateway.api.routes._pipeline import DeclaredTools, RequestContext, ToolBackends, prepare_gateway_tools
from gateway.api.routes.chat import ChatCompletionRequest
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.exceptions.tools_exceptions import (
    McpConnectionSetupError,
    WorkspaceMcpServerAlreadyExistsError,
    WorkspaceMcpServerCheckBusyError,
    WorkspaceMcpServerCheckOriginError,
    WorkspaceMcpServerLimitReachedError,
    WorkspaceMcpServerNotFoundError,
    WorkspaceMcpServerTokenRequiredError,
    WorkspaceMcpServerUnsafeUrlError,
)
from gateway.models.api_keys import APIKey
from gateway.models.mcp import MAX_MCP_SERVER_IDS, McpServerConfig, ResolvedMcpServer
from gateway.models.tenancy import Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.models.tools import WorkspaceMcpServer, WorkspaceMcpServerGrant
from gateway.models.users import User as BillingUser
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.tools import WorkspaceCodeExecutionPolicyRepository
from gateway.services import mcp_stateless
from gateway.services.mcp_stateless import CheckFailure, McpCapacityUnavailable, ServerCheck
from gateway.services.model_access import McpAccess
from gateway.services.secret_box import decrypt_secret, generate_secret_key
from gateway.services.tenancy.workspace_mcp_server_service import (
    MAX_ALLOWED_TOOLS,
    MAX_MCP_SERVERS_PER_WORKSPACE,
    WorkspaceMcpServerCheckRequest,
    WorkspaceMcpServerCreate,
    WorkspaceMcpServerPublic,
    WorkspaceMcpServers,
    WorkspaceMcpServerService,
    WorkspaceMcpServerUpdate,
    resolve_workspace_mcp_server,
    resolve_workspace_mcp_servers,
)
from gateway.services.tenancy.workspace_web_search_service import WorkspaceWebSearchPolicies
from gateway.services.tools import WorkspaceCodeExecutionPolicies

from .conftest import ALL_KEY_SCOPES_HELD

pytestmark = pytest.mark.asyncio

# A public IP literal, so the safety check never reaches a DNS resolver.
PUBLIC_URL = "https://93.184.216.34/mcp"
OTHER_PUBLIC_URL = "https://93.184.216.35/mcp"


def _tool_ports(db: AsyncSession) -> ToolPorts:
    return ToolPorts(
        code_execution=None,
        code_execution_policy=WorkspaceCodeExecutionPolicies(
            WorkspaceCodeExecutionPolicyRepository(db), on_without_policy=True
        ),
        mcp_server=WorkspaceMcpServers(db),
        web_search_policy=WorkspaceWebSearchPolicies(
            db, search_keys=get_workspace_search_keys(db), on_without_policy=True
        ),
    )


async def _organization(db: AsyncSession, *, slug: str = "acme") -> Organization:
    return await OrganizationRepository(db).create_organization(name=slug.title(), slug=slug, created_by_user_id=None)


async def _member(db: AsyncSession, organization: Organization, *, role: str, full_name: str) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role=role
    )
    return user


async def _workspace(
    db: AsyncSession, organization: Organization, *, name: str = "Default", owner: User | None = None
) -> Workspace:
    workspace = await WorkspaceRepository(db).create_workspace(
        name=name, organization_id=organization.id, created_by_user_id=owner.id if owner else None
    )
    if owner is not None:
        await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    return workspace


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    yield


class _FakeCheck:
    """Stands in for the connection check, which would otherwise dial every URL a test stores."""

    def __init__(self) -> None:
        self.result = ServerCheck(tool_names=[])
        self.busy = False
        self.seen: list[ResolvedMcpServer] = []

    async def __call__(self, server: ResolvedMcpServer) -> ServerCheck:
        self.seen.append(server)
        if self.busy:
            raise McpCapacityUnavailable
        return self.result


@pytest.fixture(autouse=True)
def check(monkeypatch: pytest.MonkeyPatch) -> _FakeCheck:
    fake = _FakeCheck()
    monkeypatch.setattr(mcp_stateless, "check_stored_server", fake)
    return fake


def _create(**overrides: object) -> WorkspaceMcpServerCreate:
    fields: dict[str, object] = {"name": "github", "url": PUBLIC_URL}
    fields.update(overrides)
    return WorkspaceMcpServerCreate(**fields)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #


async def test_crud_round_trip(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(purpose_hint="Repository lookups", allowed_tools=["list_issues"]),
    )
    assert created.workspace_id == workspace.id
    assert created.has_token is False
    assert created.enabled is True
    assert created.allowed_tools == ["list_issues"]

    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert listed.count == 1
    assert [server.id for server in listed.data] == [created.id]

    updated = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(name="github-enterprise", enabled=False),
    )
    assert updated.name == "github-enterprise"
    assert updated.enabled is False
    assert updated.url == PUBLIC_URL, "an omitted field is left in place"

    await service.delete_server(user=owner, workspace_id=workspace.id, server_id=created.id)
    assert (await service.list_servers(user=owner, workspace_id=workspace.id)).count == 0


async def test_unknown_server_id_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceMcpServerNotFoundError):
        await service.delete_server(user=owner, workspace_id=workspace.id, server_id=uuid.uuid4())


async def test_another_workspaces_server_is_not_found(async_db: AsyncSession) -> None:
    """A server id is scoped to its workspace on every read, not only on the list."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _workspace(async_db, organization, name="First", owner=owner)
    second = await _workspace(async_db, organization, name="Second", owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(user=owner, workspace_id=first.id, request=_create())

    with pytest.raises(WorkspaceMcpServerNotFoundError):
        await service.update_server(
            user=owner,
            workspace_id=second.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(name="renamed"),
        )


async def test_server_count_is_capped_per_workspace(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    for index in range(3):
        await service.create_server(user=owner, workspace_id=workspace.id, request=_create(name=f"server-{index}"))

    monkeypatch.setattr(
        "gateway.services.tenancy.workspace_mcp_server_service.MAX_MCP_SERVERS_PER_WORKSPACE",
        3,
    )
    with pytest.raises(WorkspaceMcpServerLimitReachedError):
        await service.create_server(user=owner, workspace_id=workspace.id, request=_create(name="server-4"))

    assert MAX_MCP_SERVERS_PER_WORKSPACE >= 3, "the shipped cap is not what this test pins"


async def test_a_create_that_waited_behind_a_removal_is_refused(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Management is asked again once the locks are held.

    The caller passes the first check; a removal from the organization holding its lock then commits
    (simulated on a session of its own just before the lock is granted), and the create must see it.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    await async_db.commit()
    owner_id, workspace_id = owner.id, workspace.id
    original = OrganizationRepository.lock_settings

    async def removed_while_waiting(self: OrganizationRepository, organization_id: uuid.UUID) -> None:
        async with AsyncSession(async_db.bind, expire_on_commit=False) as other:
            await other.execute(delete(WorkspaceMember).where(col(WorkspaceMember.user_id) == owner_id))
            await other.execute(delete(OrganizationMember).where(col(OrganizationMember.user_id) == owner_id))
            await other.commit()
        await original(self, organization_id)

    monkeypatch.setattr(OrganizationRepository, "lock_settings", removed_while_waiting)
    with pytest.raises(NotAuthorizedError):
        await WorkspaceMcpServerService(async_db).create_server(
            user=owner, workspace_id=workspace_id, request=_create(authorization_token="ghp_late")
        )
    await async_db.rollback()

    assert (await async_db.execute(select(WorkspaceMcpServer.id))).scalars().all() == [], "nothing stored"


async def test_creating_a_server_locks_the_workspace(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap is a read-decide-write, so it takes the workspace row lock before counting.

    A count that is not serialized against a concurrent create is a check two
    callers can both pass at the ceiling. Asserted through the lock rather than
    by racing two sessions, because the race is precisely what the lock makes
    unobservable.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    locked: list[uuid.UUID] = []
    original = WorkspaceRepository.lock

    async def recording_lock(self: WorkspaceRepository, workspace_id: uuid.UUID) -> None:
        locked.append(workspace_id)
        await original(self, workspace_id)

    monkeypatch.setattr(WorkspaceRepository, "lock", recording_lock)
    await WorkspaceMcpServerService(async_db).create_server(user=owner, workspace_id=workspace.id, request=_create())

    assert locked == [workspace.id]


# --------------------------------------------------------------------------- #
# Duplicate names
# --------------------------------------------------------------------------- #


async def test_duplicate_name_in_one_workspace_is_rejected(async_db: AsyncSession) -> None:
    """otari#658's third Definition-of-Done item: rejected, never silently collapsed."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    # Read before the refused create: the rollback that maps the IntegrityError
    # expires every loaded instance, and reading one back is synchronous IO
    # this session cannot do.
    workspace_id = workspace.id
    service = WorkspaceMcpServerService(async_db)

    await service.create_server(user=owner, workspace_id=workspace_id, request=_create(name="github"))
    with pytest.raises(WorkspaceMcpServerAlreadyExistsError):
        await service.create_server(
            user=owner, workspace_id=workspace_id, request=_create(name="github", url=OTHER_PUBLIC_URL)
        )

    await async_db.refresh(owner)
    listed = await service.list_servers(user=owner, workspace_id=workspace_id)
    assert listed.count == 1
    assert listed.data[0].url == PUBLIC_URL, "the first server survives the refused create untouched"


async def test_rename_onto_an_existing_name_is_rejected(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    workspace_id = workspace.id  # see the note in the create-side test above
    service = WorkspaceMcpServerService(async_db)

    await service.create_server(user=owner, workspace_id=workspace_id, request=_create(name="github"))
    second = await service.create_server(
        user=owner, workspace_id=workspace_id, request=_create(name="jira", url=OTHER_PUBLIC_URL)
    )

    with pytest.raises(WorkspaceMcpServerAlreadyExistsError):
        await service.update_server(
            user=owner,
            workspace_id=workspace_id,
            server_id=second.id,
            request=WorkspaceMcpServerUpdate(name="github"),
        )

    await async_db.refresh(owner)
    listed = await service.list_servers(user=owner, workspace_id=workspace_id)
    assert sorted(server.name for server in listed.data) == ["github", "jira"]


async def test_the_same_name_in_two_workspaces_is_fine(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _workspace(async_db, organization, name="First", owner=owner)
    second = await _workspace(async_db, organization, name="Second", owner=owner)
    service = WorkspaceMcpServerService(async_db)

    await service.create_server(user=owner, workspace_id=first.id, request=_create(name="github"))
    await service.create_server(user=owner, workspace_id=second.id, request=_create(name="github"))

    assert (await service.list_servers(user=owner, workspace_id=first.id)).count == 1
    assert (await service.list_servers(user=owner, workspace_id=second.id)).count == 1


# --------------------------------------------------------------------------- #
# The token: encrypted at rest, never returned
# --------------------------------------------------------------------------- #


async def test_token_is_encrypted_at_rest_and_never_returned(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_secret_value")
    )
    assert created.has_token is True
    assert "ghp_secret_value" not in created.model_dump_json()

    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert "ghp_secret_value" not in listed.model_dump_json()

    stored = (
        await async_db.execute(select(WorkspaceMcpServer).where(WorkspaceMcpServer.id == created.id))
    ).scalar_one()
    assert stored.encrypted_token is not None
    assert stored.encrypted_token != "ghp_secret_value"
    assert decrypt_secret(stored.encrypted_token) == "ghp_secret_value"


async def test_token_update_semantics(async_db: AsyncSession) -> None:
    """Omitted leaves it, an empty string clears it, a value rotates it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="first")
    )

    unchanged = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(purpose_hint="Now with a hint"),
    )
    assert unchanged.has_token is True
    stored = await async_db.get(WorkspaceMcpServer, created.id)
    assert stored is not None and stored.encrypted_token is not None
    assert decrypt_secret(stored.encrypted_token) == "first"

    await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(authorization_token="second"),
    )
    stored = await async_db.get(WorkspaceMcpServer, created.id)
    assert stored is not None and stored.encrypted_token is not None
    assert decrypt_secret(stored.encrypted_token) == "second"

    cleared = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(authorization_token=""),
    )
    assert cleared.has_token is False
    stored = await async_db.get(WorkspaceMcpServer, created.id)
    assert stored is not None and stored.encrypted_token is None


@pytest.mark.parametrize(
    "moved_to",
    [
        OTHER_PUBLIC_URL,
        PUBLIC_URL.replace("/mcp", ":8443/mcp"),
        PUBLIC_URL.replace("https:", "http:"),
        "https://93.184.216.34@93.184.216.35/mcp",
        # A new path on the same host can be another tenant's on a host that routes by path.
        PUBLIC_URL.replace("/mcp", "/tenants/attacker/mcp"),
        PUBLIC_URL.replace("/mcp", ":443/mcp"),
    ],
)
@pytest.mark.parametrize("token_sent", [{}, {"authorization_token": None}])
async def test_a_stored_token_does_not_follow_a_move_to_another_url(
    async_db: AsyncSession, check: _FakeCheck, moved_to: str, token_sent: dict[str, object]
) -> None:
    """An admin who was never shown the owner's token cannot have it sent to an address they chose."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    admin = await _member(async_db, organization, role="member", full_name="Workspace Admin")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=admin.id, role="admin")
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_owner")
    )

    with pytest.raises(WorkspaceMcpServerTokenRequiredError):
        await service.update_server(
            user=admin,
            workspace_id=workspace.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(url=moved_to, **token_sent),  # type: ignore[arg-type]
        )

    assert len(check.seen) == 1, "nothing was sent anywhere but by the create's own check"
    workspace_id = workspace.id
    await async_db.rollback()
    stored = await async_db.get(WorkspaceMcpServer, created.id)
    assert stored is not None
    await async_db.refresh(stored)
    assert stored.url == PUBLIC_URL
    assert stored.encrypted_token is not None and decrypt_secret(stored.encrypted_token) == "ghp_owner"
    resolved = await resolve_workspace_mcp_server(async_db, workspace_id=workspace_id, server_id=created.id)
    assert resolved is not None
    assert (resolved.url, resolved.authorization_token) == (PUBLIC_URL, "ghp_owner")


@pytest.mark.parametrize("malformed", ["https://[::1/mcp", "https://a\uff03@93.184.216.35/mcp"])
async def test_a_url_that_does_not_parse_is_refused_as_a_bad_request(async_db: AsyncSession, malformed: str) -> None:
    """Refused as the client's mistake whether or not a token is stored, never failing as the server's."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    with_token = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(name="with-token", authorization_token="ghp_owner")
    )
    without = await service.create_server(user=owner, workspace_id=workspace.id, request=_create(name="without"))

    with pytest.raises(WorkspaceMcpServerTokenRequiredError):
        await service.update_server(
            user=owner,
            workspace_id=workspace.id,
            server_id=with_token.id,
            request=WorkspaceMcpServerUpdate(url=malformed),
        )
    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await service.update_server(
            user=owner, workspace_id=workspace.id, server_id=without.id, request=WorkspaceMcpServerUpdate(url=malformed)
        )


async def test_a_move_to_another_url_takes_a_token_entered_for_it_or_none(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    """Sending the token again, or clearing it, is what lets the URL move."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_owner")
    )

    moved = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL, authorization_token="ghp_other_host"),
    )
    assert (moved.url, moved.has_token) == (OTHER_PUBLIC_URL, True)
    assert (check.seen[-1].url, check.seen[-1].authorization_token) == (OTHER_PUBLIC_URL, "ghp_other_host")

    back = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(url=PUBLIC_URL, authorization_token=""),
    )
    assert (back.url, back.has_token) == (PUBLIC_URL, False)
    assert (check.seen[-1].url, check.seen[-1].authorization_token) == (PUBLIC_URL, None)
    assert all(seen.authorization_token != "ghp_owner" for seen in check.seen[1:])


async def test_a_stored_token_stays_when_the_url_is_sent_back_unchanged(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    """A form sends the URL whole on every save, so the same URL is no move."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_owner")
    )

    renamed = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(name="github-prod", url=PUBLIC_URL),
    )
    assert (renamed.url, renamed.has_token) == (PUBLIC_URL, True)
    stored = await async_db.get(WorkspaceMcpServer, created.id)
    assert stored is not None and stored.encrypted_token is not None
    assert decrypt_secret(stored.encrypted_token) == "ghp_owner"


# --------------------------------------------------------------------------- #
# URL validation
# --------------------------------------------------------------------------- #


async def test_a_token_on_a_plain_http_url_is_rejected(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await service.create_server(
            user=owner,
            workspace_id=workspace.id,
            request=_create(url="http://93.184.216.34/mcp", authorization_token="secret"),
        )


@pytest.mark.parametrize(
    ("url", "resolves_to"),
    [
        ("http://127.0.0.1:8000/mcp", None),
        ("http://127.1:8000/mcp", None),
        ("http://0177.0.0.1:8000/mcp", None),
        ("http://[::1]:8000/mcp", None),
        ("http://localhost:8000/mcp", "127.0.0.1"),
        ("https://10.0.0.5/mcp", None),
        ("https://mcp.internal.corp.example/mcp", "192.168.1.20"),
    ],
)
async def test_a_loopback_or_private_url_is_rejected_whatever_the_retired_flags_say(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, url: str, resolves_to: str | None
) -> None:
    """A workspace chose the URL, so it must be public: the gateway's own task is not a destination."""
    monkeypatch.setenv("OTARI_MCP_ALLOW_LOOPBACK", "true")
    monkeypatch.setenv("OTARI_MCP_ALLOW_PRIVATE_HOSTS", "true")
    if resolves_to is not None:

        async def resolve(_host: str) -> list[object]:
            return [ipaddress.ip_address(resolves_to)]

        monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", resolve)
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await service.create_server(user=owner, workspace_id=workspace.id, request=_create(url=url))


async def test_a_non_http_scheme_is_rejected(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await service.create_server(user=owner, workspace_id=workspace.id, request=_create(url="ftp://example/mcp"))


async def test_adding_a_token_to_a_stored_http_url_is_rejected(async_db: AsyncSession) -> None:
    """The check runs against the effective merged state, not only against what the PATCH carried."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(url="http://93.184.216.34/mcp")
    )
    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await service.update_server(
            user=owner,
            workspace_id=workspace.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(authorization_token="secret"),
        )


async def test_a_metadata_only_update_does_not_revalidate_the_url(async_db: AsyncSession) -> None:
    """Disabling a server must not depend on its host still passing the SSRF check."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(url="http://93.184.216.34/mcp")
    )
    disabled = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(enabled=False),
    )
    assert disabled.enabled is False


# --------------------------------------------------------------------------- #
# The role gate
# --------------------------------------------------------------------------- #


async def test_a_plain_member_may_read_but_not_write(async_db: AsyncSession) -> None:
    """The list is a member's to view (otari-ai#1942); changing a row is not."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    member = await _member(async_db, organization, role="member", full_name="Member")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=member.id, role="member")
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="secret")
    )

    listed = await service.list_servers(user=member, workspace_id=workspace.id)
    assert [server.name for server in listed.data] == ["github"]
    # Readable does not mean the credential is: the row reports only that one exists.
    assert listed.data[0].has_token is True
    assert not hasattr(listed.data[0], "authorization_token")
    with pytest.raises(NotAuthorizedError):
        await service.create_server(user=member, workspace_id=workspace.id, request=_create(name="other"))
    with pytest.raises(NotAuthorizedError):
        await service.update_server(
            user=member,
            workspace_id=workspace.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(enabled=False),
        )
    with pytest.raises(NotAuthorizedError):
        await service.delete_server(user=member, workspace_id=workspace.id, server_id=created.id)
    # A check connects out on the workspace's behalf, which makes it a write.
    with pytest.raises(NotAuthorizedError):
        await service.check_server(user=member, workspace_id=workspace.id, server_id=created.id)


async def test_a_credential_in_the_url_is_masked_for_a_reader_who_cannot_manage(async_db: AsyncSession) -> None:
    """The member read must not be a wider disclosure than the management one.

    Nothing rejects a URL whose userinfo or query string carries a credential,
    so opening the list to members would otherwise hand them one. A manager
    still reads the URL as stored, because the edit form restates it.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    member = await _member(async_db, organization, role="member", full_name="Member")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=member.id, role="member")
    service = WorkspaceMcpServerService(async_db)
    await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(url="https://svc:hunter2@93.184.216.34/mcp?api_key=secret"),
    )

    for_member = await service.list_servers(user=member, workspace_id=workspace.id)
    assert "hunter2" not in for_member.data[0].url
    assert "secret" not in for_member.data[0].url
    # Masked, not dropped: the host and path still identify the endpoint.
    assert "93.184.216.34" in for_member.data[0].url
    assert "api_key" in for_member.data[0].url

    for_owner = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert for_owner.data[0].url == "https://svc:hunter2@93.184.216.34/mcp?api_key=secret"


async def test_an_organization_member_outside_the_workspace_cannot_read(async_db: AsyncSession) -> None:
    """Member visibility is workspace membership, not organization membership."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    outsider = await _member(async_db, organization, role="member", full_name="Outsider")
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceNotFoundError):
        await service.list_servers(user=outsider, workspace_id=workspace.id)


async def test_a_workspace_admin_may_manage_without_organization_admin(async_db: AsyncSession) -> None:
    """This repository's own rule, and a deliberate widening of the platform's org-admin-only gate."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    member = await _member(async_db, organization, role="member", full_name="Workspace Admin")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=member.id, role="admin")
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(user=member, workspace_id=workspace.id, request=_create())
    assert created.name == "github"


async def test_another_organizations_workspace_is_invisible(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    other_organization = await _organization(async_db, slug="other")
    other_owner = await _member(async_db, other_organization, role="owner", full_name="Other Owner")
    other_workspace = await _workspace(async_db, other_organization, name="Theirs", owner=other_owner)
    service = WorkspaceMcpServerService(async_db)

    with pytest.raises(WorkspaceNotFoundError):
        await service.list_servers(user=owner, workspace_id=other_workspace.id)


# --------------------------------------------------------------------------- #
# Request-path resolution
# --------------------------------------------------------------------------- #


async def test_resolve_returns_decrypted_configs_in_request_order(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    first = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="github", authorization_token="ghp_token", allowed_tools=["list_issues"]),
    )
    second = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="jira", url=OTHER_PUBLIC_URL, purpose_hint="Tickets"),
    )

    resolved = await resolve_workspace_mcp_servers(
        async_db,
        workspace_id=workspace.id,
        server_ids=[second.id, first.id, second.id],
        access=McpAccess(unrestricted=True),
    )
    assert [server.name for server in resolved] == ["jira", "github"], "de-duplicated, request order preserved"
    assert resolved[0].purpose_hint == "Tickets"
    assert resolved[1].authorization_token == "ghp_token"
    assert resolved[1].allowed_tools == ["list_issues"]


async def test_resolve_skips_a_disabled_server(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create(enabled=False))

    assert (
        await resolve_workspace_mcp_servers(
            async_db, workspace_id=workspace.id, server_ids=[created.id], access=McpAccess(unrestricted=True)
        )
        == []
    )


async def test_resolve_refuses_an_id_from_another_workspace(async_db: AsyncSession) -> None:
    """Not found, not forbidden: the answer must not tell one workspace what another one holds."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _workspace(async_db, organization, name="First", owner=owner)
    second = await _workspace(async_db, organization, name="Second", owner=owner)
    service = WorkspaceMcpServerService(async_db)

    created = await service.create_server(user=owner, workspace_id=first.id, request=_create())

    with pytest.raises(WorkspaceMcpServerNotFoundError):
        await resolve_workspace_mcp_servers(
            async_db, workspace_id=second.id, server_ids=[created.id], access=McpAccess(unrestricted=True)
        )


async def test_resolve_on_a_workspace_that_configured_nothing(async_db: AsyncSession) -> None:
    """otari#678's zero-rows requirement: no rows changes nothing, and names nothing.

    A deployment that has configured no MCP servers behaves exactly as it did
    before this table existed: a request that names no ids resolves to no
    servers, and one that names an id is refused rather than served with the
    id quietly dropped.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    assert (
        await resolve_workspace_mcp_servers(
            async_db, workspace_id=workspace.id, server_ids=[], access=McpAccess(unrestricted=True)
        )
        == []
    )

    with pytest.raises(WorkspaceMcpServerNotFoundError):
        await resolve_workspace_mcp_servers(
            async_db, workspace_id=workspace.id, server_ids=[uuid.uuid4()], access=McpAccess(unrestricted=True)
        )


async def test_deleting_a_workspace_takes_its_servers(async_db: AsyncSession) -> None:
    """The FK cascades: a configuration row has no meaning once its workspace is gone."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())

    stored_workspace = await async_db.get(Workspace, workspace.id)
    assert stored_workspace is not None
    await async_db.delete(stored_workspace)
    await async_db.commit()

    assert await async_db.get(WorkspaceMcpServer, created.id) is None


# --------------------------------------------------------------------------- #
# The request path
# --------------------------------------------------------------------------- #


def _request_context(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID | None = None,
    api_key: APIKey | None = None,
) -> RequestContext:
    """A request context of the shape the completion preamble builds.

    ``organization_id`` is part of that shape: the preamble derives it from the
    same workspace it resolves, and every gate in `prepare_gateway_tools` now
    fails closed without it (otari#654), so a context missing it would be
    refused before reaching what these cases are about.
    """
    return RequestContext(
        unavailable_model_reporter=reporter_with_null_listener(),
        config=GatewayConfig(),
        db=db,
        uow=UnitOfWork(db),
        log_writer=None,  # type: ignore[arg-type]
        api_key_id="key-1",
        user_id="user-1",
        rate_limit_info=None,
        reservation=None,
        started_at=time.monotonic(),
        workspace_id=workspace_id,
        organization_id=organization_id or uuid.uuid4(),
        api_key=api_key,
    )


async def test_prepare_gateway_tools_hands_the_tool_loop_the_workspaces_servers(async_db: AsyncSession) -> None:
    """otari#658's second Definition-of-Done item, at the seam otari#678 named.

    `prepare_gateway_tools` is where admission resolves tool policy, and
    `ToolContext` is what the tool loop reads, so a stored server reaching
    `mcp_server_configs` with its token decrypted is the tool loop reaching it.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    stored = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="github", authorization_token="ghp_token"),
    )

    tool_ctx = await prepare_gateway_tools(
        adapter=chat._ADAPTER,
        ctx=_request_context(async_db, workspace.id, organization.id),
        backends=ToolBackends(
            ports=_tool_ports(async_db),
        ),
        response=Response(),
        declared=DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=None,
            mcp_servers=None,
            mcp_server_ids=[stored.id],
            max_tool_iterations=None,
            tools_header=None,
        ),
    )

    assert tool_ctx.use_tool_loop is True
    assert tool_ctx.mcp_server_configs is not None
    assert [server.name for server in tool_ctx.mcp_server_configs] == ["github"]
    assert tool_ctx.mcp_server_configs[0].authorization_token == "ghp_token"


async def test_prepare_gateway_tools_merges_stored_servers_after_inline_ones(async_db: AsyncSession) -> None:
    """The caller's inline servers come first, then the stored ones."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    stored = await service.create_server(user=owner, workspace_id=workspace.id, request=_create(name="stored"))

    tool_ctx = await prepare_gateway_tools(
        adapter=chat._ADAPTER,
        ctx=_request_context(async_db, workspace.id, organization.id),
        backends=ToolBackends(
            ports=_tool_ports(async_db),
        ),
        response=Response(),
        declared=DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=None,
            mcp_servers=[McpServerConfig(name="inline", url=OTHER_PUBLIC_URL)],
            mcp_server_ids=[stored.id],
            max_tool_iterations=None,
            tools_header=None,
        ),
    )

    assert tool_ctx.mcp_server_configs is not None
    assert [server.name for server in tool_ctx.mcp_server_configs] == ["inline", "stored"]


async def test_prepare_gateway_tools_is_unchanged_when_nothing_is_configured(async_db: AsyncSession) -> None:
    """otari#678's zero-rows requirement on the request path itself.

    A deployment that has configured no workspace MCP servers keeps serving an
    inline ``mcp_servers`` request exactly as it did, and a request that names
    no ids never touches the new table.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    tool_ctx = await prepare_gateway_tools(
        adapter=chat._ADAPTER,
        ctx=_request_context(async_db, workspace.id, organization.id),
        backends=ToolBackends(
            ports=_tool_ports(async_db),
        ),
        response=Response(),
        declared=DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=None,
            mcp_servers=[McpServerConfig(name="inline", url=PUBLIC_URL)],
            mcp_server_ids=None,
            max_tool_iterations=None,
            tools_header=None,
        ),
    )

    assert tool_ctx.mcp_server_configs is not None
    assert [server.name for server in tool_ctx.mcp_server_configs] == ["inline"]


async def test_a_stored_servers_unsafe_url_is_not_named_to_the_caller(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workspace's stored endpoint is not the caller's to see, so the refusal does not name it.

    The rows are master-key gated even for reading, because they name the
    endpoints this gateway connects to. A URL that was safe when it was stored
    and resolves privately later would otherwise hand the host and the range it
    landed in to any key holder, through a 400 on the completion path.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    # A hostname rather than the IP literal the other cases use, since a literal
    # never reaches a resolver. Safe when the row is written and not when the
    # request arrives, which is the shape this actually takes: an endpoint that
    # was fine at configuration time and has since moved.
    async def public(_host: str) -> list[object]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", public)
    stored = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="internal", url="https://mcp.internal.corp.example/mcp"),
    )

    async def private(_host: str) -> list[object]:
        return [ipaddress.ip_address("10.11.12.13")]

    monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", private)

    with pytest.raises(HTTPException) as exc_info:
        await prepare_gateway_tools(
            adapter=chat._ADAPTER,
            ctx=_request_context(async_db, workspace.id, organization.id),
            backends=ToolBackends(
                ports=_tool_ports(async_db),
            ),
            response=Response(),
            declared=DeclaredTools(
                guardrails=None,
                guardrail_targets=tuple,
                tools=None,
                mcp_servers=None,
                mcp_server_ids=[stored.id],
                max_tool_iterations=None,
                tools_header=None,
            ),
        )

    assert exc_info.value.status_code == 500
    detail = str(exc_info.value.detail)
    assert "10.11.12.13" not in detail
    assert "mcp.internal.corp.example" not in detail


async def test_prepare_gateway_tools_refuses_an_unknown_id(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    with pytest.raises(HTTPException) as exc_info:
        await prepare_gateway_tools(
            adapter=chat._ADAPTER,
            ctx=_request_context(async_db, workspace.id, organization.id),
            backends=ToolBackends(
                ports=_tool_ports(async_db),
            ),
            response=Response(),
            declared=DeclaredTools(
                guardrails=None,
                guardrail_targets=tuple,
                tools=None,
                mcp_servers=None,
                mcp_server_ids=[uuid.uuid4()],
                max_tool_iterations=None,
                tools_header=None,
            ),
        )

    assert exc_info.value.status_code == 404


async def test_the_anthropic_envelope_names_an_unknown_id_as_not_found(async_db: AsyncSession) -> None:
    """A Messages caller gets the Anthropic envelope's `not_found_error` for an unknown server id."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    with pytest.raises(HTTPException) as exc_info:
        await prepare_gateway_tools(
            adapter=messages._ADAPTER,
            ctx=_request_context(async_db, workspace.id, organization.id),
            backends=ToolBackends(
                ports=_tool_ports(async_db),
            ),
            response=Response(),
            declared=DeclaredTools(
                guardrails=None,
                guardrail_targets=tuple,
                tools=None,
                mcp_servers=None,
                mcp_server_ids=[uuid.uuid4()],
                max_tool_iterations=None,
                tools_header=None,
            ),
        )

    assert exc_info.value.status_code == 404
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["error"]["type"] == "not_found_error"


# --------------------------------------------------------------------------- #
# Request-shape bounds
# --------------------------------------------------------------------------- #


async def test_an_explicit_null_on_a_required_field_is_refused() -> None:
    """``None`` is this schema's "not sent" marker, so clearing a NOT NULL column is a 422.

    Without this the value reaches the flush and comes back as the same
    ``IntegrityError`` a duplicate name raises, which the service would then
    report as a name collision that never happened.
    """
    for field in ("name", "url", "enabled"):
        with pytest.raises(ValidationError):
            WorkspaceMcpServerUpdate(**{field: None})


async def test_the_published_schema_does_not_advertise_null_where_it_is_refused() -> None:
    """The generated client must not tell a caller that a payload the server 422s is valid.

    ``name``/``url``/``enabled`` back NOT NULL columns and the validator above
    refuses an explicit ``null`` for them, so they are omittable but not
    nullable. The three that really can be cleared stay nullable.
    """
    properties = WorkspaceMcpServerUpdate.model_json_schema()["properties"]

    for field, json_type in (("name", "string"), ("url", "string"), ("enabled", "boolean")):
        assert properties[field].get("type") == json_type, field
        assert "anyOf" not in properties[field], f"{field} is advertised as nullable"

    for field in ("purpose_hint", "allowed_tools", "authorization_token"):
        assert {"type": "null"} in properties[field]["anyOf"], f"{field} should stay clearable"


async def test_a_nullable_field_can_still_be_cleared(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(purpose_hint="Repository lookups")
    )

    cleared = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(purpose_hint=None),
    )
    assert cleared.purpose_hint is None


async def test_the_tool_allow_list_is_bounded() -> None:
    """The one field that is arbitrary JSON, and so the one that could otherwise be unbounded."""
    with pytest.raises(ValidationError):
        WorkspaceMcpServerCreate(name="github", url=PUBLIC_URL, allowed_tools=["t"] * (MAX_ALLOWED_TOOLS + 1))
    with pytest.raises(ValidationError):
        WorkspaceMcpServerCreate(name="github", url=PUBLIC_URL, allowed_tools=["t" * 300])


async def test_mcp_server_ids_is_bounded_on_the_request() -> None:
    """A workspace holds at most 50 servers, so a longer list can only be waste."""
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="openai:gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            mcp_server_ids=[uuid.uuid4() for _ in range(MAX_MCP_SERVER_IDS + 1)],
        )


# --------------------------------------------------------------------------- #
# Single stored-server resolution, for the caller-orchestrated endpoints
# --------------------------------------------------------------------------- #


async def test_single_resolution_returns_the_stored_server_and_its_revision(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(authorization_token="ghp_token", allowed_tools=["list_issues"], purpose_hint="Issues"),
    )

    resolved = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    assert resolved is not None
    assert resolved.id == created.id
    assert resolved.url == PUBLIC_URL
    assert resolved.authorization_token == "ghp_token"
    assert resolved.enabled is True
    assert resolved.allowed_tools == ["list_issues"]
    assert resolved.revision


async def test_single_resolution_of_an_unchanged_server_is_stable(async_db: AsyncSession) -> None:
    """The revision has to survive being derived twice, on any worker."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())

    first = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)
    second = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    assert first is not None and second is not None
    assert first.revision == second.revision


async def test_single_resolution_revision_moves_when_the_stored_url_changes(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    before = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL),
    )
    after = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    assert before is not None and after is not None
    assert before.revision != after.revision


async def test_single_resolution_revision_ignores_a_rename(async_db: AsyncSession) -> None:
    """Retitling a server must not invalidate an authorization already granted."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    before = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(name="github-enterprise", purpose_hint="Tickets"),
    )
    after = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    assert before is not None and after is not None
    assert before.revision == after.revision


async def test_single_resolution_reports_a_disabled_server_rather_than_skipping_it(async_db: AsyncSession) -> None:
    """The plural resolver drops a disabled server; this one has to name it.

    The stored-server endpoints answer a disabled server with a 404 that both
    modes share, and a resolver that silently returned nothing would be
    indistinguishable from an id belonging to another workspace.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create(enabled=False))

    resolved = await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=created.id)

    assert resolved is not None
    assert resolved.enabled is False


async def test_single_resolution_of_another_workspaces_server_finds_nothing(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _workspace(async_db, organization, name="First", owner=owner)
    second = await _workspace(async_db, organization, name="Second", owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=first.id, request=_create())

    assert await resolve_workspace_mcp_server(async_db, workspace_id=second.id, server_id=created.id) is None


async def test_single_resolution_of_an_unknown_id_finds_nothing(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    assert await resolve_workspace_mcp_server(async_db, workspace_id=workspace.id, server_id=uuid.uuid4()) is None


# --------------------------------------------------------------------------- #
# Connection check
# --------------------------------------------------------------------------- #


async def test_a_stored_server_is_checked_and_its_health_recorded(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    check.result = ServerCheck(tool_names=["list_issues", "get_issue"])

    created = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(authorization_token="ghp_secret", allowed_tools=["list_issues", "get_issue", "close_issue"]),
    )

    # The check connects with what was stored, the decrypted token included.
    assert [(seen.url, seen.authorization_token) for seen in check.seen] == [(PUBLIC_URL, "ghp_secret")]
    assert created.health is not None
    assert created.health.status == "healthy"
    assert created.health.error is None
    assert created.health.tool_count == 2
    assert created.health.missing_allowed_tools == ["close_issue"]
    assert created.health.tools == ["list_issues", "get_issue"]
    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert listed.data[0].health == created.health


async def test_a_server_that_fails_its_check_is_still_stored(async_db: AsyncSession, check: _FakeCheck) -> None:
    """Save and warn: a server may be registered before it is up, so a failure refuses nothing."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    check.result = ServerCheck(tool_names=[], failure=CheckFailure.UNAUTHORIZED, http_status=401)

    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())

    assert created.health is not None
    assert created.health.status == "failing"
    assert created.health.error == CheckFailure.UNAUTHORIZED
    assert created.health.http_status == 401
    assert created.health.tool_count is None
    assert (await service.list_servers(user=owner, workspace_id=workspace.id)).count == 1


async def test_a_busy_gateway_stores_the_server_unchecked(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    check.busy = True

    created = await WorkspaceMcpServerService(async_db).create_server(
        user=owner, workspace_id=workspace.id, request=_create()
    )

    assert created.health is None


async def test_only_a_change_to_how_a_server_is_reached_rechecks_it(async_db: AsyncSession, check: _FakeCheck) -> None:
    """The URL, the token and the allow-list are what a check describes; nothing else moves it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    assert created.health is not None

    async def update(**fields: object) -> None:
        await service.update_server(
            user=owner,
            workspace_id=workspace.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(**fields),  # type: ignore[arg-type]
        )

    await update(name="github-enterprise", purpose_hint="Issues", enabled=False, allowed_tools=None)
    assert len(check.seen) == 1, "a rename, a hint, a toggle and an unchanged allow-list connect nowhere"
    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert listed.data[0].health == created.health

    await update(allowed_tools=["list_issues"])
    await update(url=OTHER_PUBLIC_URL)
    await update(authorization_token="ghp_rotated")
    assert [seen.url for seen in check.seen[1:]] == [PUBLIC_URL, OTHER_PUBLIC_URL, OTHER_PUBLIC_URL]
    assert check.seen[-1].authorization_token == "ghp_rotated"


async def test_a_connection_change_clears_health_a_busy_check_cannot_replace(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    """Health described the old URL, so a check that cannot run leaves none rather than a stale one."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    check.busy = True

    updated = await service.update_server(
        user=owner,
        workspace_id=workspace.id,
        server_id=created.id,
        request=WorkspaceMcpServerUpdate(url=OTHER_PUBLIC_URL),
    )

    assert updated.health is None


async def test_a_recheck_records_a_fresh_outcome(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    check.result = ServerCheck(tool_names=[], failure=CheckFailure.UNREACHABLE)

    rechecked = await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)

    assert rechecked.health is not None
    assert rechecked.health.error == CheckFailure.UNREACHABLE
    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert listed.data[0].health == rechecked.health


async def test_a_busy_recheck_is_refused_with_nothing_recorded(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    check.busy = True

    with pytest.raises(WorkspaceMcpServerCheckBusyError):
        await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)

    listed = await service.list_servers(user=owner, workspace_id=workspace.id)
    assert listed.data[0].health == created.health


async def test_a_token_that_will_not_decrypt_fails_the_check_without_connecting(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    """Connecting without the credential the workspace configured would be an unauthenticated request."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_secret")
    )
    row = await async_db.get(WorkspaceMcpServer, created.id)
    assert row is not None
    row.encrypted_token = "not-a-fernet-token"
    await async_db.commit()

    rechecked = await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)

    assert rechecked.health is not None
    assert rechecked.health.error == CheckFailure.CREDENTIALS_UNAVAILABLE
    assert len(check.seen) == 1, "only the create connected"


async def test_a_url_that_has_turned_unsafe_fails_the_check_without_connecting(
    async_db: AsyncSession, check: _FakeCheck, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)

    async def public(_host: str) -> list[object]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", public)
    created = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="internal", url="https://mcp.internal.corp.example/mcp"),
    )

    async def private(_host: str) -> list[object]:
        return [ipaddress.ip_address("10.11.12.13")]

    monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", private)
    rechecked = await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)

    assert rechecked.health is not None
    assert rechecked.health.error == CheckFailure.UNSAFE_URL
    assert len(check.seen) == 1, "only the create connected"


async def test_a_check_overtaken_by_an_edit_does_not_record_health_for_the_old_url(
    async_db: AsyncSession, check: _FakeCheck, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check runs outside the transaction, so an edit can land while it waits on the server."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(user=owner, workspace_id=workspace.id, request=_create())
    check.result = ServerCheck(tool_names=[], failure=CheckFailure.UNREACHABLE)

    async def edited_meanwhile(server: ResolvedMcpServer) -> ServerCheck:
        # What a concurrent PATCH of the URL commits: the new URL, and no health.
        await async_db.execute(
            update(WorkspaceMcpServer)
            .where(WorkspaceMcpServer.id == created.id)
            .values(url=OTHER_PUBLIC_URL, health=None)
        )
        await async_db.commit()
        return check.result

    monkeypatch.setattr(mcp_stateless, "check_stored_server", edited_meanwhile)
    rechecked = await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)

    assert rechecked.url == OTHER_PUBLIC_URL
    assert rechecked.health is None, "the unreachable verdict was about the URL the edit replaced"


async def test_the_catalog_is_reported_against_the_allow_list(async_db: AsyncSession, check: _FakeCheck) -> None:
    """Every offered name is listed, so a form can pick from it; the count is what the allow-list admits."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    check.result = ServerCheck(tool_names=["list_issues", "get_issue", "close_issue"])

    created = await WorkspaceMcpServerService(async_db).create_server(
        user=owner, workspace_id=workspace.id, request=_create(allowed_tools=["get_issue"])
    )

    assert created.health is not None
    assert created.health.tools == ["list_issues", "get_issue", "close_issue"]
    assert created.health.tool_count == 1
    assert created.health.missing_allowed_tools == []


# --------------------------------------------------------------------------- #
# Testing connection details before saving them
# --------------------------------------------------------------------------- #


async def test_unsaved_details_are_checked_and_nothing_is_stored(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    check.result = ServerCheck(tool_names=["list_issues", "get_issue"])

    health = await service.check_connection(
        user=owner,
        workspace_id=workspace.id,
        request=WorkspaceMcpServerCheckRequest(
            url=PUBLIC_URL, authorization_token="ghp_typed", allowed_tools=["list_issues", "nope"]
        ),
    )

    assert [(seen.url, seen.authorization_token) for seen in check.seen] == [(PUBLIC_URL, "ghp_typed")]
    assert health.status == "healthy"
    assert health.tools == ["list_issues", "get_issue"]
    assert health.tool_count == 1
    assert health.missing_allowed_tools == ["nope"]
    assert (await service.list_servers(user=owner, workspace_id=workspace.id)).count == 0


async def test_an_edit_form_tests_with_the_stored_token_unless_it_sends_one(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    """Omitted means the stored token, "" means none, and a value means that value: the update's three states."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_stored")
    )

    for token in (None, "", "ghp_typed"):
        await service.check_connection(
            user=owner,
            workspace_id=workspace.id,
            request=WorkspaceMcpServerCheckRequest(url=PUBLIC_URL, authorization_token=token, server_id=created.id),
        )

    assert [seen.authorization_token for seen in check.seen[1:]] == ["ghp_stored", None, "ghp_typed"]
    assert all(seen.url == PUBLIC_URL for seen in check.seen[1:])


async def test_a_stored_token_is_never_tested_against_another_url(async_db: AsyncSession, check: _FakeCheck) -> None:
    """A manager cannot have the stored token sent to an address they type: only a token they typed goes there."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(authorization_token="ghp_stored")
    )

    for url in (
        OTHER_PUBLIC_URL,
        PUBLIC_URL.replace("/mcp", ":8443/mcp"),
        PUBLIC_URL.replace("https:", "http:"),
        PUBLIC_URL.replace("/mcp", "/tenants/attacker/mcp"),
    ):
        with pytest.raises(WorkspaceMcpServerCheckOriginError):
            await service.check_connection(
                user=owner,
                workspace_id=workspace.id,
                request=WorkspaceMcpServerCheckRequest(url=url, server_id=created.id),
            )
    assert len(check.seen) == 1, "nothing was sent anywhere but by the create's own check"

    await service.check_connection(
        user=owner,
        workspace_id=workspace.id,
        request=WorkspaceMcpServerCheckRequest(
            url=OTHER_PUBLIC_URL, authorization_token="ghp_typed", server_id=created.id
        ),
    )
    assert (check.seen[-1].url, check.seen[-1].authorization_token) == (OTHER_PUBLIC_URL, "ghp_typed")


async def test_a_test_refuses_an_unsafe_url_the_way_a_create_does(async_db: AsyncSession, check: _FakeCheck) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)

    with pytest.raises(WorkspaceMcpServerUnsafeUrlError):
        await WorkspaceMcpServerService(async_db).check_connection(
            user=owner,
            workspace_id=workspace.id,
            request=WorkspaceMcpServerCheckRequest(url="http://93.184.216.34/mcp", authorization_token="ghp_typed"),
        )

    assert check.seen == []


async def test_a_test_is_for_managers_and_refused_when_the_gateway_is_busy(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    member = await _member(async_db, organization, role="member", full_name="Member")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=member.id, role="member")
    service = WorkspaceMcpServerService(async_db)
    request = WorkspaceMcpServerCheckRequest(url=PUBLIC_URL)

    with pytest.raises(NotAuthorizedError):
        await service.check_connection(user=member, workspace_id=workspace.id, request=request)
    check.busy = True
    with pytest.raises(WorkspaceMcpServerCheckBusyError):
        await service.check_connection(user=owner, workspace_id=workspace.id, request=request)


async def test_an_empty_allow_list_admits_no_tools(async_db: AsyncSession, check: _FakeCheck) -> None:
    """``[]`` is a deny-all in the tool loop, so health counts none rather than every tool."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    check.result = ServerCheck(tool_names=["list_issues", "get_issue"])

    created = await WorkspaceMcpServerService(async_db).create_server(
        user=owner, workspace_id=workspace.id, request=_create(allowed_tools=[])
    )

    assert created.health is not None
    assert created.health.tool_count == 0
    assert created.health.tools == ["list_issues", "get_issue"]


# --------------------------------------------------------------------------- #
# A server's access list at admission
# --------------------------------------------------------------------------- #


async def _key(db: AsyncSession, workspace_id: uuid.UUID, *, user_id: str | None = None) -> APIKey:
    if user_id is not None and await db.get(BillingUser, user_id) is None:
        db.add(BillingUser(user_id=user_id))
    key = APIKey(
        id=str(uuid.uuid4()),
        workspace_id=workspace_id,
        key_hash=uuid.uuid4().hex,
        user_id=user_id,
        scopes=ALL_KEY_SCOPES_HELD,
    )
    db.add(key)
    await db.flush()
    return key


async def _grant(
    db: AsyncSession, server_id: uuid.UUID, tools: list[str], *, key: APIKey | None = None, user_id: str | None = None
) -> None:
    server = await db.get(WorkspaceMcpServer, server_id)
    assert server is not None and server.workspace_id is not None
    db.add(
        WorkspaceMcpServerGrant(
            server_id=server_id,
            workspace_id=server.workspace_id,
            api_key_id=key.id if key is not None else None,
            user_id=user_id,
            tools=tools,
        )
    )
    await db.flush()


async def _owner(db: AsyncSession, workspace_id: uuid.UUID, user_id: str) -> str:
    """A user who owns a key in the workspace, so a grant may name them."""
    await _key(db, workspace_id, user_id=user_id)
    return user_id


async def _admit(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID,
    *,
    key: APIKey | None,
    ids: list[uuid.UUID] | None = None,
    inline: list[McpServerConfig] | None = None,
) -> list[McpServerConfig]:
    tool_ctx = await prepare_gateway_tools(
        adapter=chat._ADAPTER,
        ctx=_request_context(db, workspace_id, organization_id, api_key=key),
        backends=ToolBackends(ports=_tool_ports(db)),
        response=Response(),
        declared=DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=None,
            mcp_servers=inline,
            mcp_server_ids=ids,
            max_tool_iterations=None,
            tools_header=None,
        ),
    )
    return tool_ctx.mcp_server_configs or []


async def _two_servers(db: AsyncSession) -> tuple[Organization, Workspace, uuid.UUID, uuid.UUID]:
    """A workspace with ``shared``, open to everyone, and ``private``, which everyone is denied."""
    organization = await _organization(db)
    owner = await _member(db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(db, organization, owner=owner)
    service = WorkspaceMcpServerService(db)
    shared = await service.create_server(user=owner, workspace_id=workspace.id, request=_create(name="shared"))
    private = await service.create_server(
        user=owner,
        workspace_id=workspace.id,
        request=_create(name="private", url=OTHER_PUBLIC_URL, everyone_tools=[]),
    )
    return organization, workspace, shared.id, private.id


async def test_a_key_without_grants_reaches_what_everyone_may_and_nothing_else(async_db: AsyncSession) -> None:
    organization, workspace, shared, private = await _two_servers(async_db)
    key = await _key(async_db, workspace.id)

    configs = await _admit(async_db, workspace.id, organization.id, key=key, ids=[shared])
    assert [(config.name, config.caller_tool_patterns) for config in configs] == [("shared", None)]
    assert configs[0].caller_access_source == "mcp_everyone"

    with pytest.raises(HTTPException) as refused:
        await _admit(async_db, workspace.id, organization.id, key=key, ids=[shared, private])
    missing = uuid.uuid4()
    with pytest.raises(HTTPException) as unknown:
        await _admit(async_db, workspace.id, organization.id, key=key, ids=[missing])
    assert refused.value.status_code == unknown.value.status_code == 404
    # A server the key may not reach is refused exactly as an unknown id is.
    assert refused.value.detail == f"MCP server {private} not found"
    assert unknown.value.detail == f"MCP server {missing} not found"


async def test_a_keys_grant_decides_and_its_patterns_travel_with_the_server(async_db: AsyncSession) -> None:
    organization, workspace, shared, private = await _two_servers(async_db)
    key = await _key(async_db, workspace.id)
    await _grant(async_db, private, ["list_*", "get_x"], key=key)
    await _grant(async_db, shared, [], key=key)

    configs = await _admit(async_db, workspace.id, organization.id, key=key, ids=[private])
    assert [(config.name, config.caller_tool_patterns) for config in configs] == [("private", ["list_*", "get_x"])]
    # The rule that decided travels too, so a refused call's span can name it.
    assert configs[0].caller_access_source == "mcp_key"
    with pytest.raises(HTTPException) as refused:
        await _admit(async_db, workspace.id, organization.id, key=key, ids=[shared])
    assert refused.value.status_code == 404

    everything = await _key(async_db, workspace.id)
    await _grant(async_db, private, ["*"], key=everything)
    configs = await _admit(async_db, workspace.id, organization.id, key=everything, ids=[shared, private])
    assert [(config.name, config.caller_tool_patterns) for config in configs] == [("shared", None), ("private", None)]


async def test_a_users_grant_covers_their_keys_and_a_keys_own_grant_wins(async_db: AsyncSession) -> None:
    organization, workspace, shared, private = await _two_servers(async_db)
    await _grant(async_db, private, ["*"], user_id=await _owner(async_db, workspace.id, "someone"))
    key = await _key(async_db, workspace.id, user_id="someone")

    assert [c.name for c in await _admit(async_db, workspace.id, organization.id, key=key, ids=[private])] == [
        "private"
    ]

    own = await _key(async_db, workspace.id, user_id="someone")
    await _grant(async_db, private, [], key=own)
    with pytest.raises(HTTPException) as refused:
        await _admit(async_db, workspace.id, organization.id, key=own, ids=[private])
    assert refused.value.status_code == 404


async def test_the_master_key_and_a_session_reach_every_stored_server(async_db: AsyncSession) -> None:
    organization, workspace, shared, private = await _two_servers(async_db)

    configs = await _admit(async_db, workspace.id, organization.id, key=None, ids=[shared, private])

    assert [(config.name, config.caller_tool_patterns) for config in configs] == [("shared", None), ("private", None)]


async def test_a_declared_server_is_refused_until_the_workspace_turns_them_on(async_db: AsyncSession) -> None:
    organization, workspace, shared, _ = await _two_servers(async_db)
    mine = [McpServerConfig(name="mine", url="https://93.184.216.36/mcp")]
    key = await _key(async_db, workspace.id)

    with pytest.raises(HTTPException) as refused:
        await _admit(async_db, workspace.id, organization.id, key=key, inline=mine)
    assert refused.value.status_code == 400
    assert "does not let a request name MCP servers" in refused.value.detail
    assert [c.name for c in await _admit(async_db, workspace.id, organization.id, key=None, inline=mine)] == ["mine"]

    workspace.request_mcp_servers_allowed = True
    await async_db.flush()
    configs = await _admit(async_db, workspace.id, organization.id, key=key, inline=mine, ids=[shared])
    assert [config.name for config in configs] == ["mine", "shared"]
    assert configs[0].caller_tool_patterns is None, "no rule matches a request's own server"


async def test_a_key_denied_a_disabled_server_gets_the_unknown_answer(async_db: AsyncSession) -> None:
    organization, workspace, shared, _ = await _two_servers(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Second")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    await WorkspaceMcpServerService(async_db).update_server(
        user=owner, workspace_id=workspace.id, server_id=shared, request=WorkspaceMcpServerUpdate(enabled=False)
    )
    denied = await _key(async_db, workspace.id)
    await _grant(async_db, shared, [], key=denied)

    with pytest.raises(HTTPException) as refused:
        await _admit(async_db, workspace.id, organization.id, key=denied, ids=[shared])
    assert refused.value.status_code == 404
    assert (
        await _admit(async_db, workspace.id, organization.id, key=await _key(async_db, workspace.id), ids=[shared])
        == []
    )


async def test_a_blocked_tool_stays_hidden_while_new_tools_are_exposed(
    async_db: AsyncSession, check: _FakeCheck
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = WorkspaceMcpServerService(async_db)
    check.result = ServerCheck(tool_names=["read", "delete"])
    created = await service.create_server(
        user=owner, workspace_id=workspace.id, request=_create(blocked_tools=["delete"])
    )
    assert created.health is not None and created.health.tool_count == 1
    check.result = ServerCheck(tool_names=["read", "delete", "new"])
    checked = await service.check_server(user=owner, workspace_id=workspace.id, server_id=created.id)
    assert checked.health is not None and checked.health.tool_count == 2

    mine = await service.my_tools(user=owner, workspace_id=workspace.id, server_id=created.id)
    assert (mine.access, [tool.name for tool in mine.tools]) == ("some", ["read", "new"])
    read = await service.get_server(user=owner, workspace_id=workspace.id, server_id=created.id)
    assert read.caller_access == "some"

    async def update(**fields: Any) -> WorkspaceMcpServerPublic:
        return await service.update_server(
            user=owner,
            workspace_id=workspace.id,
            server_id=created.id,
            request=WorkspaceMcpServerUpdate(**fields),
        )

    with pytest.raises(McpConnectionSetupError):
        await update(allowed_tools=["read"])
    switched = await update(allowed_tools=["read"], blocked_tools=None)
    assert (switched.allowed_tools, switched.blocked_tools) == (["read"], None)
    with pytest.raises(McpConnectionSetupError):
        await update(blocked_tools=["delete"])


@pytest.mark.parametrize(
    "fields", [{"blocked_tools": ["delete_*"]}, {"blocked_tools": [" "]}, {"blocked_tools": ["a"], "allowed_tools": []}]
)
def test_a_block_list_takes_whole_names_and_no_allow_list(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _create(**fields)
