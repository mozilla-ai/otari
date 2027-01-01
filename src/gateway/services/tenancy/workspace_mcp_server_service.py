from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextlib import AbstractAsyncContextManager
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import BackgroundTasks
from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.tools_exceptions import (
    McpCheckSignInRequiredError,
    McpConnectionFlowError,
    McpConnectionSetupError,
    McpConnectionUnavailableError,
    McpServerFoldError,
    McpServerIsOrganizationsError,
    McpServerNameTakenError,
    McpSignInLinkNeedsSessionError,
    McpSignInRequiredError,
    WorkspaceMcpServerAccessDeniedError,
    WorkspaceMcpServerAlreadyExistsError,
    WorkspaceMcpServerCheckBusyError,
    WorkspaceMcpServerCheckOriginError,
    WorkspaceMcpServerGrantNotFoundError,
    WorkspaceMcpServerGrantSubjectError,
    WorkspaceMcpServerKeyNotFoundError,
    WorkspaceMcpServerLimitReachedError,
    WorkspaceMcpServerNotFoundError,
    WorkspaceMcpServerTokenRequiredError,
    WorkspaceMcpServerUnsafeUrlError,
)
from gateway.log_config import logger
from gateway.models.mcp import (
    MAX_MCP_SERVER_IDS,
    AttachedTimeBudget,
    McpServerConfig,
    ResolvedMcpServer,
    is_mcp_tool_exposed,
)
from gateway.models.tenancy import MANAGEMENT_ROLES, User
from gateway.models.tools import (
    McpCredentialMode,
    McpSharedConnection,
    WorkspaceMcpServer,
    WorkspaceMcpServerGrant,
)
from gateway.ports.growth_signal_port import GrowthAction, GrowthSignalPort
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
    McpUserConnectionRepository,
    WorkspaceMcpServerGrantRepository,
    WorkspaceMcpServerOverrideRepository,
    WorkspaceMcpServerRepository,
)
from gateway.repositories.users_repository import lock_live_users, provision_attribution_users
from gateway.schemas.tools import (
    McpConnectionCompleted,
    McpConnectionPublic,
    McpConnectionsPublic,
    McpConnectionStarted,
    McpServerConnectionPublic,
    McpServerConnectionsPublic,
    McpServerLeftOut,
)

# The module is imported as well as the names so the check is looked up at call time and a test can
# stand in for the network.
from gateway.services import mcp_stateless
from gateway.services.mcp_client import ATTACHED_CONNECT_BUDGET_S
from gateway.services.mcp_stateless import CheckFailure, McpCapacityUnavailable, ServerCheck, reads_as_pattern
from gateway.services.model_access import (
    MCP_READ_PRESET,
    clip_mcp_tool_patterns,
    expand_mcp_tool_patterns,
    is_mcp_tool_allowed,
    mcp_read_tools,
    validate_mcp_read_tools,
    validate_mcp_tool_patterns,
)
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
)
from gateway.services.tenancy import authorization
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tools import (
    AttachedMcpServerIndex,
    CompletedConnection,
    LinkSignIn,
    McpConnectionService,
    McpRevocation,
    McpServerFold,
    McpServerFoldCandidate,
    McpServerInWorkspace,
    McpServerRef,
    McpServerRequestService,
    McpSignInNeeded,
    McpSignInReason,
    McpUserTokens,
    McpWorkspaceServers,
    SignInLinkTarget,
    StoredMcpOAuthClient,
    WorkspaceMcpServerHealth,
    mcp_server_contacts,
)
from gateway.services.url_safety import UnsafeURLError, mcp_private_hosts, redact_url_secrets, validate_mcp_url

MAX_ALLOWED_TOOLS = WorkspaceMcpServerHealth.MAX_ALLOWED_TOOLS
MAX_TOOL_NAME_LENGTH = WorkspaceMcpServerHealth.MAX_TOOL_NAME_LENGTH

if TYPE_CHECKING:
    from gateway.services.api_keys import ApiKeyService, KeySummary
    from gateway.services.model_access import McpAccess

# A resolved request opens a session to every server it names, so this bounds the fan-out one
# workspace can ask of a gateway process.
MAX_MCP_SERVERS_PER_WORKSPACE = 50

MAX_OAUTH_CLIENT_ID_LENGTH = 512

_MAX_LIST_LIMIT = 1000

_PER_USER_TAKES_NO_TOKEN = "a per_user server takes no authorization_token: each user signs in with their own account"

# Sentinel for "this PATCH did not mention the token", which differs from setting it to null.
_UNSET = object()


_ONE_TOOL_LIST = "Set allowed_tools or blocked_tools, not both: send the other as null"


def _checked_blocked_tools(names: list[str] | None) -> list[str] | None:
    """A pattern is refused: the list matches whole names, so one would hide nothing."""
    patterns = [name for name in names or [] if not name.strip() or reads_as_pattern(name)]
    if patterns:
        raise ValueError(f"blocked_tools takes whole tool names, not {', '.join(map(repr, patterns))}")
    return list(dict.fromkeys(names or [])) or None


class WorkspaceMcpServerCreate(BaseModel):
    """Request body for registering a server.

    ``authorization_token`` is never stored as sent: it is encrypted with
    ``OTARI_SECRET_KEY`` and only the ciphertext is kept, the same convention
    `providers.ProviderCredential` and `OrgProviderKey` already use.
    """

    name: str = Field(min_length=1, max_length=128, description="Label for the server, unique within the workspace")
    url: str = Field(min_length=1, max_length=2048, description="Streamable HTTP MCP endpoint")
    fold_server_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_MCP_SERVER_IDS,
        description="On an organization's server: workspaces' own servers at the same URL to fold into it. Each "
        "one's rules become its workspace's settings on the new server, its id keeps working there, and it is "
        "deleted. A personal sign-in is kept where the new server is personal at its very URL and can renew it: "
        "the sign-in holds a refresh token and was made through the new server's client. The rest end",
    )
    authorization_token: str | None = Field(
        default=None,
        max_length=8192,
        description="Bearer token for the server; requires an https URL. Encrypted at rest, never returned",
    )
    purpose_hint: str | None = Field(
        default=None, max_length=2000, description="Hint prepended to the system message to help the model choose"
    )
    allowed_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None,
        max_length=MAX_ALLOWED_TOOLS,
        description="Allow-list of tool names; null exposes every tool the server offers",
    )
    blocked_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None,
        max_length=MAX_ALLOWED_TOOLS,
        description="Tool names to hide while exposing every other tool, including ones the server adds later. "
        "Not allowed beside allowed_tools",
    )
    enabled: bool = Field(default=True, description="Whether a request naming this server actually reaches it")
    everyone_tools: list[str] = Field(
        default_factory=lambda: ["*"],
        description="What every key of the workspace may call on this server: tool names, '*' for every tool, or "
        "'prefix*', or '@read' for read_tools; [] denies everyone. A grant for a key or its owner overrides it",
    )
    read_tools: list[str] | None = Field(
        default=None,
        description="The tool names a manager labeled read, which '@read' in an access rule stands for. "
        "Omit it, or send null, and the labels follow the tools the server itself marks readOnlyHint",
    )
    credential_mode: McpCredentialMode = Field(
        default=McpCredentialMode.SHARED,
        description="Whose credential a call carries: 'shared' sends one credential for every caller, "
        "authorization_token or the account a manager signs in to for everyone once the server is stored; "
        "'per_user' sends the calling user's own token, which each user gets by signing in to the server, "
        "and takes no authorization_token",
    )
    oauth_client_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_OAUTH_CLIENT_ID_LENGTH,
        description="For a server whose authorization server does not register clients on its own: "
        "the OAuth client ID a sign-in goes through. Omit it to let Otari register itself",
    )
    oauth_client_secret: str | None = Field(
        default=None,
        min_length=1,
        max_length=8192,
        description="The secret of oauth_client_id, when it has one. Encrypted at rest, never returned",
    )
    attach_by_default: bool = Field(
        default=False,
        description="Add this server to every model request from the workspace's keys, as if the request named it "
        "in mcp_server_ids. A key the server's access rules grant nothing is left without it",
    )

    @model_validator(mode="after")
    def _check_tool_patterns(self) -> WorkspaceMcpServerCreate:
        self.blocked_tools = _checked_blocked_tools(self.blocked_tools)
        if self.blocked_tools and self.allowed_tools is not None:
            raise ValueError(_ONE_TOOL_LIST)
        self.everyone_tools = validate_mcp_tool_patterns(self.everyone_tools)
        if self.read_tools is not None:
            self.read_tools = validate_mcp_read_tools(self.read_tools)
        if self.credential_mode == McpCredentialMode.PER_USER and self.authorization_token:
            raise ValueError(_PER_USER_TAKES_NO_TOKEN)
        if self.oauth_client_secret and not self.oauth_client_id:
            raise ValueError("oauth_client_secret needs oauth_client_id")
        return self


class WorkspaceMcpServerUpdate(BaseModel):
    """Partial update. Only the fields the caller sets are applied.

    ``authorization_token`` has three states rather than two, which is what a
    write-only field needs: omit it to leave the stored token alone, send
    ``""`` to clear it, send a value to rotate it. An explicit ``null`` also
    leaves it alone, matching the platform: a client that serializes its whole
    form back, with an empty token box it never filled in, must not destroy a
    token it was never shown. A new ``url`` is the exception: the stored token
    was entered for the old one, so the edit must send a token or ``""`` while
    one is stored. ``oauth_client_secret`` follows the same three
    states, and so does ``oauth_client_id``, where ``""`` goes back to letting
    Otari register itself.

    Changing ``credential_mode``, the URL, or the OAuth client ends every
    sign-in to the server, each user's own and the shared account: the tokens
    were issued for the server and the client as they were. Setting a token on
    a shared server ends its shared account too, since a server sends one
    credential.
    """

    # ``None`` is this schema's not-sent marker and the validator refuses it, so
    # ``SkipJsonSchema[None]`` keeps the spec from advertising ``null``.
    name: Annotated[str, Field(min_length=1, max_length=128)] | SkipJsonSchema[None] = None
    url: Annotated[str, Field(min_length=1, max_length=2048)] | SkipJsonSchema[None] = None
    authorization_token: str | None = Field(default=None, max_length=8192)
    purpose_hint: str | None = Field(default=None, max_length=2000)
    allowed_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None, max_length=MAX_ALLOWED_TOOLS
    )
    blocked_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None,
        max_length=MAX_ALLOWED_TOOLS,
        description="Tool names to hide while exposing every other tool; null or [] blocks none. To switch between "
        "this and allowed_tools, send the other as null",
    )
    enabled: bool | SkipJsonSchema[None] = None
    everyone_tools: list[str] | SkipJsonSchema[None] = None
    read_tools: list[str] | None = Field(
        default=None,
        description="The tool names a manager labeled read. An explicit null goes back to following the tools "
        "the server marks readOnlyHint; omit it to leave the labels as they are",
    )
    credential_mode: McpCredentialMode | SkipJsonSchema[None] = None
    oauth_client_id: str | None = Field(default=None, max_length=MAX_OAUTH_CLIENT_ID_LENGTH)
    oauth_client_secret: str | None = Field(default=None, max_length=8192)
    attach_by_default: bool | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _reject_explicit_nulls(self) -> WorkspaceMcpServerUpdate:
        """``None`` is the not-sent marker; a ``NOT NULL`` violation would raise the same
        ``IntegrityError`` as the unique index and read as a name collision.
        """
        nulled = [
            field
            for field in (
                "name",
                "url",
                "enabled",
                "everyone_tools",
                "credential_mode",
                "attach_by_default",
            )
            if field in self.model_fields_set and getattr(self, field) is None
        ]
        if nulled:
            raise ValueError(f"{', '.join(nulled)} cannot be null; omit the field to leave it unchanged")
        if self.blocked_tools is not None:
            self.blocked_tools = _checked_blocked_tools(self.blocked_tools)
        if self.everyone_tools is not None:
            self.everyone_tools = validate_mcp_tool_patterns(self.everyone_tools)
        if self.read_tools is not None:
            self.read_tools = validate_mcp_read_tools(self.read_tools)
        return self


class WorkspaceMcpServerCheckRequest(BaseModel):
    """Connection details to check without storing them, for a form to test before it saves.

    ``server_id`` names a stored server whose credential stands in when
    ``authorization_token`` is omitted, so an edit form can test the server's
    own URL with a token it was never shown. The credential is only sent to
    that URL, not to a new path on the same host. ``""`` checks with no token at all.
    """

    url: str = Field(min_length=1, max_length=2048, description="Streamable HTTP MCP endpoint")
    authorization_token: str | None = Field(
        default=None, max_length=8192, description="Bearer token; omit to use the stored server's, if any"
    )
    allowed_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None, max_length=MAX_ALLOWED_TOOLS, description="The allow-list to report the catalog against"
    )
    blocked_tools: list[Annotated[str, Field(max_length=MAX_TOOL_NAME_LENGTH)]] | None = Field(
        default=None, max_length=MAX_ALLOWED_TOOLS, description="The block-list to report the catalog against"
    )
    server_id: uuid.UUID | None = Field(
        default=None, description="A stored server whose credential to use, when `url` is that server's own URL"
    )


McpCallerAccess = Literal["all", "read", "some", "none"]


class McpSharedAccountPublic(BaseModel):
    """The account a manager signed in to for everyone on a shared server. Never carries a token."""

    signed_in_by: str | None = Field(
        description="The name, or else the email, of the dashboard account that signed in; null once it is gone"
    )
    signed_in_at: str
    renewable: bool = Field(
        description="Whether Otari can renew the token on its own; false means signing in again once it expires"
    )


def _needs_setup(server: WorkspaceMcpServer, *, has_account: bool) -> bool:
    if server.credential_mode != McpCredentialMode.SHARED or server.encrypted_token is not None or has_account:
        return False
    return (server.health or {}).get("error") == CheckFailure.UNAUTHORIZED


def _caller_access(
    server: WorkspaceMcpServer, tools: Sequence[str], view: McpServerInWorkspace | None = None
) -> McpCallerAccess:
    enabled = server.enabled if view is None else view.enabled
    if not enabled or not tools or server.allowed_tools == []:
        return "none"
    limit = None if view is None else view.tool_limit
    if limit is None and server.allowed_tools is None and not server.blocked_tools:
        if "*" in tools:
            return "all"
        return "read" if list(tools) == [MCP_READ_PRESET] else "some"
    read_tools = _read_tools(server)
    reached = expand_mcp_tool_patterns(tools, read_tools)
    for ceiling in (limit, server.allowed_tools):
        if ceiling is not None:
            reached = clip_mcp_tool_patterns(reached, ceiling)
    reached = [pattern for pattern in reached if pattern not in (server.blocked_tools or ())]
    if not reached:
        return "none"
    if "*" in reached:
        return "some" if server.blocked_tools else "all"
    if list(tools) == [MCP_READ_PRESET] or (read_tools and set(reached) == set(read_tools)):
        return "read"
    return "some"


class McpServerWorkspaceSettings(BaseModel):
    """One workspace's settings on its organization's server, and whether the workspace reaches it."""

    reached: bool = Field(
        description="The workspace's requests reach the server: neither the organization nor the workspace turned it "
        "off here, and the server itself is on"
    )
    enabled: bool = Field(description="The workspace's own switch")
    everyone_tools: list[str] | None = Field(
        description="What every key of the workspace may call; null takes the server's own"
    )
    attach_by_default: bool | None = Field(description="Whether the workspace attaches it; null takes the server's own")
    organization_tools: list[str] | None = Field(
        description="The organization's limit for the workspace, which caps every rule set here; null sets none"
    )

    @classmethod
    def of(cls, view: McpServerInWorkspace) -> McpServerWorkspaceSettings:
        override = view.override
        return cls(
            reached=view.visible,
            enabled=override is None or override.enabled,
            everyone_tools=None
            if override is None or override.everyone_tools is None
            else list(override.everyone_tools),
            attach_by_default=None if override is None else override.attach_by_default,
            organization_tools=None
            if override is None or override.organization_tools is None
            else list(override.organization_tools),
        )


class WorkspaceMcpServerSettingsUpdate(BaseModel):
    """A change to a workspace's own settings on its organization's server. A field left out keeps what is stored."""

    enabled: bool | SkipJsonSchema[None] = Field(
        default=None, description="The workspace's own switch: false turns the server off for this workspace"
    )
    everyone_tools: list[str] | None = Field(
        default=None,
        description="Tool patterns every key of the workspace may call; [] denies everyone; null takes the server's",
    )
    attach_by_default: bool | None = Field(
        default=None, description="Whether every request of the workspace gets the server; null takes the server's"
    )

    @model_validator(mode="after")
    def _check(self) -> WorkspaceMcpServerSettingsUpdate:
        if "enabled" in self.model_fields_set and self.enabled is None:
            raise ValueError("enabled cannot be null; omit the field to leave it unchanged")
        if self.everyone_tools is not None:
            self.everyone_tools = validate_mcp_tool_patterns(self.everyone_tools)
        return self

    def changes(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.model_fields_set}


class McpServerFoldCandidates(BaseModel):
    """The workspaces' own servers an organization's server could take the place of, and what that would do."""

    data: list[McpServerFoldCandidate]


class McpServerFoldLookup(BaseModel):
    """Which workspaces' copies to list: those of a new server at ``url``, or of the server ``server_id`` names."""

    url: str | None = Field(
        default=None, min_length=1, max_length=2048, description="The URL of the server to add; not sent with server_id"
    )
    credential_mode: McpCredentialMode = Field(
        default=McpCredentialMode.SHARED, description="How the new server signs in, when no server_id is given"
    )
    with_token: bool = Field(
        default=False, description="The new server is added with a token of its own, when no server_id is given"
    )
    server_id: uuid.UUID | None = Field(
        default=None, description="The server about to be made the organization's, whose own URL is matched, if any"
    )


class McpServerPromote(BaseModel):
    """Making a workspace's own server its organization's."""

    fold_server_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_MCP_SERVER_IDS,
        description="Other workspaces' own servers at the same URL to fold into it, as for a new organization server",
    )


class WorkspaceMcpServerPublic(BaseModel):
    """The API-facing shape. Never carries the token, only whether one is set.

    No ``last4``-style prefix either, unlike `OrgProviderKeyPublic`: a provider
    key's last four digits let an operator match a stored key against the one
    in their provider's console, and there is no equivalent workflow for an MCP
    bearer token.
    """

    id: uuid.UUID
    workspace_id: uuid.UUID | None = Field(description="The workspace that owns the server; null for an organization's")
    scope: Literal["workspace", "organization"] = Field(
        description="Who owns the server: one workspace, or its organization"
    )
    name: str
    url: str
    purpose_hint: str | None
    allowed_tools: list[str] | None
    blocked_tools: list[str] | None = Field(
        description="Tool names hidden while every other tool is exposed, including ones the server adds later; "
        "null when none are. Never set beside allowed_tools"
    )
    enabled: bool
    everyone_tools: list[str] = Field(description="What every key of the workspace may call; [] denies everyone")
    read_tools: list[str] = Field(
        description="The tool names '@read' stands for: a manager's labels, or until one edits them the tools "
        "the server marked readOnlyHint when its tools were first listed. A later listing never adds to them"
    )
    read_tools_from_server: bool = Field(
        description="True while no manager has edited read_tools, so they are the readOnlyHint of the "
        "server's first listing"
    )
    has_token: bool
    credential_mode: McpCredentialMode = Field(
        description="'shared': one workspace credential for every caller. 'per_user': each user's own connection"
    )
    shared_account: McpSharedAccountPublic | None = Field(
        default=None,
        description="On a shared server: the account a manager signed in to for everyone, which every call "
        "carries in place of a token; null when it has none",
    )
    connected_users: int | None = Field(
        default=None,
        description="On a per_user server, for a caller who may manage the workspace: how many users have "
        "connected their own account. Null on a shared server, and for a caller who may not manage",
    )
    needs_setup: bool = Field(
        default=False,
        description="A shared server with no token and no shared account, whose server asked for a credential "
        "when last reached. Requests skip it, as they skip a disabled server, until it has one",
    )
    oauth_client_id: str | None = Field(
        description="The OAuth client ID a manager supplied for sign-ins; null when Otari registers itself"
    )
    has_oauth_client_secret: bool
    attach_by_default: bool = Field(
        description="Whether every model request from the workspace's keys gets this server without naming it"
    )
    health: WorkspaceMcpServerHealth | None = Field(
        description="What the gateway last learned by talking to the server, from a check or from a real request; "
        "null until either has happened"
    )
    caller_access: McpCallerAccess | None = Field(
        default=None,
        description="On a read of one server or of the list: what the access rules give the caller's own user. "
        "'all' every tool, 'read' the read tools only, 'some' a named subset, 'none' nothing. "
        "A key with a rule of its own can differ",
    )
    in_workspace: McpServerWorkspaceSettings | None = Field(
        default=None,
        description="On an organization's server read through a workspace: that workspace's own settings on it, "
        "and the organization's limit there. The fields above are the organization's definition",
    )
    created_at: str
    updated_at: str

    @classmethod
    def from_model(
        cls,
        server: WorkspaceMcpServer,
        *,
        redact_url: bool = False,
        caller_tools: Sequence[str] | None = None,
        shared_account: McpSharedAccountPublic | None = None,
        connected_users: int | None = None,
        view: McpServerInWorkspace | None = None,
    ) -> WorkspaceMcpServerPublic:
        """``redact_url`` masks a credential in a URL for non-managers; a manager sees it as stored,
        or the edit form would save the mask.
        """
        client = McpConnectionService.stored_oauth_client(server)
        own_client = client if client is not None and not client.dynamic else None
        return cls(
            id=server.id,
            workspace_id=server.workspace_id,
            scope="workspace" if server.workspace_id is not None else "organization",
            name=server.name,
            url=redact_url_secrets(server.url) if redact_url else server.url,
            purpose_hint=server.purpose_hint,
            allowed_tools=server.allowed_tools,
            blocked_tools=server.blocked_tools,
            enabled=server.enabled,
            everyone_tools=server.everyone_tools,
            read_tools=_read_tools(server),
            read_tools_from_server=server.read_tools is None,
            has_token=server.encrypted_token is not None,
            credential_mode=McpCredentialMode(server.credential_mode),
            shared_account=shared_account,
            connected_users=connected_users,
            needs_setup=_needs_setup(server, has_account=shared_account is not None),
            oauth_client_id=own_client.client_id if own_client is not None else None,
            has_oauth_client_secret=own_client is not None and own_client.encrypted_secret is not None,
            attach_by_default=server.attach_by_default,
            health=WorkspaceMcpServerHealth.model_validate(server.health) if server.health is not None else None,
            caller_access=None if caller_tools is None else _caller_access(server, caller_tools, view),
            in_workspace=McpServerWorkspaceSettings.of(view) if view is not None and view.of_organization else None,
            created_at=server.created_at.isoformat(),
            updated_at=server.updated_at.isoformat(),
        )


class WorkspaceMcpServersPublic(BaseModel):
    data: list[WorkspaceMcpServerPublic]
    count: int
    sign_in_unavailable: str | None = Field(
        default=None,
        description="Why this deployment cannot sign anyone in to an MCP server yet, in words for a workspace "
        "admin: a server in personal-accounts mode cannot be added, and nobody can sign in for everyone. "
        "Null when sign-ins work.",
    )


MAX_GRANTS_PER_SERVER = 1000
"""Grants one server may hold. Bounds the access list a page reads, and what a request's resolve scans."""

McpAccessDecider = Literal["key", "user", "everyone", "server", "organization"]


class WorkspaceMcpServerGrantPublic(BaseModel):
    """One exception to a server's ``everyone_tools``: for a key, or for a user and so every key they own."""

    id: uuid.UUID
    subject: Literal["key", "user"]
    api_key_id: str | None = Field(description="The key a key grant names; null on a user's grant")
    key_name: str | None = None
    key_active: bool | None = Field(default=None, description="Whether a key grant's key is active")
    user_id: str | None = Field(description="The user a grant names, or the owner of a key grant's key")
    tools: list[str] = Field(
        description="Tool patterns: names, '*', 'prefix*' or '@read' for the server's read_tools; [] denies"
    )
    created_at: str
    updated_at: str


class WorkspaceMcpServerAccess(BaseModel):
    """A stored server's access list: what everyone may call, and the exceptions for keys and users.

    A key's own grant decides over its owner's, and either decides over ``everyone_tools``. The
    server's ``allowed_tools`` or ``blocked_tools`` is a ceiling over all of them.
    """

    everyone_tools: list[str]
    grants: list[WorkspaceMcpServerGrantPublic]


class WorkspaceMcpServerGrantsCreate(BaseModel):
    """Grant the same tools to several keys and users at once; a subject that already has a grant gets these tools."""

    api_key_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(default_factory=list, max_length=500)
    user_ids: list[Annotated[str, Field(min_length=1, max_length=255)]] = Field(default_factory=list, max_length=500)
    tools: list[str] = Field(
        description="Tool patterns: names, '*', 'prefix*' or '@read' for the server's read_tools; [] denies"
    )

    @model_validator(mode="after")
    def _check(self) -> WorkspaceMcpServerGrantsCreate:
        if not self.api_key_ids and not self.user_ids:
            raise ValueError("name at least one key in api_key_ids or one user in user_ids")
        self.api_key_ids = list(dict.fromkeys(self.api_key_ids))
        self.user_ids = list(dict.fromkeys(self.user_ids))
        self.tools = validate_mcp_tool_patterns(self.tools)
        return self


class WorkspaceMcpServerGrantUpdate(BaseModel):
    """New tools for one grant."""

    tools: list[str] = Field(
        description="Tool patterns: names, '*', 'prefix*' or '@read' for the server's read_tools; [] denies"
    )

    @model_validator(mode="after")
    def _check(self) -> WorkspaceMcpServerGrantUpdate:
        self.tools = validate_mcp_tool_patterns(self.tools)
        return self


class WorkspaceMcpServerAccessCheck(BaseModel):
    """Whether one key may call one tool on a server, and which rule says so."""

    allowed: bool
    decided_by: McpAccessDecider = Field(
        description="The key's own grant, its owner's, the server's everyone_tools, the server itself "
        "(disabled, or its allowed_tools or blocked_tools leaves the tool out), or on an organization's "
        "server the organization's limit for the workspace"
    )
    grant_id: uuid.UUID | None = Field(description="The deciding grant, when a grant decided")
    tools: list[str] = Field(
        description="The deciding rule's tool patterns; the server's allowed_tools when it decided, "
        "and [] when its blocked_tools did"
    )


class WorkspaceMcpServerKeyAccess(BaseModel):
    """What one key reaches on one stored server, and which rule decides it."""

    server_id: uuid.UUID
    name: str
    enabled: bool
    decided_by: Literal["key", "user", "everyone"]
    grant_id: uuid.UUID | None
    tools: list[str] = Field(description="The deciding rule's tool patterns; [] means the key cannot reach the server")
    allowed_tools: list[str] | None = Field(description="The server's own ceiling; null exposes every tool")
    blocked_tools: list[str] | None = Field(
        default=None, description="Tools the server hides whatever the rule says; null hides none"
    )
    read_tools: list[str] = Field(
        default_factory=list, description="The server's tools labeled read, which '@read' in tools stands for"
    )
    organization_tools: list[str] | None = Field(
        default=None,
        description="On an organization's server, its limit for this workspace, which caps every rule; null sets none",
    )


class McpToolSummary(BaseModel):
    """One tool of a server: its name and, where the server described it, the first line of that description."""

    name: str
    description: str | None = Field(default=None, description="Untrusted text the server wrote; null when it has none")
    read_only: bool = Field(default=False, description="Whether the tool is one of the server's read tools")


class WorkspaceMcpServerMyTools(BaseModel):
    """The tools the caller may use on one server, under the access rules that apply to them.

    The rule is the caller's own: their user's grant, else the server's ``everyone_tools``. A key
    with a grant of its own can reach more or less than this.
    """

    server_id: uuid.UUID
    decided_by: Literal["user", "everyone", "server"] = Field(
        description="The caller's own grant, the server's everyone_tools, or the server itself when it is disabled"
    )
    access: Literal["all", "some", "none"] = Field(
        description="'all' when the rule admits every tool the server offers, 'none' when it admits nothing"
    )
    known: bool = Field(
        description="Whether the server's tool list is known: from its last passing check, or listed just now "
        "with the caller's own connection to a per-user server"
    )
    checked_at: str | None = Field(description="When the tool list was read; null when it is not known")
    tools: list[McpToolSummary] = Field(
        description="The tools the caller may use, in the server's order; empty when not known"
    )


class McpServerSummary(BaseModel):
    """A stored server as a caller sees it: enough to name it in ``mcp_server_ids``, never its URL or token."""

    id: uuid.UUID
    name: str
    purpose_hint: str | None
    sign_in_required: bool = Field(
        default=False,
        description="The server sends each user's own credential and this key's user has not signed in to it, "
        "so a call is refused with mcp_sign_in_required until they do",
    )
    sign_in_url: str | None = Field(
        default=None,
        description="With sign_in_required: a link that starts this key's user's own sign-in to the server, "
        "working for 30 minutes",
    )


_NO_USER_DETAIL = (
    "This server signs each person in with their own account. This API key was created without a user, "
    "so it has nobody to sign in as. Use a key created for a user to reach this server."
)


def _own_client(client_id: str | None, client_secret: str | None) -> dict[str, object] | None:
    if not client_id:
        return None
    return StoredMcpOAuthClient(
        client_id=client_id, encrypted_secret=_encrypted(client_secret) if client_secret else None
    ).model_dump()


def _edited_client(
    current: StoredMcpOAuthClient | None, client_id: object, client_secret: object, *, moves_url: bool = False
) -> tuple[dict[str, object] | None, bool, bool]:
    """Each field is left alone when omitted or null, cleared by ``""``, set by a value; an edit
    that ``moves_url`` keeps no stored secret.
    """
    stored = current if current is not None and not current.dynamic else None
    own = stored.model_copy(update={"encrypted_secret": None}) if moves_url and stored is not None else stored
    target_id = own.client_id if own is not None else None
    if isinstance(client_id, str):
        target_id = client_id or None
    if target_id is None:
        if isinstance(client_secret, str) and client_secret:
            raise McpConnectionSetupError("oauth_client_secret needs oauth_client_id")
        return None, stored is not None, stored is not None
    same_client = own is not None and own.client_id == target_id
    encrypted_secret = own.encrypted_secret if own is not None and same_client else None
    if isinstance(client_secret, str):
        encrypted_secret = _encrypted(client_secret) if client_secret else None
    edited = StoredMcpOAuthClient(client_id=target_id, encrypted_secret=encrypted_secret)
    return edited.model_dump(), edited != stored, not same_client


@dataclasses.dataclass(frozen=True, slots=True)
class McpSignInLinkPreview:
    server_name: str
    server_host: str
    user_label: str
    opened_as: str | None
    other_user: bool
    needs_session: bool = False


class WorkspaceMcpConnectionEligibility:
    """Takes the workspace lock a member's removal takes and the user row lock a user's deletion
    takes, so a finishing sign-in and a removal serialize.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        workspaces: WorkspaceRepository,
        members: WorkspaceMemberRepository,
        organization_members: OrganizationMemberRepository,
        accounts: UserRepository,
    ) -> None:
        self._uow = uow
        self._workspaces = workspaces
        self._members = members
        self._organization_members = organization_members
        self._accounts = accounts

    async def hold(self, workspace_id: uuid.UUID) -> None:
        await self._workspaces.lock(workspace_id)

    async def may_connect(self, workspace_id: uuid.UUID, user_id: str) -> bool:
        """A request-plane user that is no dashboard account belongs to no workspace, so only its
        deletion ends its connections.
        """
        if user_id not in await lock_live_users(self._uow, [user_id]):
            return False
        try:
            identity = uuid.UUID(user_id)
        except ValueError:
            return True
        if str(identity) != user_id:
            return True
        # A UUID-shaped id with no account behind it is a request-plane user like any other.
        if not await self._accounts.get_by_ids([identity]):
            return True
        workspace = await self._workspaces.get(workspace_id)
        if workspace is None:
            return False
        # Locked as read: an organization's removal of the person changes these rows without the
        # workspace lock and must wait for this sign-in or be seen by it.
        role = await self._organization_members.active_role(workspace.organization_id, identity, lock=True)
        if role is None:
            return False
        if role in MANAGEMENT_ROLES:
            return True
        return bool(await self._members.get_active_pairs([workspace_id], [identity], lock=True))

    async def organization_of(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        return await self._workspaces.get_organization_id(workspace_id)

    async def may_manage_organization(self, organization_id: uuid.UUID, identity_id: uuid.UUID) -> bool:
        managers = await self._organization_members.active_with_roles(
            organization_id, {identity_id}, MANAGEMENT_ROLES, lock=True
        )
        return identity_id in managers

    async def may_manage(self, workspace_id: uuid.UUID, identity_id: uuid.UUID) -> bool:
        membership = await self._members.get_active_by_workspace_and_user(workspace_id, identity_id)
        if membership is not None and membership.role in MANAGEMENT_ROLES:
            return True
        workspace = await self._workspaces.get(workspace_id)
        if workspace is None:
            return False
        managers = await self._organization_members.active_with_roles(
            workspace.organization_id, {identity_id}, MANAGEMENT_ROLES, lock=True
        )
        return identity_id in managers


async def _validate_url(url: str, *, has_token: bool) -> None:
    """Checked at write to catch mistakes and again on the request path
    (`services/tools/_mcp_admission.py`), which holds when DNS moves under a URL that was safe
    when stored.
    """
    try:
        await validate_mcp_url(url, has_authorization_token=has_token, private_hosts=mcp_private_hosts())
    except UnsafeURLError as exc:
        raise WorkspaceMcpServerUnsafeUrlError(str(exc)) from exc


def _read_tools(server: WorkspaceMcpServer) -> list[str]:
    return mcp_read_tools(server.read_tools, server.read_tools_hinted)


def _encrypted(token: str) -> str:
    try:
        return encrypt_secret(token)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("MCP server authorization tokens") from None


def _stored_token(server: WorkspaceMcpServer) -> str | None:
    return decrypt_secret(server.encrypted_token) if server.encrypted_token else None


def _connect(url: str, token: str | None, *, server_id: uuid.UUID | None = None) -> Awaitable[ServerCheck]:
    """Looked up at call time so a test can stand in for the network."""
    return mcp_stateless.check_stored_server(
        ResolvedMcpServer(id=server_id or uuid.uuid4(), name="check", url=url, authorization_token=token)
    )


class _NoCredential: ...


_UNREADABLE = _NoCredential()


async def _check_credential(
    server: WorkspaceMcpServer, tokens: McpUserTokens, user_id: str
) -> str | None | _NoCredential:
    try:
        if server.credential_mode == McpCredentialMode.PER_USER:
            return await tokens.token_for(server, user_id)
        return _stored_token(server)
    except (SecretDecryptionError, SecretBoxUnavailableError, McpConnectionUnavailableError):
        return _UNREADABLE


async def _check(server: WorkspaceMcpServer, token: str | None | _NoCredential) -> ServerCheck:
    """The same order the request path takes: a token that will not decrypt and a URL no longer safe
    each stop the check before anything is sent.
    """
    if isinstance(token, _NoCredential):
        return ServerCheck(tool_names=[], failure=CheckFailure.CREDENTIALS_UNAVAILABLE)
    try:
        await validate_mcp_url(server.url, has_authorization_token=token is not None, private_hosts=mcp_private_hosts())
    except UnsafeURLError:
        return ServerCheck(tool_names=[], failure=CheckFailure.UNSAFE_URL)
    return await _connect(server.url, token, server_id=server.id)


async def resolve_workspace_mcp_servers(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    server_ids: list[uuid.UUID],
    access: McpAccess,
    tokens: McpUserTokens | None = None,
) -> list[McpServerConfig]:
    """An id naming no server in this workspace, or one ``access`` grants nothing on, raises the
    same not-found, so there is no cross-tenant oracle.
    """
    resolved = await _resolve_for_request(
        db, workspace_id=workspace_id, server_ids=server_ids, attach=False, access=access, tokens=tokens, defer=False
    )
    return resolved.servers


@dataclasses.dataclass(frozen=True, slots=True)
class RequestMcpServers:
    servers: list[McpServerConfig] = dataclasses.field(default_factory=list)
    sign_in: list[McpSignInNeeded] = dataclasses.field(default_factory=list)


async def _resolve_for_request(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    server_ids: list[uuid.UUID],
    attach: bool,
    access: McpAccess,
    tokens: McpUserTokens | None,
    defer: bool,
) -> RequestMcpServers:
    if not server_ids and not attach:
        return RequestMcpServers()
    tokens = tokens or McpUserTokens(McpUserConnectionRepository(db))

    organization_id = await WorkspaceRepository(db).get_organization_id(workspace_id)
    if organization_id is None:
        if server_ids:
            raise WorkspaceMcpServerNotFoundError(server_ids[0])
        return RequestMcpServers()
    seen, names = await _mcp_views(db).for_request(workspace_id, organization_id, server_ids, attached=attach)
    by_id = {view.id: view.row for view in seen}
    in_workspace = {view.id: view for view in seen}

    patterns = {view.id: view.patterns_for(access) for view in seen}
    # Only a deferring caller is told a per-user server needs a user it lacks; the others get a 404
    # naming the id the caller sent.
    missing = [
        given
        for given, server_id in names.items()
        if server_id not in by_id or not patterns[server_id] or (not defer and _needs_a_user(by_id[server_id], access))
    ]
    if missing:
        raise WorkspaceMcpServerNotFoundError(missing[0])
    named = list(dict.fromkeys(names.values()))
    attached = [
        view.id
        for view in seen
        if view.attach_by_default and view.id not in named and patterns[view.id] and not _needs_a_user(view.row, access)
    ]
    cooling = [server_id for server_id in attached if WorkspaceMcpServerHealth.cooling_down(by_id[server_id].health)]
    for server_id in cooling:
        logger.info("Attached MCP server left out while it cools down after failing server_id=%s", server_id)
    attached = [server_id for server_id in attached if server_id not in cooling]

    budget = AttachedTimeBudget(ATTACHED_CONNECT_BUDGET_S)
    # Every row is read before any token: reading one may release the session, and a release whose
    # commit fails rolls back, expiring the rows still to come.
    planned: list[tuple[McpServerConfig, McpServerRef | None, McpSignInNeeded]] = []
    accounts: dict[uuid.UUID, tuple[McpServerRef, bool]] = {}
    for server_id in named + attached:
        row = by_id[server_id]
        if not in_workspace[server_id].enabled:
            continue
        granted = patterns[server_id]
        per_user = row.credential_mode == McpCredentialMode.PER_USER
        try:
            shared_token = None if per_user else _stored_token(row)
        except (SecretDecryptionError, SecretBoxUnavailableError):
            if server_id in named:
                raise
            _leave_out_unreadable(row.id)
            continue
        if not per_user and shared_token is None:
            accounts[row.id] = (McpServerRef.of(row), _needs_setup(row, has_account=False))
        config = McpServerConfig(
            name=row.name,
            url=row.url,
            authorization_token=shared_token,
            renew_token=_renewer(row, access, tokens),
            purpose_hint=row.purpose_hint,
            allowed_tools=row.allowed_tools,
            blocked_tools=row.blocked_tools,
            caller_tool_patterns=None if "*" in granted else granted,
            caller_access_source=f"mcp_{access.decide(row.id, in_workspace[server_id].everyone_tools)[0]}",
            stored_server_id=str(row.id),
            credential_mode=row.credential_mode,
            attached=server_id not in named,
            attached_budget=budget if server_id not in named else None,
        )
        need = McpSignInNeeded(
            server_id=row.id,
            name=row.name,
            purpose_hint=row.purpose_hint,
            user_id=access.user_id,
            reason=McpSignInReason.NOT_SIGNED_IN if access.user_id else McpSignInReason.NO_USER,
            attached=config.attached,
        )
        planned.append((config, McpServerRef.of(row) if per_user else None, need))

    resolved = RequestMcpServers()
    for config, ref, need in planned:
        bound: AbstractAsyncContextManager[None] | None = None
        if config.attached and (ref is not None or need.server_id in accounts):
            bound = budget.spend()
        if ref is not None:
            try:
                if access.user_id is None:
                    raise WorkspaceMcpServerNotFoundError(need.server_id)
                if bound is None:
                    config.authorization_token = await tokens.token_for(ref, access.user_id)
                else:
                    async with bound:
                        config.authorization_token = await tokens.token_for(ref, access.user_id)
            except TimeoutError:
                if bound is None:
                    raise
                resolved.sign_in.append(dataclasses.replace(need, reason=McpSignInReason.RENEWAL_FAILED))
                continue
            except (McpSignInRequiredError, WorkspaceMcpServerNotFoundError):
                if not defer:
                    raise
                resolved.sign_in.append(need)
                continue
            except McpConnectionUnavailableError:
                if not defer:
                    raise
                resolved.sign_in.append(dataclasses.replace(need, reason=McpSignInReason.RENEWAL_FAILED))
                continue
            except (SecretDecryptionError, SecretBoxUnavailableError):
                if not config.attached:
                    raise
                _leave_out_unreadable(need.server_id)
                continue
        elif need.server_id in accounts:
            shared_ref, unset = accounts[need.server_id]
            try:
                if bound is None:
                    account = await tokens.shared_account_for(shared_ref)
                else:
                    async with bound:
                        account = await tokens.shared_account_for(shared_ref)
            except TimeoutError:
                if bound is None:
                    raise
                logger.warning(
                    "Attached MCP server left out: its token was not renewed in time server_id=%s", need.server_id
                )
                continue
            except (SecretDecryptionError, SecretBoxUnavailableError, McpConnectionUnavailableError):
                if not config.attached:
                    raise
                _leave_out_unreadable(need.server_id)
                continue
            if account is not None:
                config.authorization_token, generation = account
                config.renew_token = _shared_renewer(tokens, shared_ref, generation)
            elif unset:
                continue
        resolved.servers.append(config)
    return resolved


def _leave_out_unreadable(server_id: uuid.UUID) -> None:
    """A named server fails the request, since connecting without the credential would be
    unauthenticated; an attached one would fail every request.
    """
    logger.error("Attached MCP server left out: a stored credential will not decrypt server_id=%s", server_id)


def _needs_a_user(row: WorkspaceMcpServer, access: McpAccess | None) -> bool:
    return row.credential_mode == McpCredentialMode.PER_USER and (access is None or access.user_id is None)


def _shared_renewer(tokens: McpUserTokens, ref: McpServerRef, generation: str) -> Callable[[str], Awaitable[str]]:
    """Only ever the account it resolved: a sign-in to another account while the call waits would
    otherwise hand that account's token to a call resolved for the earlier one.
    """

    async def renew(rejected: str) -> str:
        token, renewed_for = await tokens.renew_rejected_shared(ref, rejected)
        if renewed_for != generation:
            logger.info("MCP shared token withheld reason=account_replaced server_id=%s", ref.id)
            raise McpConnectionUnavailableError(ref.id)
        return token

    return renew


def _renewer(
    row: WorkspaceMcpServer, access: McpAccess | None, tokens: McpUserTokens
) -> Callable[[str], Awaitable[str]] | None:
    if row.credential_mode != McpCredentialMode.PER_USER or access is None or access.user_id is None:
        return None
    # A copy: the call runs after the request's session may have been released, which can expire the
    # row.
    return partial(tokens.renew_rejected, McpServerRef.of(row), access.user_id)


async def _caller_token(ref: McpServerRef, access: McpAccess | None, tokens: McpUserTokens) -> str:
    if access is None or access.user_id is None:
        raise WorkspaceMcpServerNotFoundError(ref.id)
    return await tokens.token_for(ref, access.user_id)


async def resolve_workspace_mcp_server(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    server_id: uuid.UUID,
    access: McpAccess | None = None,
    tokens: McpUserTokens | None = None,
) -> ResolvedMcpServer | None:
    """With ``access``, a disabled or ungranted server is refused before token decryption, so a bad
    token cannot reveal it to a caller without access.
    """
    organization_id = await WorkspaceRepository(db).get_organization_id(workspace_id)
    if organization_id is None:
        return None
    seen, _ = await _mcp_views(db).for_request(workspace_id, organization_id, [server_id], attached=False)
    if not seen:
        return None
    view = seen[0]
    row = view.row
    if access is not None:
        if not view.enabled:
            return None
        if not view.patterns_for(access):
            raise WorkspaceMcpServerAccessDeniedError(
                row.id, name=row.name, decided_by=f"mcp_{view.refused_by(access)}"
            )
    if _needs_a_user(row, access):
        return None
    per_user = row.credential_mode == McpCredentialMode.PER_USER
    tokens = tokens or McpUserTokens(McpUserConnectionRepository(db))
    # Read in full before the token: reading a per-user one may release the session and expire the
    # row.
    resolved = ResolvedMcpServer(
        id=row.id,
        name=row.name,
        url=row.url,
        authorization_token=None if per_user else _stored_token(row),
        renew_token=_renewer(row, access, tokens),
        # A user's token changes at every renewal, which is not a change to the server's
        # configuration.
        credential_revision=McpCredentialMode.PER_USER if per_user else None,
        credential_mode=row.credential_mode,
        enabled=view.enabled,
        everyone_tools=view.everyone_tools,
        read_tools=view.read_tools,
        tool_limit=view.tool_limit,
        purpose_hint=row.purpose_hint,
        allowed_tools=row.allowed_tools,
        blocked_tools=row.blocked_tools,
    )
    ref, unset = McpServerRef.of(row), _needs_setup(row, has_account=False)
    if per_user:
        resolved.authorization_token = await _caller_token(ref, access, tokens)
    elif resolved.authorization_token is None:
        account = await tokens.shared_account_for(ref)
        if account is not None:
            resolved.authorization_token, generation = account
            resolved.renew_token = _shared_renewer(tokens, ref, generation)
            # The account's token changes at every renewal, which changes nothing an application
            # authorized; a manager signing in to another account does.
            resolved.credential_revision = f"shared_account:{generation}"
        elif unset and access is not None:
            return None
    return resolved


async def list_reachable_mcp_servers(
    db: AsyncSession, *, workspace_id: uuid.UUID, access: McpAccess, tokens: McpUserTokens | None = None
) -> list[McpServerSummary]:
    reachable = [
        view.row
        for view in await _enabled_in_workspace(db, workspace_id)
        if view.patterns_for(access) and not _needs_a_user(view.row, access)
    ]
    per_user = [row.id for row in reachable if row.credential_mode == McpCredentialMode.PER_USER]
    tokens = tokens or McpUserTokens(McpUserConnectionRepository(db))
    connected = await tokens.connected(access.user_id, per_user)
    unset = [row.id for row in reachable if _needs_setup(row, has_account=False)]
    with_account = await tokens.with_shared_account(unset)
    reachable = [row for row in reachable if row.id not in unset or row.id in with_account]
    return [
        McpServerSummary(
            id=row.id,
            name=row.name,
            purpose_hint=row.purpose_hint,
            sign_in_required=row.id in per_user and row.id not in connected,
        )
        for row in reachable
    ]


def _mcp_views(db: AsyncSession) -> McpWorkspaceServers:
    return McpWorkspaceServers(
        WorkspaceMcpServerRepository(db), WorkspaceMcpServerOverrideRepository(db), McpServerAliasRepository(db)
    )


async def _enabled_in_workspace(db: AsyncSession, workspace_id: uuid.UUID) -> list[McpServerInWorkspace]:
    organization_id = await WorkspaceRepository(db).get_organization_id(workspace_id)
    if organization_id is None:
        return []
    return await _mcp_views(db).enabled(workspace_id, organization_id)


async def _grant_or_404(
    repository: WorkspaceMcpServerGrantRepository, server_id: uuid.UUID, grant_id: uuid.UUID, workspace_id: uuid.UUID
) -> WorkspaceMcpServerGrant:
    grant = await repository.get_on_server(server_id, grant_id, workspace_id)
    if grant is None:
        raise WorkspaceMcpServerGrantNotFoundError(grant_id)
    return grant


def _decide(
    key: KeySummary, everyone_tools: Sequence[str], grants: list[WorkspaceMcpServerGrant]
) -> tuple[Literal["key", "user", "everyone"], uuid.UUID | None, list[str]]:
    for grant in grants:
        if grant.api_key_id == key.id:
            return "key", grant.id, list(grant.tools)
    for grant in grants:
        if key.user_id is not None and grant.user_id == key.user_id:
            return "user", grant.id, list(grant.tools)
    return "everyone", None, list(everyone_tools)


class WorkspaceMcpServers:
    """A caller connects to a returned server directly; nothing here proxies MCP traffic."""

    def __init__(self, db: AsyncSession, tokens: McpUserTokens | None = None) -> None:
        self._db = db
        self._tokens = tokens or McpUserTokens(McpUserConnectionRepository(db))

    async def resolve_many(
        self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess
    ) -> list[McpServerConfig]:
        return await resolve_workspace_mcp_servers(
            self._db, workspace_id=workspace_id, server_ids=server_ids, access=access, tokens=self._tokens
        )

    async def resolve_for_request(
        self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess, *, attach: bool
    ) -> RequestMcpServers:
        """A per-user server the request cannot open returns in ``sign_in``; an
        ``attach_by_default`` server is silently left out if unusable.
        """
        return await _resolve_for_request(
            self._db,
            workspace_id=workspace_id,
            server_ids=server_ids,
            attach=attach,
            access=access,
            tokens=self._tokens,
            defer=True,
        )

    async def any_attached(self, workspace_id: uuid.UUID, organization_id: uuid.UUID | None = None) -> bool:
        """As this worker last read it, so nothing is read per request."""
        if organization_id is None:
            organization_id = await WorkspaceRepository(self._db).get_organization_id(workspace_id)
        return AttachedMcpServerIndex.has_attached(workspace_id, organization_id)

    async def list_reachable(self, workspace_id: uuid.UUID, access: McpAccess) -> list[McpServerSummary]:
        return await list_reachable_mcp_servers(self._db, workspace_id=workspace_id, access=access, tokens=self._tokens)

    async def list_needing_a_user(self, workspace_id: uuid.UUID, access: McpAccess) -> list[McpServerLeftOut]:
        """A caller with no user (a key made with no user bills to the shared default user) cannot
        sign in; this names those servers so it can say why.
        """
        if access.user_id is not None:
            return []
        return [
            McpServerLeftOut(id=view.id, name=view.row.name, reason="key_has_no_user", detail=_NO_USER_DETAIL)
            for view in await _enabled_in_workspace(self._db, workspace_id)
            if _needs_a_user(view.row, access) and view.patterns_for(access)
        ]

    async def resolve_one(
        self, workspace_id: uuid.UUID, server_id: uuid.UUID, access: McpAccess | None = None
    ) -> ResolvedMcpServer | None:
        return await resolve_workspace_mcp_server(
            self._db, workspace_id=workspace_id, server_id=server_id, access=access, tokens=self._tokens
        )


@dataclasses.dataclass(frozen=True, slots=True)
class _Scope:
    organization_id: uuid.UUID
    workspace_id: uuid.UUID | None


class WorkspaceMcpServerService:
    """With ``workspace_id=None`` acts on the caller's organization's own servers, which only the
    organization's owners and admins manage.
    """

    def __init__(
        self,
        db: AsyncSession,
        api_keys: ApiKeyService | None = None,
        *,
        connections: McpConnectionService | None = None,
        requests: McpServerRequestService | None = None,
        fold: McpServerFold | None = None,
        config: GatewayConfig | None = None,
    ):
        self.db = db
        self.organizations = OrganizationService(db, membership_listener=None)
        self.api_keys = api_keys
        self.connections = connections
        self.requests = requests
        self.fold = fold
        self.config = config
        self._tokens = McpUserTokens(McpUserConnectionRepository(db))

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        await WorkspaceMcpServerRepository(self.db).forget_secrets(organization_ids, workspace_ids)

    async def _require_management(self, user: User, workspace_id: uuid.UUID) -> uuid.UUID:
        """Writes only: members may view what shapes their own requests, and tokens are never
        exposed (`WorkspaceMcpServerPublic` carries `has_token` alone).
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )
        return workspace.id

    async def _managed(self, user: User, workspace_id: uuid.UUID | None) -> _Scope:
        if workspace_id is not None:
            resolved = await self._require_management(user, workspace_id)
            organization_id = await WorkspaceRepository(self.db).get_organization_id(resolved)
            if organization_id is None:
                raise WorkspaceNotFoundError(workspace_id)
            return _Scope(organization_id, resolved)
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        return _Scope(organization.id, None)

    async def _server_in(self, scope: _Scope, server_id: uuid.UUID) -> WorkspaceMcpServer:
        return self._require_in(scope, await self.db.get(WorkspaceMcpServer, server_id), server_id)

    @staticmethod
    def _require_in(scope: _Scope, server: WorkspaceMcpServer | None, server_id: uuid.UUID) -> WorkspaceMcpServer:
        if (
            server is not None
            and scope.workspace_id is not None
            and server.workspace_id is None
            and server.organization_id == scope.organization_id
        ):
            raise McpServerIsOrganizationsError(server.name)
        if (
            server is None
            or server.organization_id != scope.organization_id
            or server.workspace_id != scope.workspace_id
        ):
            raise WorkspaceMcpServerNotFoundError(server_id)
        return server

    async def _reached(
        self, workspace_id: uuid.UUID, server_id: uuid.UUID, *, all_states: bool = False
    ) -> McpServerInWorkspace:
        """An organization's server turned off for the workspace is a 404 unless ``all_states``, for
        the workspace's admins, who may turn it back on.
        """
        organization_id = await WorkspaceRepository(self.db).get_organization_id(workspace_id)
        server = None
        if organization_id is not None:
            servers = WorkspaceMcpServerRepository(self.db)
            server = await servers.find_reached(server_id, workspace_id, organization_id)
            if server is None:
                # The old id of a copy folded into an organization's server names that server in its
                # workspace.
                folded_into = (await McpServerAliasRepository(self.db).targets(workspace_id, [server_id])).get(
                    server_id
                )
                if folded_into is not None:
                    server = await servers.find_reached(folded_into, workspace_id, organization_id)
        views = (
            []
            if server is None
            else await _mcp_views(self.db).seen_from(workspace_id, [server], include_hidden=all_states)
        )
        if not views:
            raise WorkspaceMcpServerNotFoundError(server_id)
        return views[0]

    def _connection_service(self) -> McpConnectionService:
        if self.connections is None:
            raise RuntimeError("WorkspaceMcpServerService was built without the connection service a sign-in needs")
        return self.connections

    def _require_per_user_support(self) -> None:
        if self.config is None:
            raise RuntimeError("WorkspaceMcpServerService was built without the config per-user mode reads")
        McpConnectionService.require_per_user_support(self.config)

    async def _revocations(self, server: WorkspaceMcpServer) -> tuple[list[McpRevocation], int]:
        """Read while the server still holds the client the tokens were issued to."""
        connections = McpUserConnectionRepository(self.db)
        rows, total = await connections.revocable(server_ids=[server.id])
        account = await connections.find_shared(server.id)
        return McpConnectionService.revocations_for(
            server, [*rows, *([account] if account is not None else [])]
        ), total - len(rows)

    async def _end_connections(self, server: WorkspaceMcpServer) -> None:
        """For a change after which the tokens no longer fit; a manager's own client is kept, so a
        server moved to the other mode and back still has it.
        """
        connections = McpUserConnectionRepository(self.db)
        await connections.remove_for_server(server.id)
        await connections.remove_shared_for_server(server.id)
        await McpOAuthFlowRepository(self.db).remove_for_server(server.id)
        client = McpConnectionService.stored_oauth_client(server)
        if client is not None and client.dynamic:
            server.oauth_client = None
            McpConnectionService.unpin_client(server)

    async def _read_again(self, server: WorkspaceMcpServer) -> bool:
        return await WorkspaceMcpServerRepository(self.db).find(server.id, lock=True) is not None

    async def _record_check(
        self, server: WorkspaceMcpServer, *, required: bool = False, check_token: str | None = None
    ) -> bool:
        """The transaction ends first so no pooled connection is held while waiting on a remote
        server; a check of state the row no longer holds is dropped.
        """
        checked = (
            server.url,
            server.encrypted_token,
            server.allowed_tools,
            server.blocked_tools,
            server.credential_mode,
        )
        per_user = server.credential_mode == McpCredentialMode.PER_USER
        # The shared account the check's token belongs to is read with it, since a sign-in to
        # another account during the check clears health.
        generation: str | None = None
        if per_user and check_token is None:
            await self.db.commit()
            if required:
                raise McpCheckSignInRequiredError
            problem = await McpConnectionService.sign_in_problem(server.url)
            if problem is None:
                await self._read_again(server)
                await self.db.commit()
                return True
            check = ServerCheck(tool_names=[], failure=problem)
        else:
            # Read before the transaction ends, so nothing reopens it across the remote check.
            token: str | None | _NoCredential
            if per_user:
                token = check_token
            else:
                try:
                    token = _stored_token(server)
                    if token is None:
                        account = await self._tokens.shared_account_for(server)
                        token, generation = account if account is not None else (None, None)
                    else:
                        generation = await self._tokens.shared_generation(server.id)
                except (SecretDecryptionError, SecretBoxUnavailableError, McpConnectionUnavailableError):
                    token = _UNREADABLE
                    generation = await self._tokens.shared_generation(server.id)
            await self.db.commit()
            try:
                check = await _check(server, token)
            except McpCapacityUnavailable:
                logger.info("MCP server check skipped server_id=%s reason=capacity", server.id)
                return False
        if not await self._read_again(server):
            # Folded or deleted while the check waited: no row is left to record it on.
            await self.db.commit()
            logger.info("MCP server check dropped server_id=%s reason=gone", server.id)
            return True
        account_now = None if per_user else await self._tokens.shared_generation(server.id)
        if (
            server.url,
            server.encrypted_token,
            server.allowed_tools,
            server.blocked_tools,
            server.credential_mode,
            account_now,
        ) != checked + (generation,):
            await self.db.commit()
            logger.info("MCP server check dropped server_id=%s reason=edited", server.id)
            return True
        previous = WorkspaceMcpServerHealth.model_validate(server.health) if server.health is not None else None
        health = WorkspaceMcpServerHealth.from_check(
            server.allowed_tools, check, blocked_tools=server.blocked_tools
        ).following(previous)
        if check.failure is not None and previous is not None:
            # What '@read' stands for until a manager labels tools: one failed check, possibly with
            # one user's token, must not empty it for everyone.
            health = health.model_copy(update={"read_only_hinted_tools": previous.read_only_hinted_tools})
        server.health = health.model_dump(mode="json")
        WorkspaceMcpServerHealth.keep_first_read_hints(server)
        await self.db.commit()
        await self.db.refresh(server)
        logger.info("MCP server checked server_id=%s outcome=%s", server.id, check.failure or "ok")
        return True

    async def list_servers(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> WorkspaceMcpServersPublic:
        """Credentials in a server URL are masked for a caller who cannot manage the workspace."""
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        workspace_id = workspace.id
        manages = await authorization.has_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )
        limit = min(limit, _MAX_LIST_LIMIT)
        views = await self._views_in(workspace_id, include_hidden=manages)
        count = len(views)
        page = views[skip : skip + limit]
        servers = [view.row for view in page]
        own = await self._own_rules(user, [server.id for server in servers], workspace_id)
        accounts = await self._shared_accounts(servers)
        # Only the workspace's own: an organization's server counts sign-ins from every workspace
        # and shows none here.
        own_rows = [view.row for view in page if not view.of_organization]
        connected = await self._connected_users(own_rows) if manages else {}
        return WorkspaceMcpServersPublic(
            data=[
                WorkspaceMcpServerPublic.from_model(
                    view.row,
                    redact_url=not manages or view.of_organization,
                    caller_tools=own.get(view.id, view.everyone_tools),
                    shared_account=accounts.get(view.id),
                    connected_users=connected.get(view.id) if not view.of_organization else None,
                    view=view,
                )
                for view in page
            ],
            count=count,
            sign_in_unavailable=None if self.config is None else McpConnectionService.sign_in_unavailable(self.config),
        )

    async def list_organization_servers(
        self, *, user: User, skip: int = 0, limit: int = 100
    ) -> WorkspaceMcpServersPublic:
        scope = await self._managed(user, None)
        limit = min(limit, _MAX_LIST_LIMIT)
        owned = (WorkspaceMcpServer.organization_id == scope.organization_id) & WorkspaceMcpServer.workspace_id.is_(
            None
        )
        count = (await self.db.execute(select(func.count()).select_from(WorkspaceMcpServer).where(owned))).scalar_one()
        servers = (
            (
                await self.db.execute(
                    select(WorkspaceMcpServer)
                    .where(owned)
                    .order_by(WorkspaceMcpServer.created_at, WorkspaceMcpServer.id)
                    .offset(skip)
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        accounts = await self._shared_accounts(servers)
        connected = await self._connected_users(servers)
        return WorkspaceMcpServersPublic(
            data=[
                WorkspaceMcpServerPublic.from_model(
                    server, shared_account=accounts.get(server.id), connected_users=connected.get(server.id)
                )
                for server in servers
            ],
            count=count,
            sign_in_unavailable=None if self.config is None else McpConnectionService.sign_in_unavailable(self.config),
        )

    async def get_organization_server(self, *, user: User, server_id: uuid.UUID) -> WorkspaceMcpServerPublic:
        scope = await self._managed(user, None)
        return await self._public(await self._server_in(scope, server_id))

    async def _shared_accounts(self, servers: Sequence[WorkspaceMcpServer]) -> dict[uuid.UUID, McpSharedAccountPublic]:
        shared = [server.id for server in servers if server.credential_mode == McpCredentialMode.SHARED]
        rows: dict[uuid.UUID, McpSharedConnection] = await McpUserConnectionRepository(self.db).shared_for_servers(
            shared
        )
        if not rows:
            return {}
        signers = {row.connected_by for row in rows.values() if row.connected_by is not None}
        identities = {identity.id: identity for identity in await UserRepository(self.db).get_by_ids(signers)}
        accounts: dict[uuid.UUID, McpSharedAccountPublic] = {}
        for server_id, row in rows.items():
            identity = identities.get(row.connected_by) if row.connected_by is not None else None
            accounts[server_id] = McpSharedAccountPublic(
                signed_in_by=(identity.full_name or identity.email) if identity is not None else None,
                signed_in_at=row.created_at.isoformat(),
                renewable=row.encrypted_refresh_token is not None,
            )
        return accounts

    async def _connected_users(self, servers: Sequence[WorkspaceMcpServer]) -> dict[uuid.UUID, int]:
        per_user = [server.id for server in servers if server.credential_mode == McpCredentialMode.PER_USER]
        counts = await McpUserConnectionRepository(self.db).counts_for_servers(per_user)
        return {server_id: counts.get(server_id, 0) for server_id in per_user}

    async def _public(
        self,
        server: WorkspaceMcpServer,
        *,
        redact_url: bool = False,
        caller_tools: Sequence[str] | None = None,
        view: McpServerInWorkspace | None = None,
    ) -> WorkspaceMcpServerPublic:
        accounts = await self._shared_accounts([server])
        connected = {} if redact_url else await self._connected_users([server])
        return WorkspaceMcpServerPublic.from_model(
            server,
            redact_url=redact_url,
            caller_tools=caller_tools,
            shared_account=accounts.get(server.id),
            connected_users=connected.get(server.id),
            view=view,
        )

    async def _own_rules(
        self, user: User, server_ids: list[uuid.UUID], workspace_id: uuid.UUID | None = None
    ) -> dict[uuid.UUID, list[str]]:
        grants = await WorkspaceMcpServerGrantRepository(self.db).for_caller(
            None, str(user.id), server_ids, workspace_id=workspace_id
        )
        return {grant.server_id: list(grant.tools) for grant in grants if grant.api_key_id is None}

    async def create_server(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID | None,
        request: WorkspaceMcpServerCreate,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> WorkspaceMcpServerPublic:
        scope = await self._managed(user, workspace_id)
        per_user = request.credential_mode == McpCredentialMode.PER_USER
        if per_user:
            self._require_per_user_support()
        # A per-user server is held to https as one with a token is: a user's token travels to it.
        await _validate_url(request.url, has_token=per_user or bool(request.authorization_token))

        # The workspace lock (or an organization server's settings lock) stops a concurrent create
        # from invalidating the count; the organization's comes first.
        workspaces = WorkspaceRepository(self.db)
        organization_id = scope.organization_id
        await OrganizationRepository(self.db).lock_settings(organization_id)
        if scope.workspace_id is not None:
            await workspaces.lock(scope.workspace_id)
            # Read as stored: a deletion of the workspace commits before this lock is granted, and
            # `get` would answer from this session's copy.
            workspace = await workspaces.get_as_stored(scope.workspace_id)
            if workspace is None:
                raise WorkspaceNotFoundError(workspace_id)
            still_manages = await authorization.has_workspace_management_access(
                self.db, user=user, workspace=workspace, organizations=self.organizations
            )
            reaching = [scope.workspace_id]
        else:
            # Every workspace reaches an organization's server, so each is locked before any copy,
            # the order a grant's write takes workspace then server.
            reaching = await workspaces.lock_in_organization(organization_id)
            # Read from the row: the loaded membership is this session's copy and would still hold a
            # role a demotion committed while the lock was awaited.
            still_manages = await self.organizations.members.active_role(organization_id, user.id) in MANAGEMENT_ROLES
        # Asked again under the locks: a removal from the organization that held them has committed
        # by now.
        if not still_manages:
            raise NotAuthorizedError
        folding = await self._copies_to_fold(scope, request.url, request.fold_server_ids, enabled=request.enabled)
        await self._refuse_taken_name(scope, request.name, except_ids=[copy.id for copy in folding])
        await self._refuse_full(scope)

        server = WorkspaceMcpServer(
            organization_id=organization_id,
            workspace_id=scope.workspace_id,
            name=request.name,
            url=request.url,
            encrypted_token=_encrypted(request.authorization_token) if request.authorization_token else None,
            purpose_hint=request.purpose_hint,
            allowed_tools=request.allowed_tools,
            blocked_tools=request.blocked_tools,
            enabled=request.enabled,
            everyone_tools=request.everyone_tools,
            read_tools=request.read_tools,
            credential_mode=request.credential_mode,
            oauth_client=_own_client(request.oauth_client_id, request.oauth_client_secret),
            attach_by_default=request.attach_by_default,
        )
        self.db.add(server)
        # The unique index is the arbiter, not a preceding existence check which two concurrent
        # creates would both pass.
        try:
            await self.db.flush()
        except IntegrityError:
            await self.db.rollback()
            if scope.workspace_id is None:
                raise McpServerNameTakenError(request.name) from None
            raise WorkspaceMcpServerAlreadyExistsError(workspace_id, request.name) from None

        folded = await self._fold().fold(server, folding) if folding else None
        # Read before the requests are answered: a failed read of whom to mail rolls the session
        # back after the answers committed, expiring every loaded row.
        user_id, email = user.id, user.email
        await self._answer_requests(server, reaching, added_by=user_id)
        await self.db.commit()
        # Sent at the commit, before anything that can fail: the rows they were read from are gone.
        if folded is not None:
            McpConnectionService.revoke_in_background(folded.revocations, unread=folded.unread)
        await self.db.refresh(server)
        await AttachedMcpServerIndex.refresh_after_write()
        # After the commit, so a server that fails its check is still stored: it may be registered
        # before it is up, and `health` says what failed.
        await self._record_check(server)
        if growth is not None and background_tasks is not None:
            await growth.record_action(
                background_tasks=background_tasks,
                action=GrowthAction.MCP_SERVER_CREATED,
                user_id=user_id,
                email=email,
                organization_id=organization_id,
            )
        if scope.workspace_id is not None and await WorkspaceMcpServerRepository(self.db).find(server.id) is None:
            # Folded into an organization's server while its check ran: its id names that one in the
            # workspace now, and the create, which committed, still answers.
            return await self.get_server(user=user, workspace_id=scope.workspace_id, server_id=server.id)
        return await self._public(server)

    async def update_server(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID | None,
        server_id: uuid.UUID,
        request: WorkspaceMcpServerUpdate,
    ) -> WorkspaceMcpServerPublic:
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        # Locked and re-read: an edit that moved the URL meanwhile must be what this decides
        # against, or a secret saved here would land on a client the move had dropped.
        fields = request.model_dump(exclude_unset=True)
        if "name" in fields:
            # A rename takes the organization's lock before the server's, the order a workspace's
            # deletion takes the two, which then cascades to the server.
            await OrganizationRepository(self.db).lock_settings(server.organization_id)
        await self.db.refresh(server, with_for_update=True)
        self._require_in(scope, server, server_id)
        if "name" in fields and fields["name"] != server.name:
            await self._refuse_taken_name(scope, fields["name"], except_ids=[server.id])

        new_token = fields.pop("authorization_token", _UNSET)
        new_client_id = fields.pop("oauth_client_id", _UNSET)
        new_client_secret = fields.pop("oauth_client_secret", _UNSET)
        was_per_user = server.credential_mode == McpCredentialMode.PER_USER
        per_user = fields.get("credential_mode", server.credential_mode) == McpCredentialMode.PER_USER
        mode_changed = per_user != was_per_user
        if per_user and isinstance(new_token, str) and new_token:
            raise McpConnectionSetupError(_PER_USER_TAKES_NO_TOKEN)
        connections = McpUserConnectionRepository(self.db)
        has_account = not was_per_user and await connections.find_shared(server.id) is not None
        if per_user and mode_changed:
            self._require_per_user_support()
            # The shared token goes with the mode: nothing sends it any more.
            new_token = ""
        if new_token == "":
            effective_has_token = False
        elif isinstance(new_token, str):
            effective_has_token = True
        else:
            effective_has_token = server.encrypted_token is not None

        # Re-validated against the post-update state only when the URL or token moves, so a token-
        # only PATCH is checked against the stored URL.
        url_changed = "url" in fields and fields["url"] != server.url
        # The stored token was entered for this URL, so a new URL (even a new path) does not carry
        # it: the edit enters it again or clears it.
        if url_changed and server.encrypted_token is not None and not isinstance(new_token, str):
            logger.warning("MCP server edit refused reason=stored_token_to_other_url server_id=%s", server.id)
            raise WorkspaceMcpServerTokenRequiredError
        if url_changed or mode_changed or (isinstance(new_token, str) and not per_user):
            await _validate_url(fields.get("url") or server.url, has_token=per_user or effective_has_token)
        allowed_tools = fields.get("allowed_tools", server.allowed_tools)
        blocked_tools = fields.get("blocked_tools", server.blocked_tools)
        if blocked_tools and allowed_tools is not None:
            raise McpConnectionSetupError(_ONE_TOOL_LIST)
        # Health is cleared here (unless only the allow-list moved) and rechecked after the commit,
        # so a check that cannot run leaves no health rather than a stale one.
        connection_changed = (
            url_changed
            or mode_changed
            or isinstance(new_token, str)
            or allowed_tools != server.allowed_tools
            or blocked_tools != server.blocked_tools
        )

        if new_token == "":
            server.encrypted_token = None
        elif isinstance(new_token, str):
            server.encrypted_token = _encrypted(new_token)

        stored_client = McpConnectionService.stored_oauth_client(server)
        client, store_client, another_client = _edited_client(
            stored_client, new_client_id, new_client_secret, moves_url=url_changed
        )
        sign_ins_moved = mode_changed or url_changed or another_client
        # A server sends one credential: a token set on a shared server takes its account's place.
        ends_account = has_account and (sign_ins_moved or (isinstance(new_token, str) and bool(new_token)))
        ends_connections = sign_ins_moved or ends_account
        connection_changed = connection_changed or ends_account
        revocations, unread = await self._revocations(server) if ends_connections else ([], 0)
        if store_client:
            server.oauth_client = client
        # A manager's client secret is not inherited by a new URL unless the edit enters the client
        # again.
        names_a_client = (isinstance(new_client_id, str) and bool(new_client_id)) or (
            isinstance(new_client_secret, str) and bool(new_client_secret)
        )
        had_a_secret = stored_client is not None and stored_client.encrypted_secret is not None
        if url_changed and not names_a_client and had_a_secret:
            server.oauth_client = None
        # Saving the client again approves whichever authorization server its next sign-in finds.
        if store_client or url_changed or isinstance(new_client_id, str) or isinstance(new_client_secret, str):
            McpConnectionService.unpin_client(server)
        for field, value in fields.items():
            setattr(server, field, value)
        if url_changed:
            # Another address is another server: its first listing is the one whose hints '@read'
            # keeps.
            server.read_tools_hinted = None
        if connection_changed:
            # An allow-list-only edit keeps the server and its credentials; what it last found
            # stands, read against the new list, since a per-user server's check cannot list it
            # again.
            list_only = not (url_changed or mode_changed or isinstance(new_token, str) or ends_connections)
            server.health = (
                WorkspaceMcpServerHealth.model_validate(server.health)
                .for_exposure(server.allowed_tools, server.blocked_tools)
                .model_dump(mode="json")
                if list_only and server.health is not None
                else None
            )

        # Read before the flush: the rollback expires loaded instances, so reading ``server.name``
        # in the handler would raise ``MissingGreenlet``.
        attempted_name = server.name
        try:
            await self.db.flush()
        except IntegrityError:
            await self.db.rollback()
            if scope.workspace_id is None:
                raise McpServerNameTakenError(attempted_name) from None
            raise WorkspaceMcpServerAlreadyExistsError(workspace_id, attempted_name) from None

        # The users' tokens were issued for the server as it was; after the flush, which holds the
        # row, a sign-in in flight sees this edit or is removed.
        if ends_connections:
            await self._end_connections(server)

        await self.db.commit()
        McpConnectionService.revoke_in_background(revocations, unread=unread)
        await AttachedMcpServerIndex.refresh_after_write()
        if connection_changed:
            await self._record_check(server)
        else:
            await self.db.refresh(server)
        return await self._public(server)

    async def _refuse_taken_name(self, scope: _Scope, name: str, *, except_ids: Collection[uuid.UUID] = ()) -> None:
        """The tool loop labels tools by server name, so a workspace must never reach two servers of
        one name; the organization's settings lock holds to commit.
        """
        await OrganizationRepository(self.db).lock_settings(scope.organization_id)
        servers = WorkspaceMcpServerRepository(self.db)
        of_workspace = scope.workspace_id is not None
        if await servers.name_in_use(scope.organization_id, name, of_workspace=of_workspace, except_ids=except_ids):
            raise McpServerNameTakenError(name)

    async def _refuse_full(self, scope: _Scope) -> None:
        count = await WorkspaceMcpServerRepository(self.db).count_owned(scope.organization_id, scope.workspace_id)
        if count >= MAX_MCP_SERVERS_PER_WORKSPACE:
            raise WorkspaceMcpServerLimitReachedError(
                scope.workspace_id or scope.organization_id, MAX_MCP_SERVERS_PER_WORKSPACE
            )

    async def _answer_requests(
        self, server: WorkspaceMcpServer, workspace_ids: Collection[uuid.UUID], *, added_by: uuid.UUID
    ) -> None:
        if self.requests is None:
            return
        if server.workspace_id is None:
            overrides = {
                override.workspace_id: override
                for override in await WorkspaceMcpServerOverrideRepository(self.db).for_server(server.id)
            }
            workspace_ids = [
                workspace_id
                for workspace_id in workspace_ids
                if McpServerInWorkspace(server, overrides.get(workspace_id)).visible
            ]
        reaching = await WorkspaceRepository(self.db).get_by_organization_and_ids(server.organization_id, workspace_ids)
        await self.requests.server_added(
            workspaces={workspace.id: workspace.name for workspace in reaching},
            server_id=server.id,
            url=server.url,
            added_by=added_by,
        )

    def _fold(self) -> McpServerFold:
        if self.fold is None:
            raise RuntimeError("WorkspaceMcpServerService was built without the fold a server's copies need")
        return self.fold

    async def _copies_to_fold(
        self,
        scope: _Scope,
        url: str,
        server_ids: Sequence[uuid.UUID],
        *,
        enabled: bool,
        promoted: WorkspaceMcpServer | None = None,
    ) -> list[WorkspaceMcpServer]:
        """A copy that is on is refused while the organization's server is off, since no workspace
        setting can turn it back on.
        """
        if not server_ids:
            return []
        if scope.workspace_id is not None:
            raise McpServerFoldError("Only an organization's server takes the place of workspaces' own copies")
        folding = await self._fold().copies(
            scope.organization_id,
            url,
            except_id=promoted.id if promoted is not None else None,
            ids=set(server_ids),
            lock=True,
        )
        found = {copy.id for copy in folding}
        missing = [server_id for server_id in server_ids if server_id not in found]
        if missing:
            raise WorkspaceMcpServerNotFoundError(missing[0])
        workspace_ids = [copy.workspace_id for copy in folding]
        if len(set(workspace_ids)) < len(workspace_ids):
            # A workspace holds one set of settings on the organization's server, so two copies
            # would collide.
            raise McpServerFoldError("Fold at most one server of each workspace")
        if promoted is not None and promoted.workspace_id in workspace_ids:
            raise McpServerFoldError("A server in the promoted server's own workspace stays that workspace's own")
        if not enabled and any(copy.enabled for copy in folding):
            raise McpServerFoldError(
                "An organization server that is off cannot take the place of a server that is on: turn it on first"
            )
        return folding

    async def fold_candidates(
        self,
        *,
        user: User,
        url: str | None = None,
        credential_mode: McpCredentialMode = McpCredentialMode.SHARED,
        with_token: bool = False,
        server_id: uuid.UUID | None = None,
    ) -> McpServerFoldCandidates:
        scope = await self._managed(user, None)
        target = await self.db.get(WorkspaceMcpServer, server_id) if server_id is not None else None
        if server_id is not None and (target is None or target.organization_id != scope.organization_id):
            raise WorkspaceMcpServerNotFoundError(server_id)
        if target is not None:
            url = target.url
        if url is None:
            raise McpServerFoldError("Name the URL of the server to add, or the server to promote")
        fold = self._fold()
        copies = await fold.copies(scope.organization_id, url, except_id=server_id)
        if target is not None and target.workspace_id is not None:
            copies = [copy for copy in copies if copy.workspace_id != target.workspace_id]
        workspaces = await WorkspaceRepository(self.db).get_by_organization_and_ids(
            scope.organization_id, {copy.workspace_id for copy in copies if copy.workspace_id is not None}
        )
        weighed = await fold.weigh(
            copies,
            target=target,
            credential_mode=McpCredentialMode(target.credential_mode) if target is not None else credential_mode,
            with_token=with_token,
            workspace_names={workspace.id: workspace.name for workspace in workspaces},
        )
        return McpServerFoldCandidates(data=weighed)

    async def promote(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        server_id: uuid.UUID,
        request: McpServerPromote,
    ) -> WorkspaceMcpServerPublic:
        """It keeps its id, OAuth client and every sign-in, which then work in every workspace that
        reaches it; its grants stay its workspace's.
        """
        scope = await self._managed(user, None)
        resolved_workspace_id = await self._visible_workspace_id(user, workspace_id)
        await OrganizationRepository(self.db).lock_settings(scope.organization_id)
        # Every workspace gains the server, so each is locked as a new organization server locks
        # them.
        reaching = await WorkspaceRepository(self.db).lock_in_organization(scope.organization_id)
        # Asked again under the locks: a demotion that held them has committed by now.
        if await self.organizations.members.active_role(scope.organization_id, user.id) not in MANAGEMENT_ROLES:
            raise NotAuthorizedError
        server = await self.db.get(WorkspaceMcpServer, server_id, with_for_update=True)
        if (
            server is None
            or server.workspace_id != resolved_workspace_id
            or server.organization_id != scope.organization_id
        ):
            raise WorkspaceMcpServerNotFoundError(server_id)
        folding = await self._copies_to_fold(
            scope, server.url, request.fold_server_ids, enabled=server.enabled, promoted=server
        )
        await self._refuse_taken_name(scope, server.name, except_ids=[server.id, *(copy.id for copy in folding)])
        await self._refuse_full(scope)
        server.workspace_id = None
        await self.db.flush()
        # Its id names it in its workspace as a folded copy's old id does, so a request that skipped
        # it while off still skips it.
        await McpServerAliasRepository(self.db).add(server.id, workspace_id=resolved_workspace_id, server=server)
        folded = await self._fold().fold(server, folding) if folding else None
        # Nothing loaded is read again until the refresh below: a failed read of whom to mail rolls
        # the session back after the answers committed, expiring every row.
        await self._answer_requests(server, reaching, added_by=user.id)
        await self.db.commit()
        if folded is not None:
            McpConnectionService.revoke_in_background(folded.revocations, unread=folded.unread)
        await AttachedMcpServerIndex.refresh_after_write()
        logger.info("MCP server made its organization's server_id=%s folded=%d", server_id, len(folding))
        await self.db.refresh(server)
        return await self._public(server)

    def _key_service(self) -> ApiKeyService:
        if self.api_keys is None:
            raise RuntimeError("WorkspaceMcpServerService was built without the key service its access list needs")
        return self.api_keys

    async def get_server(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID
    ) -> WorkspaceMcpServerPublic:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        manages = await authorization.has_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )
        view = await self._reached(workspace.id, server_id, all_states=manages)
        server = view.row
        own = await self._own_rules(user, [server.id], workspace.id)
        return await self._public(
            server,
            redact_url=not manages or view.of_organization,
            caller_tools=own.get(server.id, view.everyone_tools),
            view=view,
        )

    async def access(self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID) -> WorkspaceMcpServerAccess:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        view = await self._reached(resolved_workspace_id, server_id, all_states=True)
        return await self._access_of(resolved_workspace_id, view)

    async def _access_of(self, workspace_id: uuid.UUID, view: McpServerInWorkspace) -> WorkspaceMcpServerAccess:
        everyone_tools = view.everyone_tools
        grants = await WorkspaceMcpServerGrantRepository(self.db).for_server(view.id, workspace_id)
        key_ids = [grant.api_key_id for grant in grants if grant.api_key_id is not None]
        keys = (
            {key.id: key for key in await self._key_service().summaries_in_workspace(workspace_id, key_ids)}
            if key_ids
            else {}
        )
        public: list[WorkspaceMcpServerGrantPublic] = []
        for grant in grants:
            key = keys.get(grant.api_key_id) if grant.api_key_id is not None else None
            public.append(
                WorkspaceMcpServerGrantPublic(
                    id=grant.id,
                    subject="key" if grant.api_key_id is not None else "user",
                    api_key_id=grant.api_key_id,
                    key_name=key.name if key is not None else None,
                    key_active=key.is_active if key is not None else None,
                    user_id=grant.user_id if grant.user_id is not None else (key.user_id if key is not None else None),
                    tools=list(grant.tools),
                    created_at=grant.created_at.isoformat(),
                    updated_at=grant.updated_at.isoformat(),
                )
            )
        return WorkspaceMcpServerAccess(everyone_tools=everyone_tools, grants=public)

    async def _members_by_attribution(self, workspace_id: uuid.UUID, user_ids: list[str]) -> set[str]:
        """A request-plane id is the identity's UUID as a string, so only that canonical spelling is
        accepted; another spelling would bind nobody.
        """
        identities: dict[uuid.UUID, str] = {}
        for user_id in user_ids:
            try:
                identity = uuid.UUID(user_id)
            except ValueError:
                continue
            if str(identity) == user_id:
                identities[identity] = user_id
        if not identities:
            return set()
        workspace = await WorkspaceRepository(self.db).get(workspace_id)
        pairs = await WorkspaceMemberRepository(self.db).get_active_pairs([workspace_id], list(identities))
        eligible = {identity for _, identity in pairs}
        if workspace is not None:
            eligible |= await OrganizationMemberRepository(self.db).active_with_roles(
                workspace.organization_id, identities.keys() - eligible, MANAGEMENT_ROLES
            )
        return await provision_attribution_users(self.db, [identities[identity] for identity in eligible])

    async def add_grants(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, request: WorkspaceMcpServerGrantsCreate
    ) -> WorkspaceMcpServerAccess:
        """A user must own a key in the workspace or be an active member, whose request-plane row is
        minted here if missing.
        """
        resolved_workspace_id = await self._require_management(user, workspace_id)
        server_id = (await self._reached(resolved_workspace_id, server_id, all_states=True)).id
        keys = self._key_service()
        if request.api_key_ids:
            found = {key.id for key in await keys.summaries_in_workspace(resolved_workspace_id, request.api_key_ids)}
            unknown = [key_id for key_id in request.api_key_ids if key_id not in found]
            if unknown:
                raise WorkspaceMcpServerGrantSubjectError(f"Key '{unknown[0]}' is not a key of this workspace")
        # The workspace is locked after the key reads and before any write, then the server, the
        # order a workspace's deletion takes them.
        owners = await keys.owners_in_workspace(resolved_workspace_id, request.user_ids) if request.user_ids else set()
        workspaces = WorkspaceRepository(self.db)
        await workspaces.lock(resolved_workspace_id)
        workspace = await workspaces.get_as_stored(resolved_workspace_id)
        if workspace is None:
            raise WorkspaceNotFoundError(workspace_id)
        if not await authorization.has_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        ):
            raise NotAuthorizedError
        if request.user_ids:
            members = await self._members_by_attribution(
                resolved_workspace_id, [user_id for user_id in request.user_ids if user_id not in owners]
            )
            strangers = [user_id for user_id in request.user_ids if user_id not in owners and user_id not in members]
            if strangers:
                raise WorkspaceMcpServerGrantSubjectError(
                    f"'{strangers[0]}' is not a member of this workspace and owns no key in it"
                )
        repository = WorkspaceMcpServerGrantRepository(self.db)
        # Read again, locked, so two concurrent adds cannot both pass the cap.
        server = await self.db.get(WorkspaceMcpServer, server_id, with_for_update=True)
        if server is None:
            raise WorkspaceMcpServerNotFoundError(server_id)
        # Locked as a user's deletion locks it, so a grant and the deletion removing the user's
        # grants cannot interleave, and a deleted user is refused here.
        live = await lock_live_users(self.db, request.user_ids)
        gone = [user_id for user_id in request.user_ids if user_id not in live]
        if gone:
            raise WorkspaceMcpServerGrantSubjectError(f"'{gone[0]}' has been deleted")
        held = {
            (grant.api_key_id, grant.user_id) for grant in await repository.for_server(server.id, resolved_workspace_id)
        }
        added = sum(1 for key_id in request.api_key_ids if (key_id, None) not in held) + sum(
            1 for user_id in request.user_ids if (None, user_id) not in held
        )
        if len(held) + added > MAX_GRANTS_PER_SERVER:
            raise WorkspaceMcpServerGrantSubjectError(
                f"A server holds at most {MAX_GRANTS_PER_SERVER} grants; grant a user instead of each of their keys"
            )
        await repository.put(
            server,
            workspace_id=resolved_workspace_id,
            api_key_ids=request.api_key_ids,
            user_ids=request.user_ids,
            tools=request.tools,
        )
        await self.db.commit()
        logger.info(
            "MCP server grants added server_id=%s keys=%d users=%d",
            server.id,
            len(request.api_key_ids),
            len(request.user_ids),
        )
        return await self._access_of(
            resolved_workspace_id, await self._reached(resolved_workspace_id, server.id, all_states=True)
        )

    async def update_grant(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        server_id: uuid.UUID,
        grant_id: uuid.UUID,
        request: WorkspaceMcpServerGrantUpdate,
    ) -> WorkspaceMcpServerAccess:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        view = await self._reached(resolved_workspace_id, server_id, all_states=True)
        repository = WorkspaceMcpServerGrantRepository(self.db)
        grant = await _grant_or_404(repository, view.id, grant_id, resolved_workspace_id)
        await repository.set_tools(grant, request.tools)
        await self.db.commit()
        return await self._access_of(resolved_workspace_id, view)

    async def delete_grant(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, grant_id: uuid.UUID
    ) -> WorkspaceMcpServerAccess:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        view = await self._reached(resolved_workspace_id, server_id, all_states=True)
        repository = WorkspaceMcpServerGrantRepository(self.db)
        grant = await _grant_or_404(repository, view.id, grant_id, resolved_workspace_id)
        await repository.remove(grant)
        await self.db.commit()
        return await self._access_of(resolved_workspace_id, view)

    async def check_access(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, api_key_id: str, tool: str
    ) -> WorkspaceMcpServerAccessCheck:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        view = await self._reached(resolved_workspace_id, server_id, all_states=True)
        server = view.row
        decided, grant_id, patterns = await self._decide_for_key(resolved_workspace_id, api_key_id, view)
        if not view.enabled:
            # Both switches on, so it is the organization's empty limit that turned it off here.
            by_organization = (
                server.enabled and view.override is not None and view.override.enabled and view.tool_limit == []
            )
            return WorkspaceMcpServerAccessCheck(
                allowed=False, decided_by="organization" if by_organization else "server", grant_id=None, tools=[]
            )
        if not is_mcp_tool_exposed(tool, allowed_tools=server.allowed_tools, blocked_tools=server.blocked_tools):
            return WorkspaceMcpServerAccessCheck(
                allowed=False, decided_by="server", grant_id=None, tools=list(server.allowed_tools or [])
            )
        limit = view.tool_limit
        if limit is not None and not is_mcp_tool_allowed(limit, tool):
            return WorkspaceMcpServerAccessCheck(allowed=False, decided_by="organization", grant_id=None, tools=limit)
        return WorkspaceMcpServerAccessCheck(
            allowed=is_mcp_tool_allowed(expand_mcp_tool_patterns(patterns, _read_tools(server)), tool),
            decided_by=decided,
            grant_id=grant_id,
            tools=patterns,
        )

    async def _decide_for_key(
        self, workspace_id: uuid.UUID, api_key_id: str, view: McpServerInWorkspace
    ) -> tuple[Literal["key", "user", "everyone"], uuid.UUID | None, list[str]]:
        key = await self._key_in_workspace(workspace_id, api_key_id)
        grants = await WorkspaceMcpServerGrantRepository(self.db).for_server(view.id, workspace_id)
        return _decide(key, view.everyone_tools, grants)

    async def _key_in_workspace(self, workspace_id: uuid.UUID, api_key_id: str) -> KeySummary:
        found = await self._key_service().summaries_in_workspace(workspace_id, [api_key_id])
        if not found:
            raise WorkspaceMcpServerKeyNotFoundError(api_key_id)
        return found[0]

    async def key_access(
        self, *, user: User, workspace_id: uuid.UUID, api_key_id: str
    ) -> list[WorkspaceMcpServerKeyAccess]:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        key = await self._key_in_workspace(resolved_workspace_id, api_key_id)
        views = await self._views_in(resolved_workspace_id, include_hidden=True)
        by_server: dict[uuid.UUID, list[WorkspaceMcpServerGrant]] = {}
        for grant in await WorkspaceMcpServerGrantRepository(self.db).for_caller(
            key.id, key.user_id, [view.id for view in views], workspace_id=resolved_workspace_id
        ):
            by_server.setdefault(grant.server_id, []).append(grant)
        result: list[WorkspaceMcpServerKeyAccess] = []
        for view in views:
            decided, grant_id, patterns = _decide(key, view.everyone_tools, by_server.get(view.id, []))
            override = view.override
            result.append(
                WorkspaceMcpServerKeyAccess(
                    server_id=view.id,
                    name=view.row.name,
                    enabled=view.enabled,
                    decided_by=decided,
                    grant_id=grant_id,
                    tools=patterns,
                    allowed_tools=view.row.allowed_tools,
                    blocked_tools=view.row.blocked_tools,
                    read_tools=view.read_tools,
                    organization_tools=None
                    if override is None or override.organization_tools is None
                    else list(override.organization_tools),
                )
            )
        return result

    async def _views_in(self, workspace_id: uuid.UUID, *, include_hidden: bool) -> list[McpServerInWorkspace]:
        organization_id = await WorkspaceRepository(self.db).get_organization_id(workspace_id)
        if organization_id is None:
            raise WorkspaceNotFoundError(workspace_id)
        return await _mcp_views(self.db).every(workspace_id, organization_id, include_hidden=include_hidden)

    async def check_connection(
        self, *, user: User, workspace_id: uuid.UUID | None, request: WorkspaceMcpServerCheckRequest
    ) -> WorkspaceMcpServerHealth:
        """An unsafe URL is refused with the same 400 a create gets, since this is the form that
        would go on to store it.
        """
        scope = await self._managed(user, workspace_id)
        token: str | None = None
        if request.authorization_token is not None:
            token = request.authorization_token or None
        elif request.server_id is not None:
            server = await self._server_in(scope, request.server_id)
            if server.credential_mode == McpCredentialMode.PER_USER:
                raise McpConnectionSetupError(
                    "A per-user server holds no token to test with: connect your account, then check the server"
                )
            # The stored token or shared account goes only to the URL it was stored for.
            if request.url != server.url:
                logger.warning("MCP connection test refused reason=other_url server_id=%s", server.id)
                raise WorkspaceMcpServerCheckOriginError
            try:
                token = _stored_token(server) or await self._tokens.shared_token_for(server)
            except (SecretDecryptionError, SecretBoxUnavailableError, McpConnectionUnavailableError):
                check = ServerCheck(tool_names=[], failure=CheckFailure.CREDENTIALS_UNAVAILABLE)
                return WorkspaceMcpServerHealth.from_check(
                    request.allowed_tools, check, blocked_tools=request.blocked_tools
                )
        await _validate_url(request.url, has_token=token is not None)
        # Ended before waiting on a remote server, as `_record_check` does.
        await self.db.commit()
        try:
            check = await _connect(request.url, token, server_id=request.server_id)
        except McpCapacityUnavailable:
            raise WorkspaceMcpServerCheckBusyError from None
        logger.info("MCP server connection tested workspace_id=%s outcome=%s", workspace_id, check.failure or "ok")
        return WorkspaceMcpServerHealth.from_check(request.allowed_tools, check, blocked_tools=request.blocked_tools)

    async def check_server(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID
    ) -> WorkspaceMcpServerPublic:
        """A failing check is a result, not an error."""
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        if not await self._record_check(server, required=True):
            raise WorkspaceMcpServerCheckBusyError
        return await self._public(server)

    async def delete_server(self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID) -> None:
        """The connections' tokens are deleted here, and their authorization server is asked to end
        them after the commit, best effort and without waiting.
        """
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        # The server before its connections, the order a sign-in's completion takes them.
        await self.db.refresh(server, with_for_update=True)
        self._require_in(scope, server, server_id)
        revocations, unread = await self._revocations(server)
        # Staged here as well as cascaded by the foreign keys, so the tokens go where a database
        # enforces none.
        connections = McpUserConnectionRepository(self.db)
        await connections.remove_for_server(server.id)
        await connections.remove_shared_for_server(server.id)
        await McpOAuthFlowRepository(self.db).remove_for_server(server.id)
        await self.db.delete(server)
        await self.db.commit()
        McpConnectionService.revoke_in_background(revocations, unread=unread)
        await AttachedMcpServerIndex.refresh_after_write()

    async def set_workspace_settings(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, request: WorkspaceMcpServerSettingsUpdate
    ) -> WorkspaceMcpServerPublic:
        """The organization's limit stays as the organization set it and caps the access set here; a
        workspace's own server has no such settings.
        """
        return await self._write_workspace_settings(user, workspace_id, server_id, request.changes())

    async def clear_workspace_settings(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID
    ) -> WorkspaceMcpServerPublic:
        return await self._write_workspace_settings(
            user, workspace_id, server_id, {"enabled": True, "everyone_tools": None, "attach_by_default": None}
        )

    async def _write_workspace_settings(
        self, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, changes: dict[str, Any]
    ) -> WorkspaceMcpServerPublic:
        resolved_workspace_id = await self._require_management(user, workspace_id)
        # The workspace lock serializes two writes of its settings on PostgreSQL; on SQLite the
        # repository's save keeps a setting this write leaves alone as stored.
        workspaces = WorkspaceRepository(self.db)
        await workspaces.lock(resolved_workspace_id)
        # Read from the rows: this session's copies predate the lock wait. Suspension leaves the
        # workspace row active, so an inactive organization membership is refused outright.
        organization_id = await workspaces.get_organization_id(resolved_workspace_id)
        if organization_id is None:
            raise WorkspaceNotFoundError(workspace_id)
        organization_role = await self.organizations.members.active_role(organization_id, user.id)
        if organization_role is None:
            raise NotAuthorizedError
        if organization_role not in MANAGEMENT_ROLES:
            workspace_role = await WorkspaceMemberRepository(self.db).active_role(resolved_workspace_id, user.id)
            if workspace_role not in MANAGEMENT_ROLES:
                raise NotAuthorizedError
        view = await self._reached(resolved_workspace_id, server_id, all_states=True)
        if not view.of_organization:
            raise WorkspaceMcpServerNotFoundError(server_id)
        overrides = WorkspaceMcpServerOverrideRepository(self.db)
        override = await overrides.find(workspace_id=resolved_workspace_id, server_id=view.id)
        stored = {
            "enabled": True if override is None else override.enabled,
            "everyone_tools": None if override is None else override.everyone_tools,
            "attach_by_default": None if override is None else override.attach_by_default,
        }
        saved = await overrides.save(
            override,
            workspace_id=resolved_workspace_id,
            server=view.row,
            organization_tools=None if override is None else override.organization_tools,
            **{**stored, **changes},
        )
        await self.db.commit()
        await AttachedMcpServerIndex.refresh_after_write()
        # Read again past what this session holds, so the answer carries an organization limit
        # committed since.
        await overrides.current(resolved_workspace_id, view.id)
        server = await self._reached(resolved_workspace_id, server_id, all_states=True)
        logger.info(
            "MCP organization server settings saved workspace_id=%s server_id=%s stored=%s",
            resolved_workspace_id,
            view.id,
            saved is not None,
        )
        return await self._public(server.row, redact_url=True, view=server)

    async def my_tools(self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID) -> WorkspaceMcpServerMyTools:
        resolved_workspace_id = await self._visible_workspace_id(user, workspace_id)
        view = await self._reached(resolved_workspace_id, server_id)
        server = view.row
        user_id = str(user.id)
        grants = await WorkspaceMcpServerGrantRepository(self.db).for_server(server.id, resolved_workspace_id)
        own = next((grant for grant in grants if grant.api_key_id is None and grant.user_id == user_id), None)
        decided_by: Literal["user", "everyone", "server"] = "user" if own is not None else "everyone"
        read_tools = _read_tools(server)
        patterns = expand_mcp_tool_patterns(list(own.tools) if own is not None else view.everyone_tools, read_tools)
        limit = view.tool_limit
        if limit is not None:
            # The organization's limit caps whatever rule decided.
            patterns = clip_mcp_tool_patterns(patterns, limit)
        ceiling, blocked = server.allowed_tools, server.blocked_tools or []
        # Of a rule that names only blocked tools, nothing is left.
        patterns = [pattern for pattern in patterns if pattern not in blocked]
        if not view.enabled:
            decided_by, patterns = "server", []
        within_ceiling = ceiling is None or any(is_mcp_tool_allowed(patterns, name) for name in ceiling)
        if not patterns or ceiling == [] or not within_ceiling:
            access: Literal["all", "some", "none"] = "none"
        elif "*" in patterns and ceiling is None and not blocked:
            access = "all"
        else:
            access = "some"

        health = WorkspaceMcpServerHealth.model_validate(server.health) if server.health is not None else None
        listed: tuple[list[str], dict[str, str], str] | None = None
        if health is not None and health.answered and health.tool_count is not None:
            listed = (health.tools, health.tool_descriptions, health.checked_at)
        elif access != "none" and server.credential_mode == McpCredentialMode.PER_USER:
            listed = await self._list_with_own_connection(server, user_id)
        if listed is None:
            return WorkspaceMcpServerMyTools(
                server_id=server.id, decided_by=decided_by, access=access, known=False, checked_at=None, tools=[]
            )
        names, descriptions, checked_at = listed
        tools = [
            McpToolSummary(name=name, description=descriptions.get(name), read_only=name in read_tools)
            for name in names
            if access != "none"
            and is_mcp_tool_exposed(name, allowed_tools=ceiling, blocked_tools=blocked)
            and is_mcp_tool_allowed(patterns, name)
        ]
        return WorkspaceMcpServerMyTools(
            server_id=server.id, decided_by=decided_by, access=access, known=True, checked_at=checked_at, tools=tools
        )

    async def _list_with_own_connection(
        self, server: WorkspaceMcpServer, user_id: str
    ) -> tuple[list[str], dict[str, str], str] | None:
        try:
            token = await _check_credential(server, self._tokens, user_id)
        except McpSignInRequiredError:
            return None
        # Ended before waiting on a remote server, as `_record_check` does.
        await self.db.commit()
        try:
            check = await _check(server, token)
        except McpCapacityUnavailable:
            return None
        mcp_server_contacts.observed(server.id, server.url, check, credential_mode=McpCredentialMode.PER_USER)
        if check.failure is not None:
            logger.info("MCP server tools not listed server_id=%s outcome=%s", server.id, check.failure)
            return None
        health = WorkspaceMcpServerHealth.from_check(None, check)
        return health.tools, health.tool_descriptions, health.checked_at

    async def _visible_workspace_id(self, user: User, workspace_id: uuid.UUID) -> uuid.UUID:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        return workspace.id

    async def start_connection(
        self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID, return_to: str | None
    ) -> McpConnectionStarted:
        """The connection belongs to the caller's request-plane user, so every key they own in the
        workspace reaches the server as them.
        """
        resolved_workspace_id = await self._visible_workspace_id(user, workspace_id)
        server = (await self._reached(resolved_workspace_id, server_id)).row
        user_id = str(user.id)
        if user_id not in await provision_attribution_users(self.db, [user_id]):
            raise McpConnectionSetupError("Your user was removed from this deployment, so it cannot hold a connection")
        url = await self._connection_service().start(
            server_id=server.id,
            user_id=user_id,
            return_to=return_to,
            identity_id=user.id,
            workspace_id=resolved_workspace_id,
        )
        return McpConnectionStarted(authorization_url=url)

    async def start_check_sign_in(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID, return_to: str | None
    ) -> McpConnectionStarted:
        """No connection is stored and the manager's own connection is untouched: finishing lists
        the tools once with the returned token, records health, and drops the token.
        """
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        user_id = str(user.id)
        if user_id not in await provision_attribution_users(self.db, [user_id]):
            raise McpConnectionSetupError("Your user was removed from this deployment, so it cannot sign in")
        url = await self._connection_service().start(
            server_id=server.id,
            user_id=user_id,
            return_to=return_to,
            identity_id=user.id,
            for_check=True,
            workspace_id=scope.workspace_id,
        )
        return McpConnectionStarted(authorization_url=url)

    async def start_shared_sign_in(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID, return_to: str | None
    ) -> McpConnectionStarted:
        """Finishing stores the account the manager signed in to as the server's one credential, in
        place of a token.
        """
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        self._require_per_user_support()
        # A token travels to the server from here on, so it is held to https.
        await _validate_url(server.url, has_token=True)
        user_id = str(user.id)
        if user_id not in await provision_attribution_users(self.db, [user_id]):
            raise McpConnectionSetupError("Your user was removed from this deployment, so it cannot sign in")
        url = await self._connection_service().start(
            server_id=server.id,
            user_id=user_id,
            return_to=return_to,
            identity_id=user.id,
            for_shared=True,
            workspace_id=scope.workspace_id,
        )
        return McpConnectionStarted(authorization_url=url)

    async def disconnect_shared(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID
    ) -> WorkspaceMcpServerPublic:
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        await self._connection_service().disconnect_shared(
            server_id=server.id, still_managed=lambda row: self._require_in(scope, row, server_id)
        )
        await self.db.refresh(server)
        # Made the organization's while the account was revoked upstream or the server was checked:
        # URL masked, left for its admins to check.
        if scope.workspace_id is not None and server.workspace_id != scope.workspace_id:
            return await self.get_server(user=user, workspace_id=scope.workspace_id, server_id=server_id)
        await self._record_check(server)
        if scope.workspace_id is not None and server.workspace_id != scope.workspace_id:
            return await self.get_server(user=user, workspace_id=scope.workspace_id, server_id=server_id)
        return await self._public(server)

    async def _record_after_sign_in(self, done: CompletedConnection) -> None:
        try:
            server = await self.db.get(WorkspaceMcpServer, done.server_id)
            if server is None:
                raise WorkspaceMcpServerNotFoundError(done.server_id)
            if server.url != done.server_url:
                # Edited since the sign-in: that edit ended the sign-in and runs its own check.
                return
            if done.shared:
                await self._record_check(server)
            # Not on an organization's server, whose health every workspace reads: this lists one
            # person's account.
            elif done.user_id is not None and server.workspace_id is not None:
                token = await _check_credential(server, self._tokens, done.user_id)
                if isinstance(token, str):
                    await self._record_check(server, check_token=token)
        except TenancyError as exc:
            logger.info(
                "MCP server not listed after sign-in server_id=%s reason=%s", done.server_id, type(exc).__name__
            )
        except DATABASE_ERRORS as exc:
            logger.warning(
                "MCP server not listed after sign-in server_id=%s error=%s",
                done.server_id,
                describe_database_error(exc),
            )

    async def complete_connection(
        self, *, user: User, state: str, code: str, iss: str | None = None
    ) -> McpConnectionCompleted:
        """A sign-in made to check a server ends in that check, run once with its token, which is
        then dropped and, where the authorization server allows it, revoked.
        """
        done = await self._connection_service().complete(state=state, code=code, identity_id=user.id, iss=iss)
        if done.check_token is not None:
            try:
                # Asked again: the caller may have lost the right to manage the workspace while
                # signing in.
                scope = await self._managed(user, done.workspace_id)
                server = await self._server_in(scope, done.server_id)
                if server.url != done.server_url:
                    # The URL was edited after the sign-in was approved: its token goes nowhere
                    # else.
                    logger.info("MCP check sign-in dropped server_id=%s reason=url_changed", done.server_id)
                    raise McpConnectionFlowError("The server changed while you were signing in. Start it again.")
                recorded = await self._record_check(server, required=True, check_token=done.check_token)
            finally:
                if done.revocation is not None:
                    McpConnectionService.revoke_in_background([done.revocation])
            if not recorded:
                raise WorkspaceMcpServerCheckBusyError
        else:
            await self._record_after_sign_in(done)
        return McpConnectionCompleted(
            server_id=done.server_id,
            workspace_id=done.workspace_id,
            server_name=done.server_name,
            server_scope=done.server_scope,
            return_to=done.return_to,
            checked=done.check_token is not None,
            shared=done.shared,
        )

    async def sign_in_link_preview(self, *, ticket: str, opened_by: User | None) -> McpSignInLinkPreview:
        target = await self._connection_service().read_link(ticket)
        identity = await self._dashboard_account(target.user_id)
        return McpSignInLinkPreview(
            server_name=target.server_name,
            server_host=target.server_host,
            user_label=self._sign_in_user_label(target, identity),
            opened_as=(opened_by.email or opened_by.full_name or str(opened_by.id)) if opened_by is not None else None,
            other_user=opened_by is not None
            and not McpConnectionService.sign_in_link_is_for(target.user_id, opened_by.id),
            needs_session=identity is not None,
        )

    async def _dashboard_account(self, user_id: str) -> User | None:
        try:
            parsed = uuid.UUID(user_id)
        except ValueError:
            return None
        # Only the canonical spelling names a dashboard account, as ``may_connect`` reads it.
        if str(parsed) != user_id:
            return None
        identities = await UserRepository(self.db).get_by_ids([parsed])
        return identities[0] if identities else None

    @staticmethod
    def _sign_in_user_label(target: SignInLinkTarget, identity: User | None) -> str:
        """A dashboard account's email, which it cannot choose freely; else a chosen name beside the
        user's ID.
        """
        if identity is not None and identity.email:
            return identity.email
        if identity is not None and identity.full_name:
            return f"{identity.full_name} (user ID {target.user_id})"
        if target.user_alias and target.user_alias != target.user_id:
            return f"{target.user_alias} (user ID {target.user_id})"
        return target.user_id

    async def start_from_sign_in_link(self, *, ticket: str, opened_by: User | None) -> LinkSignIn:
        """A link confirmed in a dashboard session is bound to it, so the holder cannot choose the
        account behind it; a loginless user's binds to the browser.
        """
        if opened_by is None:
            target = await self._connection_service().read_link(ticket)
            if await self._dashboard_account(target.user_id) is not None:
                logger.warning("MCP sign-in link refused reason=no_session server_id=%s", target.server_id)
                raise McpSignInLinkNeedsSessionError
        return await self._connection_service().start_from_link(
            ticket, opened_by=opened_by.id if opened_by is not None else None
        )

    async def my_connections(
        self, *, user: User, workspace_id: uuid.UUID, skip: int = 0, limit: int = 100
    ) -> McpConnectionsPublic:
        resolved_workspace_id = await self._visible_workspace_id(user, workspace_id)
        organization_id = await WorkspaceRepository(self.db).get_organization_id(resolved_workspace_id)
        server_ids = await WorkspaceMcpServerRepository(self.db).ids_in_workspace(
            resolved_workspace_id, organization_id
        )
        connections = McpUserConnectionRepository(self.db)
        count = await connections.count_for_user(str(user.id), server_ids)
        rows = await connections.for_user(str(user.id), server_ids, skip=skip, limit=min(limit, _MAX_LIST_LIMIT))
        return McpConnectionsPublic(
            count=count,
            data=[
                McpConnectionPublic(
                    server_id=row.server_id,
                    connected_at=row.created_at,
                    updated_at=row.updated_at,
                    expires_at=row.expires_at,
                    renewable=row.encrypted_refresh_token is not None,
                )
                for row in rows
            ],
        )

    async def disconnect(self, *, user: User, workspace_id: uuid.UUID, server_id: uuid.UUID) -> None:
        resolved_workspace_id = await self._visible_workspace_id(user, workspace_id)
        server = (await self._reached(resolved_workspace_id, server_id, all_states=True)).row
        await self._connection_service().disconnect(server_id=server.id, user_id=str(user.id))

    async def server_connections(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID, skip: int = 0, limit: int = 100
    ) -> McpServerConnectionsPublic:
        """The caller's own connection comes first so a page the dashboard shows is the one this
        returns.
        """
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        connections = McpUserConnectionRepository(self.db)
        count = await connections.count_for_server(server.id)
        rows = await connections.for_server(
            server.id, skip=skip, limit=min(limit, _MAX_LIST_LIMIT), first_user_id=str(user.id)
        )
        identity_ids: dict[str, uuid.UUID] = {}
        for row in rows:
            try:
                parsed = uuid.UUID(row.user_id)
            except ValueError:
                continue
            # Only the canonical spelling names a dashboard account: another spelling of the same
            # digits is a request-plane user of its own.
            if str(parsed) == row.user_id:
                identity_ids[row.user_id] = parsed
        identities = {
            identity.id: identity for identity in await UserRepository(self.db).get_by_ids(identity_ids.values())
        }
        data: list[McpServerConnectionPublic] = []
        for row in rows:
            identity = identities.get(identity_ids[row.user_id]) if row.user_id in identity_ids else None
            data.append(
                McpServerConnectionPublic(
                    user_id=row.user_id,
                    email=identity.email if identity is not None else None,
                    full_name=identity.full_name if identity is not None else None,
                    connected_at=row.created_at,
                    updated_at=row.updated_at,
                )
            )
        return McpServerConnectionsPublic(data=data, count=count)

    async def remove_connection(
        self, *, user: User, workspace_id: uuid.UUID | None, server_id: uuid.UUID, user_id: str
    ) -> None:
        scope = await self._managed(user, workspace_id)
        server = await self._server_in(scope, server_id)
        await self._connection_service().disconnect(
            server_id=server.id, user_id=user_id, still_managed=lambda row: self._require_in(scope, row, server_id)
        )


__all__ = [
    "MAX_ALLOWED_TOOLS",
    "MAX_MCP_SERVERS_PER_WORKSPACE",
    "MAX_GRANTS_PER_SERVER",
    "McpServerSummary",
    "McpSharedAccountPublic",
    "McpSignInLinkPreview",
    "RequestMcpServers",
    "WorkspaceMcpServerAccess",
    "WorkspaceMcpServerAccessCheck",
    "WorkspaceMcpServerGrantPublic",
    "WorkspaceMcpServerGrantUpdate",
    "WorkspaceMcpServerGrantsCreate",
    "WorkspaceMcpServerKeyAccess",
    "WorkspaceMcpServerMyTools",
    "McpToolSummary",
    "WorkspaceMcpServerCheckRequest",
    "WorkspaceMcpServerCreate",
    "WorkspaceMcpServerSettingsUpdate",
    "McpServerFoldCandidates",
    "McpServerPromote",
    "McpServerWorkspaceSettings",
    "WorkspaceMcpServerHealth",
    "WorkspaceMcpServerPublic",
    "WorkspaceMcpServerService",
    "WorkspaceMcpServerUpdate",
    "WorkspaceMcpServers",
    "WorkspaceMcpServersPublic",
    "list_reachable_mcp_servers",
    "resolve_workspace_mcp_server",
    "resolve_workspace_mcp_servers",
]
