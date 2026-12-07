"""ORM tables for gateway-run tools, the executor column's vocabulary, and the web search policy a request reads."""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime
from gateway.models.secret_fields import redact_secret_like_values


class SearchToolCredential(Base):
    """A search or fetch instance configured at runtime through the dashboard.

    The database counterpart of a ``search_tools:`` or ``fetch_tools:`` entry in
    config.yml, as ``kind`` says: it is merged over the config-file entries of
    its kind at runtime (see ``services/tools/_search_tool_overlay``), with the
    stored row winning on a name collision. ``kind`` is fixed when the row is
    created, and ``fetch_tool`` is a search row's enrichment instance. The API
    key is held encrypted (``secret_box``) and is optional, because a
    ``searxng`` backend is normally keyless; ``last4`` is kept in clear only so
    the UI can show which key is set without ever decrypting.
    """

    __tablename__ = "search_tool_credentials"

    name: Mapped[str] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(default="search", server_default="search")
    provider: Mapped[str] = mapped_column()
    fetch_tool: Mapped[str | None] = mapped_column()
    api_base: Mapped[str | None] = mapped_column()
    encrypted_api_key: Mapped[str | None] = mapped_column()
    last4: Mapped[str | None] = mapped_column()
    # Named for its unit; the config-file key it stands in for is plain ``timeout``,
    # and ``to_public_dict`` / the overlay entry both use that name.
    timeout_seconds: Mapped[float | None] = mapped_column()
    # Free-form provider options, which can carry a credential, so they are held
    # the way the API key above is.
    encrypted_options: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    def to_public_dict(self, options: dict[str, Any] | None) -> dict[str, Any]:
        """Serialize for the API. Never includes the secret, only ``last4``.

        ``options`` is passed in rather than read off the row, because the row
        holds it encrypted and decrypting belongs to the service layer. It is
        free-form, so it is masked by key name in case it holds a credential.
        """
        return {
            "name": self.name,
            "kind": self.kind,
            "provider": self.provider,
            "fetch_tool": self.fetch_tool,
            "api_base": self.api_base,
            "last4": self.last4,
            "timeout": self.timeout_seconds,
            "options": redact_secret_like_values(options) or {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class McpCredentialMode(StrEnum):
    """Whose credential the gateway sends to a stored MCP server."""

    SHARED = "shared"
    """The workspace's one credential, for every caller: a stored token, or an account a manager signed in to."""
    PER_USER = "per_user"
    """The calling user's own connection, made by signing in to the server; no shared token is sent."""


class WorkspaceMcpServer(Base):
    """One stored MCP server, a workspace's own or its organization's, referenced by id from a request.

    Ported from otari-ai's ``mcp_server`` table (otari#658). A request names
    stored servers with ``mcp_server_ids``, resolved here against the
    workspace the request's key belongs to. There is no deployment-wide MCP
    server list for these rows to narrow, which is why MCP is the stated
    exception to the "a workspace row never grants" rule in
    ``src/gateway/AGENTS.md``.

    A shared server's credential is either that bearer token or its ``McpSharedConnection``, the
    account a manager signed in to for everyone, never both.

    ``encrypted_token`` holds the server's bearer token, Fernet-encrypted with
    ``OTARI_SECRET_KEY`` (``services/secret_box.py``), the same treatment
    ``ProviderCredential.encrypted_api_key`` gets. Nothing serializes it: the
    public shape carries ``has_token`` and no prefix or suffix of the value,
    because unlike a provider key's ``last4`` there is no operator workflow
    here that needs to tell two tokens apart at a glance.

    ``enabled`` is a workspace-level off switch that keeps the row and its
    token: a disabled server is skipped at resolve rather than refusing the
    request, so a caller whose stored id list outlives one server's
    decommissioning still gets the rest.

    ``workspace_id`` is null on an organization server, which every workspace of
    ``organization_id`` reaches, each through its own
    :class:`WorkspaceMcpServerOverride`. On such a server ``allowed_tools``,
    ``everyone_tools``, ``attach_by_default`` and ``enabled`` are the
    organization's ceiling, default access, default attach and master switch.

    CASCADE on both: a server means nothing without its workspace or its
    organization.
    """

    __tablename__ = "workspace_mcp_servers"
    __table_args__ = (
        # Duplicate names within one workspace are rejected at the database, not
        # only in the service layer, so two concurrent creates cannot both land
        # (otari#658's third Definition-of-Done item). The name is what an
        # operator recognizes a server by and what the tool loop labels its
        # tools with, so collapsing two onto one name would silently hide a
        # server.
        UniqueConstraint("workspace_id", "name", name="uq_workspace_mcp_servers_workspace_name"),
        # The same rule among an organization's own servers, which the constraint above
        # cannot see: a null workspace_id never collides.
        Index(
            "uq_workspace_mcp_servers_organization_name",
            "organization_id",
            "name",
            unique=True,
            postgresql_where=text("workspace_id IS NULL"),
            sqlite_where=text("workspace_id IS NULL"),
        ),
        # The target of the override table's composite FK, which pins an override to a
        # server of its own organization. It also serves as the organization_id index.
        UniqueConstraint("organization_id", "id", name="uq_workspace_mcp_servers_organization_id"),
        # A workspace server's organization is its workspace's. Not checked on an organization server.
        ForeignKeyConstraint(
            ["organization_id", "workspace_id"],
            ["workspace.organization_id", "workspace.id"],
            ondelete="CASCADE",
            name="fk_workspace_mcp_servers_workspace_organization",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(nullable=False)
    url: Mapped[str] = mapped_column(nullable=False)
    encrypted_token: Mapped[str | None] = mapped_column(Text, default=None)
    purpose_hint: Mapped[str | None] = mapped_column(Text, default=None)
    allowed_tools: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False)
    # What every key of the workspace may call, as tool patterns ('*', a name,
    # 'prefix*', or '@read' for read_tools); [] denies everyone. A grant for a
    # key or its owner overrides it.
    everyone_tools: Mapped[list[str]] = mapped_column(
        JSON, default=lambda: ["*"], server_default='["*"]', nullable=False
    )
    # The tools a manager labeled read, which an access rule's '@read' stands for.
    # Null until a manager edits them: '@read' then stands for ``read_tools_hinted``.
    read_tools: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    # The tools the server marked read-only the first time its tools were listed, kept as they were then:
    # a later listing never changes them, so a server relabeling a tool cannot widen '@read'.
    # Null until that first listing.
    read_tools_hinted: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    # Whose credential a call carries: the workspace's one token, or the calling user's own connection.
    credential_mode: Mapped[str] = mapped_column(
        String, default=McpCredentialMode.SHARED, server_default=McpCredentialMode.SHARED, nullable=False
    )
    # The OAuth client users of a per-user server sign in through, in the shape ``StoredMcpOAuthClient``
    # reads: a manager's own, or one the gateway registered itself. Its secret is encrypted inside it.
    oauth_client: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # The authorization server's issuer, token endpoint and revocation endpoint the first sign-in
    # through ``oauth_client`` discovered. A later discovery naming another of any is refused rather
    # than sent the client's secret, and a secret is sent nowhere while they are unset: a manager
    # saving the client again clears them, and the next sign-in sets them.
    oauth_client_issuer: Mapped[str | None] = mapped_column(Text, default=None)
    oauth_client_token_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    oauth_client_revocation_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    # Whether a model request from any key of the workspace gets this server without naming it.
    attach_by_default: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    # What the gateway last learned by talking to the server, from a manager's
    # check or a real request, in the shape ``WorkspaceMcpServerHealth``
    # publishes; null until either has happened, and cleared when the URL, the
    # token or the allow-list changes, since it described the old ones.
    health: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # Advanced each time a manager ends the shared account, so a shared sign-in started before
    # that cannot store its account when it finishes.
    shared_account_generation: Mapped[int] = mapped_column(default=0, server_default=text("0"), nullable=False)
    # ``UtcDateTime`` for the same reason ``WorkspaceBudgetDefault``'s are: these
    # go over the wire and a naive SQLite round-trip would drop the offset.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceMcpServerLogo(Base):
    """How a workspace shows one of its MCP servers: a logo an admin uploaded, and the tile choice.

    Kept apart from the logos the gateway fetches, so no fetch or catalog sync ever overwrites it.
    A row exists only once an admin changed something. CASCADE: it means nothing without its server.
    """

    __tablename__ = "workspace_mcp_server_logos"

    server_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="CASCADE"), primary_key=True
    )
    # A PNG, 256 px square, sniffed on upload. Null when the admin set only the tile.
    content: Mapped[bytes | None] = mapped_column(LargeBinary, default=None)
    etag: Mapped[str | None] = mapped_column(String, default=None)
    luminance: Mapped[float | None] = mapped_column(Float, default=None)
    tile: Mapped[str] = mapped_column(String, default="auto", server_default="auto", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
    )


class WorkspaceMcpServerGrant(Base):
    """An exception to a stored MCP server's ``everyone_tools``, for one key or one user.

    Exactly one of ``api_key_id`` and ``user_id`` is set. A key's own grant decides
    over its owner's, and either decides over the server's ``everyone_tools``;
    ``tools`` holds patterns in the same grammar, and ``[]`` denies. The server's
    ``allowed_tools`` stays a ceiling over all of them.

    ``workspace_id`` is the workspace the grant applies in: a workspace server's own,
    or one of the workspaces an organization server reaches, so one user may hold a
    grant per workspace on an organization server.

    CASCADE on all four: a grant means nothing without its server, its workspace, its key or its user.
    """

    __tablename__ = "workspace_mcp_server_grants"
    __table_args__ = (
        CheckConstraint("(api_key_id IS NULL) <> (user_id IS NULL)", name="ck_workspace_mcp_server_grants_one_subject"),
        UniqueConstraint(
            "server_id", "workspace_id", "api_key_id", name="uq_workspace_mcp_server_grants_server_workspace_key"
        ),
        UniqueConstraint(
            "server_id", "workspace_id", "user_id", name="uq_workspace_mcp_server_grants_server_workspace_user"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    server_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    tools: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceMcpServerOverride(Base):
    """One workspace's settings on one organization server.

    No row means the workspace inherits everything from the server. ``organization_tools``
    is the organization's limit for this workspace, in the tool pattern grammar: null sets
    no extra limit, and ``[]`` turns the server off for the workspace where its own admin
    cannot turn it back on. The other three are the workspace admin's: ``enabled`` is
    their off switch, and a null ``everyone_tools`` or ``attach_by_default`` takes the
    server's own. A row left with only these defaults is deleted rather than stored.

    CASCADE on the workspace and the server, through composite keys that hold both to the
    override's own organization.
    """

    __tablename__ = "workspace_mcp_server_overrides"
    __table_args__ = (
        UniqueConstraint("workspace_id", "server_id", name="uq_workspace_mcp_server_overrides_workspace_server"),
        ForeignKeyConstraint(
            ["organization_id", "workspace_id"], ["workspace.organization_id", "workspace.id"], ondelete="CASCADE"
        ),
        ForeignKeyConstraint(
            ["organization_id", "server_id"],
            ["workspace_mcp_servers.organization_id", "workspace_mcp_servers.id"],
            ondelete="CASCADE",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # The unique constraint above leads with it, so it needs no index of its own.
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    server_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    organization_tools: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    enabled: Mapped[bool] = mapped_column(default=True, server_default=true(), nullable=False)
    everyone_tools: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    attach_by_default: Mapped[bool | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class McpServerAlias(Base):
    """The id a workspace's own copy of a server had before it was folded into an organization server.

    A caller in ``workspace_id`` naming ``old_id`` reaches ``server_id`` instead, so ids stored
    in agents and sign-in links handed out before the fold keep working there.

    CASCADE on both, through composite keys that hold the workspace and the server to one organization:
    an alias means nothing without its workspace or the server it names.
    """

    __tablename__ = "mcp_server_aliases"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "workspace_id"], ["workspace.organization_id", "workspace.id"], ondelete="CASCADE"
        ),
        ForeignKeyConstraint(
            ["organization_id", "server_id"],
            ["workspace_mcp_servers.organization_id", "workspace_mcp_servers.id"],
            ondelete="CASCADE",
        ),
    )

    old_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    server_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class McpUserConnection(Base):
    """One user's own sign-in to a per-user stored MCP server: the tokens its calls carry.

    Keyed on the server and the request-plane user a key bills to, so every key that user owns in the
    server's workspace reaches the server as them. Both tokens are Fernet-encrypted as
    ``WorkspaceMcpServer.encrypted_token`` is, and nothing serializes either. ``client_id``,
    ``client_auth_method``, ``token_endpoint`` and ``resource`` are what a refresh sends, kept from the
    sign-in that issued the grant.

    CASCADE on both: a connection means nothing without its server or its user.
    """

    __tablename__ = "mcp_user_connections"
    __table_args__ = (UniqueConstraint("server_id", "user_id", name="uq_mcp_user_connections_server_user"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    server_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    encrypted_access_token: Mapped[str] = mapped_column(Text, nullable=False)
    encrypted_refresh_token: Mapped[str | None] = mapped_column(Text, default=None)
    # Null when the authorization server stated no lifetime: the token is used until the server refuses it.
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    scope: Mapped[str | None] = mapped_column(Text, default=None)
    client_id: Mapped[str] = mapped_column(Text, nullable=False)
    client_auth_method: Mapped[str] = mapped_column(String, nullable=False)
    token_endpoint: Mapped[str] = mapped_column(Text, nullable=False)
    revocation_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    resource: Mapped[str | None] = mapped_column(Text, default=None)
    # The server URL the sign-in was made for. A token is only ever sent to that URL.
    server_url: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class McpSharedConnection(Base):
    """A shared stored MCP server's one account: the tokens every caller's calls carry.

    A workspace manager got them by signing in to the server for everyone, in place of pasting a
    bearer token. One per server, so it is keyed on the server alone, and it holds what a user's
    connection holds, encrypted the same way. ``connected_by`` is the dashboard identity that signed
    in, kept to say who did; the account goes on serving the workspace when that person leaves.

    CASCADE on the server: the account means nothing without it. SET NULL on the identity.
    """

    __tablename__ = "mcp_shared_connections"

    server_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="CASCADE"), primary_key=True
    )
    connected_by: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), default=None, index=True
    )
    encrypted_access_token: Mapped[str] = mapped_column(Text, nullable=False)
    encrypted_refresh_token: Mapped[str | None] = mapped_column(Text, default=None)
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    scope: Mapped[str | None] = mapped_column(Text, default=None)
    client_id: Mapped[str] = mapped_column(Text, nullable=False)
    client_auth_method: Mapped[str] = mapped_column(String, nullable=False)
    token_endpoint: Mapped[str] = mapped_column(Text, nullable=False)
    revocation_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    resource: Mapped[str | None] = mapped_column(Text, default=None)
    # The server URL the sign-in was made for. A token is only ever sent to that URL.
    server_url: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class McpOAuthFlow(Base):
    """A sign-in to a per-user MCP server that has started and not yet come back.

    Keyed on the SHA-256 of the ``state`` sent to the authorization server, so the row cannot be
    replayed from a database read. It names the user and the server the sign-in is for, holds the PKCE
    verifier encrypted, and is deleted when the callback consumes it or when it expires.
    ``identity_id`` is the dashboard identity that started it, which must also be the one that finishes
    it; null for a sign-in started outside a dashboard session. ``for_check`` marks a manager's sign-in
    made only to check the server: its tokens list the server's tools once and are then discarded, and
    it never becomes a connection. ``for_shared`` marks a manager's sign-in for everyone, on a shared
    server: its tokens become the server's ``McpSharedConnection`` and nobody's own.
    ``workspace_id`` is the workspace it started from, whose membership decides whether it may finish:
    an organization's server belongs to none. Null on a sign-in started before it was recorded.

    CASCADE on all three: a sign-in means nothing without its server, its user or its workspace.
    """

    __tablename__ = "mcp_oauth_flows"

    state_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    server_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), default=None, index=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    identity_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    encrypted_code_verifier: Mapped[str] = mapped_column(Text, nullable=False)
    client_id: Mapped[str] = mapped_column(Text, nullable=False)
    client_auth_method: Mapped[str] = mapped_column(String, nullable=False)
    token_endpoint: Mapped[str] = mapped_column(Text, nullable=False)
    revocation_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    resource: Mapped[str | None] = mapped_column(Text, default=None)
    redirect_uri: Mapped[str] = mapped_column(Text, nullable=False)
    scope: Mapped[str | None] = mapped_column(Text, default=None)
    # The server URL the sign-in was started for: its tokens are stored for this URL or not at all.
    server_url: Mapped[str] = mapped_column(Text, nullable=False)
    # The authorization server the sign-in went to, and whether it said it sends ``iss`` back
    # (RFC 9207): what tells this sign-in's answer from another server's on the one redirect URI.
    issuer: Mapped[str | None] = mapped_column(Text, default=None)
    requires_iss: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    return_to: Mapped[str | None] = mapped_column(Text, default=None)
    for_check: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    for_shared: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    # The server's ``shared_account_generation`` a shared sign-in started at.
    shared_account_generation: Mapped[int | None] = mapped_column(default=None)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


class McpSignInLinkUse(Base):
    """A conversation's sign-in link that has started its sign-in, so it cannot start another.

    Keyed on the SHA-256 of the link's sealed ticket, never the ticket itself, so a database read
    gives nobody a link to open. ``expires_at`` is no earlier than the moment the link itself stops
    working, after which the row records nothing a link could still need and is deleted.
    """

    __tablename__ = "mcp_sign_in_link_uses"

    ticket_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


class McpServerRequestStatus(StrEnum):
    """Where a member's request for a catalog server stands."""

    PENDING = "pending"
    APPROVED = "approved"
    DECLINED = "declined"
    WITHDRAWN = "withdrawn"


class McpServerRequest(Base):
    """A member asking a workspace's managers to add one server of the MCP catalog.

    ``catalog_name`` is the catalog's own identifier, and ``title`` and ``url`` are copied from the
    catalog entry when the request is made, so the request still says what was asked for once a
    sync has changed or removed that entry. A requester holds at most one pending request per
    workspace and catalog server, which the partial unique index enforces; several members may ask
    for the same one. ``server_id`` is the stored server an approval produced. ``acknowledged_at``
    is when the requester stopped needing to be shown the answer: they dismissed it, asked again, or
    the server arrived after a decline.

    CASCADE on the workspace and the requester: a request means nothing without either. SET NULL on
    who decided it and on the server it produced, so the answer outlives both.
    """

    __tablename__ = "mcp_server_requests"
    __table_args__ = (
        Index(
            "uq_mcp_server_requests_pending",
            "workspace_id",
            "catalog_name",
            "requester_id",
            unique=True,
            postgresql_where=text("status = 'pending'"),
            sqlite_where=text("status = 'pending'"),
        ),
        Index("ix_mcp_server_requests_workspace_status", "workspace_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    catalog_name: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    url: Mapped[str] = mapped_column(String, nullable=False)
    requester_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True
    )
    note: Mapped[str | None] = mapped_column(Text, default=None)
    status: Mapped[str] = mapped_column(
        String, default=McpServerRequestStatus.PENDING, server_default=McpServerRequestStatus.PENDING, nullable=False
    )
    decided_by: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), default=None, index=True
    )
    decided_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # A manager's words to the requester when declining.
    decision_reason: Mapped[str | None] = mapped_column(Text, default=None)
    server_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace_mcp_servers.id", ondelete="SET NULL"), default=None, index=True
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class CodeExecutor(StrEnum):
    """Who runs the code a request's code-execution tool asks for.

    Values are read without regard to case or surrounding whitespace.
    """

    AUTO = "auto"
    """Per attempt: the provider when that attempt's model runs this tool natively, else Otari."""
    OTARI = "otari"
    """Always the configured code-execution backend, whatever the provider offers."""
    PROVIDER = "provider"
    """Always the provider: the declaration is forwarded untouched."""

    @classmethod
    def parse(cls, value: object) -> "CodeExecutor | None":
        """The member for a stored or wire value, or ``None`` for anything else."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            return None
        try:
            return cls(value.strip().lower())
        except ValueError:
            return None


class SandboxProvider(StrEnum):
    """What runs the code a code-execution tool call asks for, chosen per deployment.

    Values are read without regard to case or surrounding whitespace.
    """

    PROTOCOL = "protocol"
    """A backend at ``sandbox_url`` that speaks the published code-execution protocol."""
    E2B = "e2b"
    """E2B's hosted sandboxes, driven from this process."""
    BOXD = "boxd"
    """boxd's isolated cloud machines, driven from this process."""

    @classmethod
    def parse(cls, value: object) -> "SandboxProvider | None":
        """The member for a configured value, ``PROTOCOL`` for a blank one, or ``None`` for anything else."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls.PROTOCOL
        if not isinstance(value, str):
            return None
        normalized = value.strip().lower()
        if not normalized:
            return cls.PROTOCOL
        try:
            return cls(normalized)
        except ValueError:
            return None


class WorkspaceCodeExecutionPolicy(Base):
    """A workspace's policy over the deployment-wide code-execution sandbox.

    The sandbox itself stays deployment-wide (``sandbox_url`` and its
    credential are operator concerns and never move here, see
    ``src/gateway/AGENTS.md``); this row says who on that deployment may ask
    for it and within which limits. Resolved at admission by
    ``prepare_gateway_tools`` and applied to the tool loop.

    A row may only *narrow*: ``enabled=False`` refuses the tool for this
    workspace, and the two limits are floored against the values a request
    would otherwise get. No row means no narrowing, which is what keeps a
    deployment that configures nothing behaving as it did (#655/#678).

    ``workspace_id`` is the primary key: a workspace has one policy or none,
    so there is nothing else to identify a row by. It is a real foreign key
    with ``CASCADE``, like ``workspace_budget_defaults``: nothing else names
    the row, so it rides the workspace's own delete.

    ``image`` and ``tools`` reach the same two decisions the hosted
    ``CodeExecutionConfig`` carries (#740). Neither breaks the rule above:
    ``image`` may only name something the deployment's operator has already
    curated into ``sandbox_allowed_session_images``, so a workspace picks from an
    operator's shelf rather than pointing the gateway at an image of its own,
    and ``tools`` may only remove tool kinds from what the sandbox backend
    already serves.
    """

    __tablename__ = "workspace_code_execution_policies"
    __table_args__ = (
        # Both limits are ceilings that get floored into an effective value, so
        # zero or negative is a storage error rather than a stricter policy: it
        # would floor the loop to nothing runnable while reading as configured.
        # The request schemas refuse it first; these are the backstop for a
        # writer that is not the service.
        CheckConstraint(
            "max_iterations IS NULL OR max_iterations > 0",
            name="ck_workspace_code_execution_policies_max_iterations_positive",
        ),
        CheckConstraint(
            "exec_timeout_s IS NULL OR exec_timeout_s > 0",
            name="ck_workspace_code_execution_policies_exec_timeout_positive",
        ),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False)
    # NULL means "no workspace default": the request's own hint, then the
    # deployment's, then the backend's built-in, exactly as today.
    default_purpose_hint: Mapped[str | None] = mapped_column(Text, default=None)
    # Both NULL-able ceilings, applied with ``min`` against what the request
    # would otherwise get, so a value above the deployment ceiling narrows
    # nothing rather than raising it.
    max_iterations: Mapped[int | None] = mapped_column(default=None)
    exec_timeout_s: Mapped[int | None] = mapped_column(default=None)
    # NULL means "no workspace image": whatever the deployment names in
    # ``sandbox_session_image``, and failing that whatever the sandbox backend runs by
    # default, which is what every request got before this column existed.
    # ``String(255)`` rather than ``Text`` to match the hosted column's own
    # bound; an image reference that long is already pathological.
    image: Mapped[str | None] = mapped_column(String(255), default=None)
    # NULL means "no workspace tool allow-list": the backend offers what it
    # offers. A stored list is an intersection, never a union, so it can only
    # take tool kinds away. JSON rather than a child table for the same reason
    # ``WorkspaceWebSearchConfig`` stores its domain lists that way: short, read
    # whole, and nothing queries into it.
    tools: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # NULL means "no workspace pin": the deployment's ``code_execution_executor``
    # (and, where it leaves room, the request's header) decides who runs a
    # provider-named code-execution declaration. A stored value is a pin the
    # request cannot argue with. One of ``CodeExecutor``'s values; the service
    # refuses anything else, and the column is sized for that vocabulary.
    executor: Mapped[str | None] = mapped_column(String(16), default=None)
    # ``UtcDateTime`` for the same reason ``WorkspaceBudgetDefault`` uses it:
    # these are serialized with ``.isoformat()`` for the dashboard, and a plain
    # ``DateTime(timezone=True)`` round-trips naive on SQLite.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceWebSearchConfig(Base):
    """A workspace's configuration over the web search it runs on.

    What the workspace searches with is the deployment's instance, or its
    organization's own key (:class:`OrgWebSearchKey`), which this row never
    holds; this row says whether the workspace may search and how its searches
    are constrained. Resolved at admission by ``prepare_gateway_tools``.

    A row may only *narrow*: ``enabled=False`` refuses ``otari_web_search`` for
    the workspace, ``max_results`` is floored against what the request asked
    for, ``blocked_domains`` is added to the request's own block-list, and
    ``allowed_domains`` intersects the request's. No row means no narrowing,
    which is what keeps a deployment that configures nothing behaving as it did
    (#655/#678).

    ``workspace_id`` is the primary key, and a real foreign key with
    ``CASCADE``, for the same reasons as :class:`WorkspaceCodeExecutionPolicy`
    next door: one row per workspace, and nothing else names it.

    There is deliberately no ``provider`` column, which the hosted config
    carries: on this deployment the operator picks the backend by pointing
    ``web_search_url`` somewhere, so a provider named here would either be inert
    or would ask the gateway to reach an endpoint the operator did not choose,
    which is the one thing the narrowing rule forbids.
    """

    __tablename__ = "workspace_web_search_configs"
    __table_args__ = (
        # ``max_results`` is floored into an effective value, so zero or less is
        # a storage error rather than a stricter policy: it would ask for a
        # search that can return nothing while reading as configured. The
        # request schema refuses it first; this is the backstop for a writer
        # that is not the service.
        CheckConstraint(
            "max_results IS NULL OR max_results > 0",
            name="ck_workspace_web_search_configs_max_results_positive",
        ),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    # ``server_default`` mirrors the migration so autogenerate sees no drift, and
    # so a row written by anything other than this mapping still gets a value.
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False, server_default=true())
    # NULL means "no workspace ceiling": the request's own value, then the
    # deployment's, then the backend's built-in, exactly as today.
    max_results: Mapped[int | None] = mapped_column(default=None)
    # NULL means "no workspace default": the request's own hint, then the
    # deployment's, then the backend's built-in.
    purpose_hint: Mapped[str | None] = mapped_column(Text, default=None)
    # Two domain lists and an opaque provider bag, stored as JSON for the same
    # reason the hosted table does: they are short, they are read whole, and
    # nothing queries into them. ``JSON`` rather than ``JSONB`` to match every
    # other JSON column here, which has to work on SQLite too.
    allowed_domains: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    blocked_domains: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # Provider-specific knobs (Tavily's ``search_depth``, say). Opaque here and
    # forwarded to the backend, which is what lets a new provider need no
    # migration; the adapter in front of it whitelists what it understands.
    provider_options: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # NULL means "no workspace pin": the deployment's ``web_search_intercept`` and the
    # request's header decide who runs a provider-named search or fetch keyword, as
    # ``WorkspaceCodeExecutionPolicy.executor`` does for code. One of ``CodeExecutor``'s values.
    search_executor: Mapped[str | None] = mapped_column(String(16), default=None)
    fetch_executor: Mapped[str | None] = mapped_column(String(16), default=None)
    # ``UtcDateTime`` for the same reason ``WorkspaceCodeExecutionPolicy`` uses
    # it: these are serialized with ``.isoformat()`` for the dashboard, and a
    # plain ``DateTime(timezone=True)`` round-trips naive on SQLite. The Python
    # default is what every write here uses; ``server_default`` is the backstop
    # for a writer that is not this mapping, matching ``workspace`` itself.
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class OrgWebSearchKey(Base):
    """One web search or fetch provider key an organization brings, for its workspaces' calls.

    The search counterpart of ``OrgProviderKey`` (``models/provider_keys.py``), decided
    at otari-ai#1748 and mozilla-ai/otari#1724: archival, one default per organization
    and kind, and per-workspace pin or turn-off overrides
    (:class:`WorkspaceWebSearchKeyOverride`). A workspace with a usable key of a kind
    uses it for that kind's calls; any other workspace uses the deployment's own
    instance, which this table never changes. The two never merge.

    ``kind`` is ``search`` or ``fetch`` and never changes: a search key serves the
    search tool, a fetch key the fetch tool and the enrichment of search hits.
    ``provider`` is one the libraries serve for the kind. ``encrypted_api_key`` is
    Fernet-encrypted with ``OTARI_SECRET_KEY`` (``services/secret_box.py``) and never
    serialized, and ``None`` for a provider that takes no key; ``last4`` is what an
    operator tells two keys apart by. ``api_base`` and ``options`` are the key's own
    endpoint and provider options, ``None`` for the provider's defaults.
    ``fetch_tool`` is ``none`` on a search key whose searches read no page of their
    hits, and ``None`` otherwise.

    CASCADE: an organization-owned credential means nothing once its organization is gone.
    """

    __tablename__ = "org_web_search_keys"
    __table_args__ = (
        UniqueConstraint(
            "organization_id", "kind", "provider", "name", name="uq_org_web_search_keys_org_kind_provider_name"
        ),
        # One live default per (organization, kind), arbitrated by the database
        # so two concurrent "set default" calls cannot both win.
        Index(
            "uq_org_web_search_keys_org_kind_default",
            "organization_id",
            "kind",
            unique=True,
            postgresql_where=text("is_org_default AND archived_at IS NULL"),
            sqlite_where=text("is_org_default AND archived_at IS NULL"),
        ),
        # The target of the override table's composite FK, which pins an override
        # to a key of its own organization.
        UniqueConstraint("organization_id", "id", name="uq_org_web_search_keys_org_id"),
        # The request schema refuses any other kind first; this is the backstop for
        # a writer that is not the service.
        CheckConstraint("kind IN ('search', 'fetch')", name="ck_org_web_search_keys_kind"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False, default="search", server_default="search")
    provider: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    api_base: Mapped[str | None] = mapped_column(String(1024), default=None)
    fetch_tool: Mapped[str | None] = mapped_column(String(255), default=None)
    # Free-form provider options, which can carry a credential, so they are held
    # the way the API key below is.
    encrypted_options: Mapped[str | None] = mapped_column(Text, default=None)
    encrypted_api_key: Mapped[str | None] = mapped_column(Text, default=None)
    last4: Mapped[str | None] = mapped_column(String(8), default=None)
    archived_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    is_org_default: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class WorkspaceWebSearchKeyOverride(Base):
    """A workspace's departure from its organization's web search keys for one key.

    No row means the workspace inherits. A row pins the key as the workspace's own
    (``is_default``) or turns it off for the workspace (``disabled``); a row with
    neither is deleted rather than stored.
    """

    __tablename__ = "workspace_web_search_key_overrides"
    __table_args__ = (
        UniqueConstraint("workspace_id", "org_web_search_key_id", name="uq_workspace_web_search_key_overrides_ws_key"),
        # Composite, so an override can only name a key of the workspace's own organization.
        ForeignKeyConstraint(
            ["organization_id", "org_web_search_key_id"],
            ["org_web_search_keys.organization_id", "org_web_search_keys.id"],
            ondelete="CASCADE",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    org_web_search_key_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    is_default: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    disabled: Mapped[bool] = mapped_column(default=False, nullable=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class WebToolCredentialSource(StrEnum):
    """Where a workspace's web search or fetch credential came from."""

    # The organization's own key, read from this deployment's rows.
    ORG = "org"


@dataclass(frozen=True)
class WebToolCredential:
    """A provider and key a workspace's web tool uses in place of the deployment's instance.

    The base of :class:`WebSearchCredential` and :class:`WebFetchCredential`,
    which are distinct types so a search key never serves a fetch, nor a fetch
    key a search: each one's ``options`` are its own tool's.

    ``api_key`` is ``None`` for a provider that takes none, such as ``searxng``.
    The key, ``api_base`` and ``options`` are left out of the ``repr``, so a log
    line or an error that prints the record never prints the key, nor a tenant's
    endpoint, which can name a private host or carry userinfo.
    """

    provider: str
    source: WebToolCredentialSource
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = field(default=None, repr=False)
    options: Mapping[str, Any] = field(default=MappingProxyType({}), repr=False, hash=False)


@dataclass(frozen=True)
class WebSearchCredential(WebToolCredential):
    """The search provider and key a workspace's searches use in place of the deployment's.

    ``reads_pages`` is ``False`` for a key whose ``fetch_tool`` is ``none``, so no page of its hits is read.
    """

    reads_pages: bool = True


@dataclass(frozen=True)
class WebFetchCredential(WebToolCredential):
    """The fetch provider and key a workspace's fetches, and the enrichment of its searches, use."""


@dataclass(frozen=True)
class ResolvedCodeExecutionPolicy:
    """A workspace's code execution policy, as the request path reads it.

    A value type rather than the ORM row, so a streaming response that outlives the request carries no ORM identity.
    """

    enabled: bool
    default_purpose_hint: str | None
    max_iterations: int | None
    exec_timeout_s: int | None
    image: str | None
    tools: frozenset[str] | None
    # ``None`` leaves the choice to the deployment and the request.
    executor: CodeExecutor | None = None


class WebTool(StrEnum):
    """A managed web tool a request can declare, named as the model sees it."""

    SEARCH = "web_search"
    FETCH = "web_fetch"


@dataclass(frozen=True)
class ResolvedWebSearchConfig:
    """A workspace's web search policy, as the request path reads it.

    A value type rather than the ORM row, so it holds no ORM identity.
    ``authorized_tools`` is ``None`` where the policy authorizes no tool by name, so no per-tool check applies.
    """

    enabled: bool
    max_results: int | None
    purpose_hint: str | None
    allowed_domains: tuple[str, ...] | None
    blocked_domains: tuple[str, ...] | None
    provider_options: dict[str, Any] | None
    authorized_tools: frozenset[str] | None
    # The workspace's own search key, which its searches use in place of the deployment's.
    credential: WebSearchCredential | None = None
    # The workspace's own fetch key, which its fetches and the enrichment of its searches use.
    fetch_credential: WebFetchCredential | None = None
    # Who runs a provider-named search or fetch keyword, where the workspace pinned it.
    search_executor: CodeExecutor | None = None
    fetch_executor: CodeExecutor | None = None


class SandboxContainer(Base):
    """A code-execution sandbox held past the request that leased it, for the next one to resume.

    The id is what a client sends back; ``provider_session_id`` is what the port
    resumes. Bound to the user and workspace that leased it, which is what makes
    a resume by anyone else an unknown id. Two clocks: ``expires_at`` moves
    forward on every use and matches what the provider was told to hold the
    sandbox for, ``hard_expires_at`` is set once and never moves.
    """

    __tablename__ = "sandbox_containers"

    id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    # CASCADE rather than the RESTRICT its durable neighbors use: a lease is
    # ephemeral, nothing depends on it, and blocking a workspace deletion until
    # its hard clock runs out would be the only thing it ever did.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column()
    provider_session_id: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    hard_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # The claim one in-flight request holds, so a second cannot run code in the
    # same workspace at the same time. Cleared when the request records its
    # lease; the timestamp releases one a crashed gateway never gave back.
    in_use_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=None)
    # The image the sandbox was created in, which a resume keeps; None where no image was asked for.
    session_image: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)


class SandboxCredential(Base):
    """The key this deployment leases a hosted sandbox provider's sandboxes with, set through the dashboard.

    The stored counterpart of the provider's own environment variable
    (``E2B_API_KEY``), and it wins over it, the way a ``ProviderCredential`` wins
    over a ``providers:`` entry: rotating the key is a write, not a redeploy.
    One row per provider. ``encrypted_api_key`` is Fernet-encrypted with
    ``OTARI_SECRET_KEY`` (``services/secret_box.py``) and never serialized;
    ``last4`` is kept in clear so an operator can tell which key is set.
    """

    __tablename__ = "sandbox_credentials"

    provider: Mapped[str] = mapped_column(primary_key=True)
    encrypted_api_key: Mapped[str] = mapped_column()
    last4: Mapped[str] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
