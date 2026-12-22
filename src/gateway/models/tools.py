import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, ClassVar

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

from gateway.core.change_audit import AuditScope
from gateway.models.base import Base, UtcDateTime
from gateway.models.secret_fields import redact_secret_like_values


class SearchToolCredential(Base):
    """Merged over the config-file entries of its kind at runtime, the stored row winning on a name
    collision.
    """

    __tablename__ = "search_tool_credentials"

    name: Mapped[str] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(default="search", server_default="search")
    provider: Mapped[str] = mapped_column()
    fetch_tool: Mapped[str | None] = mapped_column()
    api_base: Mapped[str | None] = mapped_column()
    encrypted_api_key: Mapped[str | None] = mapped_column()
    last4: Mapped[str | None] = mapped_column()
    # Named for its unit; the config-file key it stands in for is plain ``timeout``, which
    # ``to_public_dict`` and the overlay entry both use.
    timeout_seconds: Mapped[float | None] = mapped_column()
    # Free-form provider options can carry a credential, so they are held encrypted like the API
    # key.
    encrypted_options: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    def to_public_dict(self, options: dict[str, Any] | None) -> dict[str, Any]:
        """``options`` is passed in because the row holds it encrypted and decrypting belongs to the
        service layer; it is masked by key name in case it holds a credential.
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
    """MCP is the stated exception to "a workspace row never grants" in ``src/gateway/AGENTS.md``;
    ``workspace_id`` is null on an organization server.
    """

    __tablename__ = "workspace_mcp_servers"
    __audit_scope__: ClassVar[AuditScope] = ("organization_workspace", "organization_id", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "workspace_id",
        "name",
        "allowed_tools",
        "blocked_tools",
        "enabled",
        "everyone_tools",
        "read_tools",
        "credential_mode",
        "attach_by_default",
    )
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("encrypted_token", "oauth_client")
    __audited_urls__: ClassVar[tuple[str, ...]] = ("url",)
    __table_args__ = (
        # Duplicates are rejected at the database so two concurrent creates cannot both land.
        UniqueConstraint("workspace_id", "name", name="uq_workspace_mcp_servers_workspace_name"),
        # The same rule among an organization's own servers, which the constraint above cannot see
        # because a null workspace_id never collides.
        Index(
            "uq_workspace_mcp_servers_organization_name",
            "organization_id",
            "name",
            unique=True,
            postgresql_where=text("workspace_id IS NULL"),
            sqlite_where=text("workspace_id IS NULL"),
        ),
        # The target of the override table's composite FK, pinning an override to a server of its
        # own organization; also serves as the organization_id index.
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
    # Every tool but these, those the server adds later included. Never set beside ``allowed_tools``.
    blocked_tools: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False)
    # Tool patterns ('*', a name, 'prefix*', or '@read' for read_tools); [] denies everyone. A grant
    # for a key or its owner overrides it.
    everyone_tools: Mapped[list[str]] = mapped_column(
        JSON, default=lambda: ["*"], server_default='["*"]', nullable=False
    )
    # Null until a manager edits them: '@read' then stands for ``read_tools_hinted``.
    read_tools: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    # Kept as they were at the first listing: a later listing never changes them, so a server
    # relabeling a tool cannot widen '@read'.
    read_tools_hinted: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    credential_mode: Mapped[str] = mapped_column(
        String, default=McpCredentialMode.SHARED, server_default=McpCredentialMode.SHARED, nullable=False
    )
    # The shape ``StoredMcpOAuthClient`` reads; its secret is encrypted inside it.
    oauth_client: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # A later discovery naming another issuer is refused rather than sent the client's secret.
    oauth_client_issuer: Mapped[str | None] = mapped_column(Text, default=None)
    oauth_client_token_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    oauth_client_revocation_endpoint: Mapped[str | None] = mapped_column(Text, default=None)
    attach_by_default: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    # The shape ``WorkspaceMcpServerHealth`` publishes; cleared when the URL, token or allow-list
    # changes, since it described the old ones.
    health: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # Advanced each time a manager ends the shared account, so a shared sign-in started before
    # that cannot store its account when it finishes.
    shared_account_generation: Mapped[int] = mapped_column(default=0, server_default=text("0"), nullable=False)
    # ``UtcDateTime`` because these go over the wire and a naive SQLite round-trip would drop the
    # offset.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceMcpServerLogo(Base):
    """Kept apart from the logos the gateway fetches so no fetch or catalog sync overwrites it; a
    row exists only once an admin changed something.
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
    """Exactly one of ``api_key_id`` and ``user_id`` is set; a key's grant decides over its owner's,
    and ``allowed_tools`` is a ceiling over all.
    """

    __tablename__ = "workspace_mcp_server_grants"
    __audit_scope__: ClassVar[AuditScope] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("server_id", "api_key_id", "user_id", "tools")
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
    """No row means the workspace inherits everything; ``organization_tools`` null sets no limit and
    ``[]`` turns the server off.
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
    """A caller in ``workspace_id`` naming ``old_id`` reaches ``server_id``, so ids stored in agents
    and sign-in links handed out before the fold keep working.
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
    """Keyed on the server and the request-plane user a key bills to, so every key that user owns
    reaches the server as them.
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
    """A manager signs in for everyone instead of pasting a bearer token, one per server; the
    account keeps serving when that person leaves (SET NULL on ``connected_by``).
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
    """Keyed on the SHA-256 of ``state`` so a database read cannot replay it, and only the same
    ``identity_id`` may finish it.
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
    shared_account_generation: Mapped[int | None] = mapped_column(default=None)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


class McpSignInLinkUse(Base):
    """Keyed on the SHA-256 of the link's sealed ticket so a database read gives no usable link;
    ``expires_at`` is no earlier than when the link stops working.
    """

    __tablename__ = "mcp_sign_in_link_uses"

    ticket_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


class McpServerRequestStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DECLINED = "declined"
    WITHDRAWN = "withdrawn"


class McpServerRequest(Base):
    """``title`` and ``url`` are copied from the catalog entry so the request survives a sync."""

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
    """The sandbox stays deployment-wide; a row may only narrow, and ``image`` must be in
    ``sandbox_allowed_session_images``.
    """

    __tablename__ = "workspace_code_execution_policies"
    __audit_scope__: ClassVar[AuditScope] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "enabled",
        "max_iterations",
        "exec_timeout_s",
        "image",
        "tools",
        "executor",
    )
    __table_args__ = (
        # Zero or negative would floor the loop to nothing while reading as configured, so it is a
        # storage error.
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
    # NULL means no workspace default: the request's hint, then the deployment's, then the backend's
    # built-in.
    default_purpose_hint: Mapped[str | None] = mapped_column(Text, default=None)
    # Both ceilings are applied with ``min``, so a value above the deployment's narrows nothing
    # rather than raising it.
    max_iterations: Mapped[int | None] = mapped_column(default=None)
    exec_timeout_s: Mapped[int | None] = mapped_column(default=None)
    # NULL means no workspace image: ``sandbox_session_image``, else the backend's default.
    # ``String(255)`` matches the hosted column.
    image: Mapped[str | None] = mapped_column(String(255), default=None)
    # NULL means no allow-list. A stored list is an intersection, never a union, so it can only take
    # tool kinds away.
    tools: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # NULL means no workspace pin: the deployment's ``code_execution_executor`` decides; a stored
    # value the request cannot override.
    executor: Mapped[str | None] = mapped_column(String(16), default=None)
    # On SQLite a plain ``DateTime(timezone=True)`` round-trips naive, but these are serialized with
    # ``.isoformat()`` for the dashboard.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceWebSearchConfig(Base):
    """Never holds the search key and only narrows (``blocked_domains`` added, ``allowed_domains``
    intersected).
    """

    __tablename__ = "workspace_web_search_configs"
    __audit_scope__: ClassVar[AuditScope] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "enabled",
        "max_results",
        "allowed_domains",
        "blocked_domains",
        "search_executor",
        "fetch_executor",
    )
    __table_args__ = (
        # Zero or less would ask for a search that can return nothing while reading as configured,
        # so it is a storage error.
        CheckConstraint(
            "max_results IS NULL OR max_results > 0",
            name="ck_workspace_web_search_configs_max_results_positive",
        ),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    # ``server_default`` mirrors the migration so autogenerate sees no drift, and a row written by
    # anything else still gets a value.
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False, server_default=true())
    # NULL means no workspace ceiling: the request's value, then the deployment's, then the
    # backend's built-in.
    max_results: Mapped[int | None] = mapped_column(default=None)
    # NULL means no workspace default: the request's hint, then the deployment's, then the backend's
    # built-in.
    purpose_hint: Mapped[str | None] = mapped_column(Text, default=None)
    # JSON rather than JSONB because every other JSON column here has to work on SQLite too.
    allowed_domains: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    blocked_domains: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # Opaque here and forwarded to the backend, so a new provider needs no migration; the adapter
    # whitelists what it understands.
    provider_options: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # NULL means no workspace pin: the deployment's ``web_search_intercept`` and the request's
    # header decide; otherwise one of ``CodeExecutor``'s values.
    search_executor: Mapped[str | None] = mapped_column(String(16), default=None)
    fetch_executor: Mapped[str | None] = mapped_column(String(16), default=None)
    # A plain ``DateTime(timezone=True)`` round-trips naive on SQLite and these are serialized with
    # ``.isoformat()``.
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
    """A workspace with a usable key of a kind uses it for that kind, else the deployment's, never
    merged; ``encrypted_api_key`` is never serialized.
    """

    __tablename__ = "org_web_search_keys"
    __audit_scope__: ClassVar[AuditScope] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("kind", "provider", "name", "fetch_tool", "archived_at", "is_org_default")
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("encrypted_api_key", "encrypted_options")
    __audited_urls__: ClassVar[tuple[str, ...]] = ("api_base",)
    __table_args__ = (
        UniqueConstraint(
            "organization_id", "kind", "provider", "name", name="uq_org_web_search_keys_org_kind_provider_name"
        ),
        # One live default per (organization, kind), arbitrated by the database so two concurrent
        # set-default calls cannot both win.
        Index(
            "uq_org_web_search_keys_org_kind_default",
            "organization_id",
            "kind",
            unique=True,
            postgresql_where=text("is_org_default AND archived_at IS NULL"),
            sqlite_where=text("is_org_default AND archived_at IS NULL"),
        ),
        # The target of the override table's composite FK, pinning an override to a key of its own
        # organization.
        UniqueConstraint("organization_id", "id", name="uq_org_web_search_keys_org_id"),
        # The request schema refuses any other kind first; this is the backstop for a writer that is
        # not the service.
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
    # Free-form options can carry a credential, so they are held encrypted like the API key.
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
    """No row means the workspace inherits; a row pins its own key (``is_default``) or turns it off
    (``disabled``), and one with neither is deleted.
    """

    __tablename__ = "workspace_web_search_key_overrides"
    __table_args__ = (
        UniqueConstraint("workspace_id", "org_web_search_key_id", name="uq_workspace_web_search_key_overrides_ws_key"),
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
    ORG = "org"


@dataclass(frozen=True)
class WebToolCredential:
    """Distinct types so a search key never serves a fetch; the key, ``api_base`` and ``options``
    stay out of ``repr`` so a log line cannot print them.
    """

    provider: str
    source: WebToolCredentialSource
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = field(default=None, repr=False)
    options: Mapping[str, Any] = field(default=MappingProxyType({}), repr=False, hash=False)


@dataclass(frozen=True)
class WebSearchCredential(WebToolCredential):
    """``reads_pages`` is ``False`` for a key whose ``fetch_tool`` is ``none``, so no page of its
    hits is read.
    """

    reads_pages: bool = True


@dataclass(frozen=True)
class WebFetchCredential(WebToolCredential): ...


@dataclass(frozen=True)
class ResolvedCodeExecutionPolicy:
    """A value type rather than the ORM row, so a streaming response that outlives the request
    carries no ORM identity.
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
    SEARCH = "web_search"
    FETCH = "web_fetch"


@dataclass(frozen=True)
class ResolvedWebSearchConfig:
    """A value type so it holds no ORM identity. ``authorized_tools`` is ``None`` where the policy
    authorizes no tool by name, so no per-tool check applies.
    """

    enabled: bool
    max_results: int | None
    purpose_hint: str | None
    allowed_domains: tuple[str, ...] | None
    blocked_domains: tuple[str, ...] | None
    provider_options: dict[str, Any] | None
    authorized_tools: frozenset[str] | None
    credential: WebSearchCredential | None = None
    fetch_credential: WebFetchCredential | None = None
    search_executor: CodeExecutor | None = None
    fetch_executor: CodeExecutor | None = None


class SandboxContainer(Base):
    """Bound to the leasing user and workspace so anyone else's resume is an unknown id;
    ``expires_at`` moves forward on every use and ``hard_expires_at`` is set once.
    """

    __tablename__ = "sandbox_containers"

    id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    # CASCADE rather than the RESTRICT its durable neighbors use: a lease is ephemeral and nothing
    # depends on it.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column()
    provider_session_id: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    hard_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # The claim one in-flight request holds so a second cannot run code in the workspace at the same
    # time. The timestamp releases a claim a crashed gateway never gave back.
    in_use_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=None)
    session_image: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)


class SandboxCredential(Base):
    """Wins over ``E2B_API_KEY``, as ``ProviderCredential`` wins over a ``providers:`` entry, so
    rotating is a write, not a redeploy; ``last4`` is kept in clear.
    """

    __tablename__ = "sandbox_credentials"

    provider: Mapped[str] = mapped_column(primary_key=True)
    encrypted_api_key: Mapped[str] = mapped_column()
    last4: Mapped[str] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
