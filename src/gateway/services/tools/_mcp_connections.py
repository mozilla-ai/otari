"""A per-user server call carries the token of the user the key bills to; no token, code, verifier
or state is logged or returned.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import re
import secrets
import uuid
import weakref
from collections.abc import Awaitable, Callable, Collection
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import ClassVar, Literal, Protocol
from urllib.parse import urlencode, urlsplit

from cryptography.fernet import InvalidToken
from pydantic import BaseModel

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.tools_exceptions import (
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
)
from gateway.log_config import logger
from gateway.models.tools import McpCredentialMode, McpSharedConnection, McpUserConnection, WorkspaceMcpServer
from gateway.repositories.tools import (
    McpOAuthFlowRepository,
    McpSignInLinkUseRepository,
    McpUserConnectionRepository,
    WorkspaceMcpServerRepository,
)
from gateway.repositories.users_repository import DEFAULT_USER_ID
from gateway.services.mcp_stateless import CheckFailure
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
    get_secret_box,
    secret_box_configured,
)
from gateway.services.tools import _mcp_oauth
from gateway.services.tools._mcp_oauth import (
    McpOAuthClient,
    McpOAuthDiscoveryError,
    McpOAuthMetadata,
    McpOAuthPkceUnsupportedError,
    McpOAuthRegistrationError,
    McpOAuthTokenError,
    McpOAuthTokens,
)
from gateway.services.tools._mcp_workspace_servers import McpWorkspaceServers

# A first sign-in at a provider can run past ten minutes (password, second factor, consent). The
# state is single-use and session-bound, so a longer wait is safe.
FLOW_LIFETIME = timedelta(minutes=30)
# A request hands the token to a tool loop that may run for minutes, so the margin covers the
# request as well as the clock.
EXPIRY_SKEW = timedelta(minutes=5)
# How long one renewal may hold a connection's row while it waits on the authorization server.
RENEWAL_DEADLINE_SECONDS = 20.0
CALLBACK_PATH = "/mcp-connections/callback"
SIGN_IN_LINK_PATH = "/mcp-connections/sign-in"
# Nothing is stored until its Continue starts a sign-in, which spends it.
SIGN_IN_LINK_LIFETIME = timedelta(minutes=30)
SIGN_IN_TICKET_MAX = 2048
_LINK_INVALID = "This sign-in link is not valid or has expired. Ask again for a new one."
_SIGN_IN_LINK_PURPOSE = "mcp-sign-in"
_LINK_FLOW_STATE_PURPOSE = b"otari-mcp-link-flow:"
CLIENT_METADATA_PATH = "/mcp-connections/client-metadata"
_WHERE_TO_ADD_A_CLIENT = "Add an OAuth client ID: on the server's page, open Settings."
_WHERE_TO_ADD_AN_ORGANIZATION_CLIENT = (
    "An organization owner or admin must add an OAuth client ID: open Settings on the server's page in "
    "Organization > MCP servers."
)
DASHBOARD_CALLBACK_ROUTE = "/mcp-connections/callback"
_MAX_RETURN_TO_LENGTH = 2048
# An OAuth ``error`` code as RFC 6749 section 4.1.2.1 spells one, and short.
_SAFE_ERROR = re.compile(r"[a-z0-9_.-]{1,64}")


class StoredMcpOAuthClient(BaseModel):
    """The shape of ``WorkspaceMcpServer.oauth_client``: the client a server's users sign in through.

    A manager's own, or one the gateway registered itself (``dynamic``). A registered one is tied to
    the redirect URI it was registered with, and is replaced when that moves.
    """

    client_id: str
    encrypted_secret: str | None = None
    auth_method: str | None = None
    dynamic: bool = False
    redirect_uri: str | None = None
    # When a registered client's secret stops working, as an epoch second; None when it does not expire.
    secret_expires_at: int | None = None

    def serves(self, redirect_uri: str, now: datetime) -> bool:
        if not self.dynamic:
            return True
        expired = self.secret_expires_at is not None and self.secret_expires_at <= now.timestamp()
        return self.redirect_uri == redirect_uri and not expired


def stored_oauth_client(server: WorkspaceMcpServer) -> StoredMcpOAuthClient | None:
    return StoredMcpOAuthClient.model_validate(server.oauth_client) if server.oauth_client else None


@dataclass(frozen=True, slots=True)
class _Pin:
    issuer: str | None
    token_endpoint: str | None
    revocation_endpoint: str | None = None

    @classmethod
    def of(cls, server: WorkspaceMcpServer) -> _Pin:
        return cls(
            server.oauth_client_issuer, server.oauth_client_token_endpoint, server.oauth_client_revocation_endpoint
        )

    def admits(self, metadata: McpOAuthMetadata) -> bool:
        """Each endpoint the client's secret is sent to counts on its own: a server that is its own
        authorization server can keep its issuer and move either.
        """
        issuer_held = self.issuer is None or (
            metadata.issuer is not None and self.issuer.rstrip("/") == metadata.issuer.rstrip("/")
        )
        endpoints_held = self.token_endpoint is None or (
            self.token_endpoint == metadata.token_endpoint and self.revocation_endpoint == metadata.revocation_endpoint
        )
        return issuer_held and endpoints_held


def _set_pin(server: WorkspaceMcpServer, metadata: McpOAuthMetadata | None) -> None:
    server.oauth_client_issuer = metadata.issuer if metadata is not None else None
    server.oauth_client_token_endpoint = metadata.token_endpoint if metadata is not None else None
    server.oauth_client_revocation_endpoint = metadata.revocation_endpoint if metadata is not None else None


def unpin_client(server: WorkspaceMcpServer) -> None:
    _set_pin(server, None)


def _approved(pinned: str | None, recorded: str | None, client: McpOAuthClient) -> bool:
    """A token goes only to the endpoint its sign-in recorded; a client with a secret also sends
    nothing while its pin is unset or names another endpoint.
    """
    return _endpoint_approved(pinned, recorded, has_secret=client.client_secret is not None)


def _endpoint_approved(pinned: str | None, recorded: str | None, *, has_secret: bool) -> bool:
    if recorded is None:
        return False
    return not has_secret or pinned == recorded


def renews_through(server: WorkspaceMcpServer, connection: McpUserConnection) -> bool:
    stored = stored_oauth_client(server)
    if connection.encrypted_refresh_token is None or stored is None or stored.client_id != connection.client_id:
        return False
    if connection.client_auth_method != _mcp_oauth.AUTH_METHOD_NONE and not stored.encrypted_secret:
        return False
    return _endpoint_approved(
        server.oauth_client_token_endpoint, connection.token_endpoint, has_secret=bool(stored.encrypted_secret)
    )


def _revocation(
    server_id: uuid.UUID, pinned: str | None, recorded: str | None, client: McpOAuthClient, token: str
) -> McpRevocation | None:
    """A withheld revocation sends nothing; the tokens are still deleted here."""
    if recorded is None:
        return None
    if not _approved(pinned, recorded, client):
        logger.warning("MCP connection revocation skipped server_id=%s reason=endpoint_not_approved", server_id)
        return None
    return McpRevocation(endpoint=recorded, client=client, token=token)


def _pin_issuer(server: WorkspaceMcpServer, client: StoredMcpOAuthClient, metadata: McpOAuthMetadata) -> None:
    """A manager-saved client is refused on another issuer so its secret is never sent there."""
    pin = _Pin.of(server)
    if pin.issuer is None and pin.token_endpoint is None:
        _set_pin(server, metadata)
    elif not pin.admits(metadata):
        if not client.dynamic:
            logger.warning("MCP sign-in refused reason=issuer_changed server_id=%s", server.id)
            raise McpOAuthIssuerChangedError(organization=server.workspace_id is None)
        raise McpConnectionFlowError("The server changed while the sign-in was starting. Start it again.")


def checked_return_to(return_to: str | None) -> str | None:
    """Only a path inside this deployment's own dashboard is kept, so a sign-in link cannot be made
    to end on somebody else's site.
    """
    if return_to is None or return_to == "":
        return None
    usable = (
        len(return_to) <= _MAX_RETURN_TO_LENGTH
        and return_to.startswith("/")
        and not return_to.startswith("//")
        and "\\" not in return_to
        and not any(ord(char) < 0x20 or ord(char) == 0x7F for char in return_to)
    )
    if not usable:
        raise McpConnectionSetupError("return_to must be a path inside the dashboard, such as /mcp-servers")
    return return_to


def callback_url(config: GatewayConfig) -> str:
    base = _gateway_base(config)
    if not base:
        raise McpConnectionSetupError(
            "Signing in to an MCP server needs public_base_url set, because the address the "
            "authorization server returns to is derived from it"
        )
    return f"{base}{API_ROOT}{CALLBACK_PATH}"


def _gateway_base(config: GatewayConfig) -> str:
    return (config.public_base_url or "").strip().rstrip("/")


def client_metadata_url(config: GatewayConfig) -> str | None:
    """``None`` where the authorization server could not read it: ``public_base_url`` is unset, is
    not https, or names this machine or a private network.
    """
    base = _gateway_base(config)
    parts = urlsplit(base)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host or "." not in host:
        return None
    if host.endswith((".localhost", ".local", ".test", ".internal", ".invalid")):
        return None
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return f"{base}{API_ROOT}{CLIENT_METADATA_PATH}"
    return None


def client_metadata(config: GatewayConfig) -> dict[str, object] | None:
    url = client_metadata_url(config)
    return _mcp_oauth.client_metadata_document(url, callback_url(config)) if url is not None else None


def _registration_refusal(exc: McpOAuthRegistrationError, *, organization: bool = False) -> str:
    if exc.status_code is None:
        what = "This server's sign-in does not let Otari register itself as a client."
    else:
        code = exc.error_code if exc.error_code and _SAFE_ERROR.fullmatch(exc.error_code) else None
        detail = f"HTTP {exc.status_code}, {code}" if code else f"HTTP {exc.status_code}"
        what = f"This server's sign-in refused to register Otari as a client ({detail})."
    if exc.takes_client_metadata:
        what += " It reads a client's details from a public https address instead, which this deployment does not have."
    return f"{what} {_WHERE_TO_ADD_AN_ORGANIZATION_CLIENT if organization else _WHERE_TO_ADD_A_CLIENT}"


def sign_in_link(config: GatewayConfig, *, server_id: uuid.UUID, user_id: str, workspace_id: uuid.UUID | None) -> str:
    """Minting stores nothing: the link seals server, user and workspace with ``OTARI_SECRET_KEY``
    and always points at this gateway, never an authorization server.
    """
    if user_id == DEFAULT_USER_ID:
        raise McpConnectionSetupError("The shared default user stands for keys with no owner and cannot sign in")
    callback_url(config)
    payload = {"p": _SIGN_IN_LINK_PURPOSE, "s": str(server_id), "u": user_id}
    if workspace_id is not None:
        payload["w"] = str(workspace_id)
    sealed = _encrypted(json.dumps(payload, separators=(",", ":")))
    # Fernet's padding is dropped and put back on reading, so the link has no character a chat may mangle.
    # The ticket rides in the fragment, which a browser never sends, so no access log or proxy records it.
    return f"{_gateway_base(config)}{API_ROOT}{SIGN_IN_LINK_PATH}#{urlencode({'ticket': sealed.rstrip('=')})}"


def sign_in_link_prefix(config: GatewayConfig) -> str | None:
    base = _gateway_base(config)
    return f"{base}{API_ROOT}{SIGN_IN_LINK_PATH}#ticket=" if base else None


@dataclass(frozen=True, slots=True)
class SignInLinkTicket:
    server_id: uuid.UUID
    user_id: str
    ticket_hash: str = field(repr=False)
    good_until: datetime
    workspace_id: uuid.UUID | None = None


def read_sign_in_link(ticket: str) -> SignInLinkTicket | None:
    if not ticket or len(ticket) > SIGN_IN_TICKET_MAX:
        return None
    try:
        sealed = (ticket + "=" * (-len(ticket) % 4)).encode()
        box = get_secret_box()
        lifetime = int(SIGN_IN_LINK_LIFETIME.total_seconds())
        plain = box.decrypt(sealed, ttl=lifetime)
        payload = json.loads(plain)
        if not isinstance(payload, dict) or payload.get("p") != _SIGN_IN_LINK_PURPOSE:
            return None
        # The hash is of the token's bytes, which its signature covers, not of the text: base64 decoding
        # skips stray characters, so many spellings of one link decrypt alike and only the bytes are one.
        raw = base64.urlsafe_b64decode(sealed)
        # Fernet compares whole seconds and still opens a ticket in the second its lifetime ends.
        good_until = datetime.fromtimestamp(box.extract_timestamp(sealed) + lifetime + 1, UTC)
        return SignInLinkTicket(
            server_id=uuid.UUID(payload["s"]),
            user_id=str(payload["u"]),
            ticket_hash=hashlib.sha256(raw).hexdigest(),
            good_until=good_until,
            workspace_id=uuid.UUID(payload["w"]) if "w" in payload else None,
        )
    except (InvalidToken, SecretBoxUnavailableError, ValueError, KeyError, TypeError):
        return None


def sign_in_link_is_for(user_id: str, identity_id: uuid.UUID) -> bool:
    """A dashboard identity's keys bill to the user named by its ID, so that is the one user it may
    attach a sign-in to.
    """
    return str(identity_id) == user_id


_NO_PUBLIC_ADDRESS = (
    "Signing in to MCP servers is not set up on this Otari deployment yet: it needs its public address "
    "(public_base_url), which whoever runs Otari sets. Until then, add servers that take a token or need no sign-in."
)
_NO_SECRET_KEY = (
    "Signing in to MCP servers is not set up on this Otari deployment yet: it needs a secret key to keep sign-ins "
    "(OTARI_SECRET_KEY), which whoever runs Otari sets. Until then, add servers that need no sign-in."
)


def sign_in_unavailable(config: GatewayConfig) -> str | None:
    if not _gateway_base(config):
        return _NO_PUBLIC_ADDRESS
    if not secret_box_configured():
        return _NO_SECRET_KEY
    return None


def require_per_user_support(config: GatewayConfig) -> None:
    if not _gateway_base(config):
        raise McpConnectionSetupError(_NO_PUBLIC_ADDRESS)
    if not secret_box_configured():
        raise SecretBoxUnavailableTenancyError("MCP connection tokens")


def _state_hash(state: str) -> str:
    return hashlib.sha256(state.encode()).hexdigest()


def _link_flow_state(browser_token: str) -> str:
    """The token stays in the cookie of the browser that pressed Continue, so only that browser can
    show a token the state derives from.
    """
    digest = hashlib.sha256(_LINK_FLOW_STATE_PURPOSE + browser_token.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _holds_flow(browser_token: str | None, state: str) -> bool:
    return browser_token is not None and secrets.compare_digest(_link_flow_state(browser_token), state)


def _expiry(tokens: McpOAuthTokens, now: datetime) -> datetime | None:
    return now + timedelta(seconds=tokens.expires_in) if tokens.expires_in is not None else None


def _needs_refresh(connection: McpUserConnection | McpSharedConnection, now: datetime) -> bool:
    """The margin is never more than a quarter of the token's own lifetime, so a token issued for
    five minutes is not renewed on every request.
    """
    if connection.expires_at is None:
        return False
    lifetime = max(connection.expires_at - connection.updated_at, timedelta(0))
    return connection.expires_at <= now + min(EXPIRY_SKEW, lifetime / 4)


def _is_expired(expires_at: datetime | None, now: datetime) -> bool:
    return expires_at is not None and expires_at <= now


def _encrypted(value: str) -> str:
    try:
        return encrypt_secret(value)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("MCP connection tokens") from None


def _client_for(server: WorkspaceMcpServer, *, client_id: str, auth_method: str) -> McpOAuthClient | None:
    return _client_from(stored_oauth_client(server), client_id=client_id, auth_method=auth_method)


@dataclass(frozen=True, slots=True)
class McpServerRef:
    """A release whose commit fails rolls back and expires every loaded row; a copy is still
    readable after that.
    """

    @classmethod
    def of(cls, row: WorkspaceMcpServer) -> McpServerRef:
        return cls(row.id, row.name, stored_oauth_client(row), row.oauth_client_token_endpoint, row.url)

    id: uuid.UUID
    name: str
    client: StoredMcpOAuthClient | None
    # The token endpoint the client is pinned to; a secret is never sent to another one.
    token_endpoint: str | None = None
    # The URL the caller will send the token to. A connection signed in for another URL is not used.
    url: str | None = None


def _client_from(stored: StoredMcpOAuthClient | None, *, client_id: str, auth_method: str) -> McpOAuthClient | None:
    if stored is None or stored.client_id != client_id:
        return None
    secret = decrypt_secret(stored.encrypted_secret) if stored.encrypted_secret else None
    return McpOAuthClient(client_id=client_id, client_secret=secret, auth_method=auth_method)


@dataclass(frozen=True, slots=True)
class SignInLinkTarget:
    server_id: uuid.UUID
    server_name: str
    server_host: str
    user_id: str
    user_alias: str | None


@dataclass(frozen=True, slots=True)
class LinkSignIn:
    """The token belongs in an HttpOnly cookie named for the state, and the callback finishes the
    sign-in only for a browser holding it.
    """

    url: str
    state: str | None = field(default=None, repr=False)
    browser_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class FlowLanding:
    known: bool
    needs_dashboard: bool = False


@dataclass(frozen=True, slots=True)
class CallbackOutcome:
    state: str | None = None
    code: str | None = None
    # The authorization server's ``iss``, passed on with the code so whoever spends it can check it.
    iss: str | None = None
    connected: uuid.UUID | None = None
    return_to: str | None = None
    error: str | None = None
    conversation: bool = False
    server_name: str | None = None

    def query(self) -> dict[str, str]:
        fields = {
            "state": self.state,
            "code": self.code,
            "iss": self.iss,
            "connected": str(self.connected) if self.connected else None,
            "return_to": self.return_to,
            "error": self.error,
        }
        return {name: value for name, value in fields.items() if value}


@dataclass(frozen=True, slots=True)
class CompletedConnection:
    """A sign-in made only to check the server connects nothing: it carries ``check_token`` (use
    once, drop) and ``revocation`` (ends the tokens afterwards).
    """

    server_id: uuid.UUID
    workspace_id: uuid.UUID | None
    server_name: str
    # Whose the server is, which ``workspace_id`` does not say: a member's own sign-in to an organization's
    # server names the workspace it started from.
    server_scope: Literal["workspace", "organization"]
    return_to: str | None
    # The server URL the sign-in was approved for. Its token is never sent anywhere else.
    server_url: str
    user_id: str | None = None
    shared: bool = False
    check_token: str | None = field(default=None, repr=False)
    revocation: McpRevocation | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _Pending:
    server_id: uuid.UUID
    workspace_id: uuid.UUID | None
    user_id: str
    identity_id: uuid.UUID | None
    encrypted_code_verifier: str
    client_id: str
    client_auth_method: str
    token_endpoint: str
    revocation_endpoint: str | None
    resource: str | None
    redirect_uri: str
    server_url: str
    issuer: str | None
    requires_iss: bool
    return_to: str | None
    for_check: bool
    for_shared: bool
    shared_account_generation: int | None
    expires_at: datetime


class UserAliases(Protocol):
    async def aliases(self, user_ids: Collection[str]) -> dict[str, str | None]: ...


class McpConnectionEligibility(Protocol):
    """Run inside the caller's Unit of Work, taking the locks a removal takes, so a sign-in and a
    removal that race serialize.
    """

    async def hold(self, workspace_id: uuid.UUID) -> None:
        """Lock the workspace as a member's removal and a workspace's deletion do, before anything else is locked."""
        ...

    async def may_connect(self, workspace_id: uuid.UUID, user_id: str) -> bool: ...

    async def may_manage(self, workspace_id: uuid.UUID, identity_id: uuid.UUID) -> bool: ...

    async def organization_of(self, workspace_id: uuid.UUID) -> uuid.UUID | None: ...

    async def may_manage_organization(self, organization_id: uuid.UUID, identity_id: uuid.UUID) -> bool: ...


@dataclass(frozen=True, slots=True)
class McpRevocation:
    endpoint: str
    client: McpOAuthClient
    token: str


def revocations_for(
    server: WorkspaceMcpServer, connections: Collection[McpUserConnection | McpSharedConnection]
) -> list[McpRevocation]:
    """A connection is left out (its tokens only deleted) when its server has no revocation
    endpoint, client, approved endpoint or decryptable token.
    """
    revocations: list[McpRevocation] = []
    for connection in connections:
        if connection.revocation_endpoint is None:
            continue
        try:
            client = _client_for(server, client_id=connection.client_id, auth_method=connection.client_auth_method)
            if client is None:
                continue
            token = decrypt_secret(connection.encrypted_refresh_token or connection.encrypted_access_token)
        except (SecretDecryptionError, SecretBoxUnavailableError):
            continue
        revocation = _revocation(
            server.id, server.oauth_client_revocation_endpoint, connection.revocation_endpoint, client, token
        )
        if revocation is not None:
            revocations.append(revocation)
    return revocations


async def collect_revocations(
    connections: McpUserConnectionRepository,
    servers: WorkspaceMcpServerRepository,
    *,
    server_ids: Collection[uuid.UUID] | None = None,
    user_id: str | None = None,
    user_ids: Collection[str] | None = None,
    shared: bool = False,
    limit: int | None = None,
) -> tuple[list[McpRevocation], int, int]:
    """Read before the rows go, while servers still hold the clients; with ``shared`` the shared
    accounts are revoked too.
    """
    rows, total = await connections.revocable(server_ids=server_ids, user_id=user_id, user_ids=user_ids, limit=limit)
    accounts = (
        [
            account
            for account in (await connections.shared_for_servers(server_ids)).values()
            if account.revocation_endpoint
        ]
        if shared and server_ids
        else []
    )
    total += len(accounts)
    if limit is not None:
        accounts = accounts[: max(limit - len(rows), 0)]
    held = await servers.find_many({row.server_id for row in rows} | {account.server_id for account in accounts})
    revocations = [
        revocation
        for server in held
        for revocation in revocations_for(
            server,
            [row for row in rows if row.server_id == server.id]
            + [account for account in accounts if account.server_id == server.id],
        )
    ]
    return revocations, total - len(rows) - len(accounts), len(rows) + len(accounts)


MAX_BACKGROUND_REVOCATIONS = 500
_BACKGROUND_REVOCATION_CONCURRENCY = 8
_REVOCATION_DEADLINE_SECONDS = 10.0
# Held so a running revocation task is not collected before it finishes.
_revocation_tasks: set[asyncio.Task[None]] = set()


def revoke_in_background(revocations: Collection[McpRevocation], *, unread: int = 0) -> None:
    """For a removal that has already committed. Past ``MAX_BACKGROUND_REVOCATIONS`` the rest are
    dropped and counted as skipped.
    """
    if unread:
        logger.info("MCP connections ended without revocation count=%d reason=over_page", unread)
    if not revocations:
        return
    batch = list(revocations)[:MAX_BACKGROUND_REVOCATIONS]
    skipped = len(revocations) - len(batch) + unread
    task = asyncio.get_running_loop().create_task(_revoke_all(batch, skipped), name="mcp-revocations")
    _revocation_tasks.add(task)
    task.add_done_callback(_revocation_tasks.discard)


async def _revoke_all(revocations: list[McpRevocation], skipped: int) -> None:
    gate = asyncio.Semaphore(_BACKGROUND_REVOCATION_CONCURRENCY)

    async def one(revocation: McpRevocation) -> bool:
        async with gate:
            try:
                async with asyncio.timeout(_REVOCATION_DEADLINE_SECONDS):
                    return await _mcp_oauth.revoke(revocation.endpoint, revocation.client, token=revocation.token)
            except TimeoutError:
                return False

    outcomes = await asyncio.gather(*(one(revocation) for revocation in revocations), return_exceptions=True)
    confirmed = sum(1 for outcome in outcomes if outcome is True)
    logger.info("MCP connections revoked in bulk sent=%d confirmed=%d skipped=%d", len(revocations), confirmed, skipped)


async def sign_in_problem(server_url: str) -> CheckFailure | None:
    """Run when a manager saves a per-user server so an unusable setup shows then.
    ``SIGN_IN_UNSUPPORTED`` means the authorization server does not offer S256 PKCE.
    """
    try:
        await _mcp_oauth.discover(server_url)
    except McpOAuthPkceUnsupportedError:
        return CheckFailure.SIGN_IN_UNSUPPORTED
    except McpOAuthDiscoveryError:
        return CheckFailure.SIGN_IN_UNAVAILABLE
    return None


class McpConnectionService:
    DASHBOARD_CALLBACK_ROUTE: ClassVar[str] = DASHBOARD_CALLBACK_ROUTE
    FLOW_LIFETIME: ClassVar[timedelta] = FLOW_LIFETIME
    client_metadata = staticmethod(client_metadata)
    require_per_user_support = staticmethod(require_per_user_support)
    revocations_for = staticmethod(revocations_for)
    revoke_in_background = staticmethod(revoke_in_background)
    unpin_client = staticmethod(unpin_client)
    sign_in_link = staticmethod(sign_in_link)
    sign_in_link_is_for = staticmethod(sign_in_link_is_for)
    sign_in_link_prefix = staticmethod(sign_in_link_prefix)
    sign_in_ticket_max = SIGN_IN_TICKET_MAX
    sign_in_problem = staticmethod(sign_in_problem)
    sign_in_unavailable = staticmethod(sign_in_unavailable)
    stored_oauth_client = staticmethod(stored_oauth_client)

    def __init__(
        self,
        uow: UnitOfWork,
        servers: WorkspaceMcpServerRepository,
        connections: McpUserConnectionRepository,
        flows: McpOAuthFlowRepository,
        link_uses: McpSignInLinkUseRepository,
        config: GatewayConfig,
        *,
        eligibility: McpConnectionEligibility,
        users: UserAliases,
        views: McpWorkspaceServers,
    ) -> None:
        self._uow = uow
        self._views = views
        self._servers = servers
        self._connections = connections
        self._flows = flows
        self._link_uses = link_uses
        self._config = config
        self._eligibility = eligibility
        self._users = users

    async def start(
        self,
        *,
        server_id: uuid.UUID,
        user_id: str,
        return_to: str | None = None,
        identity_id: uuid.UUID | None = None,
        for_check: bool = False,
        for_shared: bool = False,
        browser_token: str | None = None,
        link: SignInLinkTicket | None = None,
        workspace_id: uuid.UUID | None = None,
    ) -> str:
        """``identity_id`` binds the sign-in to that dashboard session; without it ``browser_token``
        binds it to the starting browser.
        """
        if user_id == DEFAULT_USER_ID:
            raise McpConnectionSetupError("The shared default user stands for keys with no owner and cannot sign in")
        if (for_check or for_shared) and identity_id is None:
            raise McpConnectionSetupError("This sign-in is finished in the dashboard session that started it")
        if (identity_id is None) == (browser_token is None):
            raise McpConnectionSetupError("A sign-in is bound to a dashboard session or to a browser, and only one")
        mode = McpCredentialMode.SHARED if for_shared else McpCredentialMode.PER_USER
        redirect_uri = callback_url(self._config)
        return_to = checked_return_to(return_to)
        async with self._uow:
            server = await self._reachable_in_mode(server_id, mode, workspace_id, managing=for_check or for_shared)
            started_in = server.workspace_id or workspace_id
            is_organizations = server.workspace_id is None
            url, stored, pinned = server.url, stored_oauth_client(server), _Pin.of(server)
        try:
            metadata = await _mcp_oauth.discover(url)
            if stored is not None and not pinned.admits(metadata):
                if not stored.dynamic:
                    # Before anything is sent through the client: its secret was saved for the other server.
                    logger.warning("MCP sign-in refused reason=issuer_changed server_id=%s", server_id)
                    raise McpOAuthIssuerChangedError(organization=is_organizations)
                # A client Otari registered with the other server means nothing to this one: register anew.
                stored = None
            client = await self._client(server_id, mode, url, stored, metadata, redirect_uri)
        except McpOAuthRegistrationError as exc:
            raise McpConnectionSetupError(_registration_refusal(exc, organization=is_organizations)) from None
        except McpOAuthPkceUnsupportedError as exc:
            raise McpConnectionSetupError(f"This server cannot be signed in to: {exc}") from None
        except McpOAuthDiscoveryError as exc:
            raise McpConnectionUpstreamError(f"Could not start the sign-in: {exc}") from None

        state = _link_flow_state(browser_token) if browser_token is not None else secrets.token_urlsafe(32)
        verifier = _mcp_oauth.new_code_verifier()
        now = datetime.now(UTC)
        async with self._uow:
            if link is not None:
                await self._link_uses.purge_expired(now)
                # Of two Continues on one link, the database lets one claim it, and the other's sign-in
                # is never stored.
                if not await self._link_uses.claim(link.ticket_hash, expires_at=link.good_until):
                    logger.warning("MCP sign-in link refused reason=used server_id=%s", server_id)
                    raise McpSignInLinkUsedError
                # A purge may have swept an earlier use's record once the link expired, so a claim
                # made by then proves nothing. Raising here rolls back the purge and the claim.
                if datetime.now(UTC) >= link.good_until:
                    raise McpConnectionFlowError(_LINK_INVALID)
            # Discovery took seconds. The workspace the sign-in starts from is locked, then the server row,
            # in the order completion and a workspace's deletion take them, and both are read again: a
            # sign-in found for the server as it was cannot be stored against it as a manager has since
            # made it, nor for someone who has since left the workspace.
            if started_in is not None:
                await self._eligibility.hold(started_in)
            server = await self._reachable_in_mode(
                server_id, mode, started_in, managing=for_check or for_shared, lock=True
            )
            # On an organization's server the workspace is the one way in, so someone who left it during
            # discovery is refused now. A workspace's own server leaves that to completion, as it always has.
            if (
                started_in is not None
                and server.workspace_id is None
                and not await self._eligibility.may_connect(started_in, user_id)
            ):
                raise McpConnectionFlowError("You no longer have access to this server's workspace.")
            current = stored_oauth_client(server)
            if server.url != url or current is None or current.client_id != client.client_id:
                raise McpConnectionFlowError("The server changed while the sign-in was starting. Start it again.")
            _pin_issuer(server, current, metadata)
            await self._flows.purge_expired(now)
            if identity_id is None:
                await self._flows.remove_unbound(server_id, user_id, started_in)
            await self._flows.add(
                state_hash=_state_hash(state),
                server_id=server_id,
                workspace_id=started_in,
                user_id=user_id,
                identity_id=identity_id,
                encrypted_code_verifier=_encrypted(verifier),
                client_id=client.client_id,
                client_auth_method=client.auth_method,
                token_endpoint=metadata.token_endpoint,
                revocation_endpoint=metadata.revocation_endpoint,
                resource=metadata.resource,
                redirect_uri=redirect_uri,
                scope=metadata.scope,
                server_url=url,
                issuer=metadata.issuer,
                requires_iss=metadata.sends_iss,
                return_to=return_to,
                for_check=for_check,
                for_shared=for_shared,
                shared_account_generation=server.shared_account_generation if for_shared else None,
                expires_at=now + FLOW_LIFETIME,
            )
        logger.info("MCP sign-in started server_id=%s user_id=%s", server_id, user_id)
        return _mcp_oauth.authorization_url(
            metadata, client_id=client.client_id, redirect_uri=redirect_uri, state=state, verifier=verifier
        )

    async def read_link(self, ticket: str) -> SignInLinkTarget:
        link = self._named_by(ticket)
        async with self._uow:
            if await self._link_uses.used(link.ticket_hash):
                raise McpSignInLinkUsedError
            server = await self._reachable_in_mode(
                await self._linked_server(link), McpCredentialMode.PER_USER, link.workspace_id, managing=False
            )
            alias = (await self._users.aliases([link.user_id])).get(link.user_id)
            return SignInLinkTarget(
                server_id=server.id,
                server_name=server.name,
                server_host=urlsplit(server.url).hostname or "",
                user_id=link.user_id,
                user_alias=alias,
            )

    async def start_from_link(self, ticket: str, *, opened_by: uuid.UUID | None = None) -> LinkSignIn:
        """Starting a link spends it whether or not the sign-in finishes. Without ``opened_by`` the
        sign-in is bound to the confirming browser and only its callback finishes it.
        """
        link = self._named_by(ticket)
        if opened_by is not None and not sign_in_link_is_for(link.user_id, opened_by):
            logger.warning("MCP sign-in link refused reason=other_identity server_id=%s", link.server_id)
            raise McpSignInLinkOtherUserError
        browser_token = secrets.token_urlsafe(32) if opened_by is None else None
        async with self._uow:
            server_id = await self._linked_server(link)
        url = await self.start(
            server_id=server_id,
            user_id=link.user_id,
            identity_id=opened_by,
            browser_token=browser_token,
            link=link,
            workspace_id=link.workspace_id,
        )
        if browser_token is None:
            return LinkSignIn(url=url)
        return LinkSignIn(url=url, state=_link_flow_state(browser_token), browser_token=browser_token)

    async def _reachable_in_mode(
        self,
        server_id: uuid.UUID,
        mode: McpCredentialMode,
        workspace_id: uuid.UUID | None,
        *,
        managing: bool,
        lock: bool = False,
    ) -> WorkspaceMcpServer:
        """Whether the workspace reaches it is asked first, so a server it does not reach says
        nothing of its mode.
        """
        server = await self._servers.find(server_id, lock=lock)
        if server is None:
            raise WorkspaceMcpServerNotFoundError(server_id)
        await self._started_in(server, workspace_id, managing=managing)
        if server.credential_mode != mode:
            raise McpConnectionModeError(server_id, mode=McpCredentialMode(server.credential_mode))
        return server

    async def _started_in(
        self, server: WorkspaceMcpServer, workspace_id: uuid.UUID | None, *, managing: bool
    ) -> uuid.UUID | None:
        if server.workspace_id is not None:
            return server.workspace_id
        if managing and workspace_id is None:
            return None
        if (
            workspace_id is None
            or await self._eligibility.organization_of(workspace_id) != server.organization_id
            or not await self._views.reaches(workspace_id, server)
        ):
            raise WorkspaceMcpServerNotFoundError(server.id)
        return workspace_id

    async def _linked_server(self, link: SignInLinkTicket) -> uuid.UUID:
        """A link minted before its server was folded names the old id, which is swapped here."""
        if link.workspace_id is None:
            return link.server_id
        return (await self._views.swap_aliases(link.workspace_id, [link.server_id]))[0]

    @staticmethod
    def _named_by(ticket: str) -> SignInLinkTicket:
        named = read_sign_in_link(ticket)
        if named is None:
            raise McpConnectionFlowError(_LINK_INVALID)
        return named

    async def _server_in_mode(
        self, server_id: uuid.UUID, mode: McpCredentialMode, *, lock: bool = False
    ) -> WorkspaceMcpServer:
        server = await self._servers.find(server_id, lock=lock)
        if server is None:
            raise WorkspaceMcpServerNotFoundError(server_id)
        if server.credential_mode != mode:
            raise McpConnectionModeError(server_id, mode=McpCredentialMode(server.credential_mode))
        return server

    async def _client(
        self,
        server_id: uuid.UUID,
        mode: McpCredentialMode,
        url: str,
        stored: StoredMcpOAuthClient | None,
        metadata: McpOAuthMetadata,
        redirect_uri: str,
    ) -> McpOAuthClient:
        """Where the authorization server does not register clients, the gateway's own metadata
        document is the client if the deployment has an address.
        """
        if stored is not None and stored.serves(redirect_uri, datetime.now(UTC)):
            secret = decrypt_secret(stored.encrypted_secret) if stored.encrypted_secret else None
            return McpOAuthClient(
                client_id=stored.client_id,
                client_secret=secret,
                auth_method=stored.auth_method or _mcp_oauth.auth_method_for(secret, metadata),
            )
        registered: McpOAuthClient | None = None
        refusal = McpOAuthRegistrationError("The authorization server publishes no registration endpoint")
        if metadata.registration_endpoint is not None:
            try:
                registered = await _mcp_oauth.register_client(metadata.registration_endpoint, redirect_uri)
            except McpOAuthRegistrationError as exc:
                refusal = exc
        if registered is None:
            document_url = client_metadata_url(self._config) if metadata.takes_client_metadata else None
            if document_url is None:
                refusal.takes_client_metadata = metadata.takes_client_metadata
                raise refusal
            registered = McpOAuthClient(client_id=document_url, auth_method=_mcp_oauth.AUTH_METHOD_NONE)
        async with self._uow:
            # Two sign-ins can register at once. The row is locked and read again, and the client
            # another sign-in stored meanwhile is the one both use.
            server = await self._server_in_mode(server_id, mode, lock=True)
            if server.url != url:
                raise McpConnectionUpstreamError("The server's URL changed during the sign-in; start it again")
            current = stored_oauth_client(server)
            if (
                current is not None
                and current.serves(redirect_uri, datetime.now(UTC))
                and (not current.dynamic or _Pin.of(server).admits(metadata))
            ):
                secret = decrypt_secret(current.encrypted_secret) if current.encrypted_secret else None
                return McpOAuthClient(
                    client_id=current.client_id,
                    client_secret=secret,
                    auth_method=current.auth_method or _mcp_oauth.auth_method_for(secret, metadata),
                )
            server.oauth_client = StoredMcpOAuthClient(
                client_id=registered.client_id,
                encrypted_secret=_encrypted(registered.client_secret) if registered.client_secret else None,
                auth_method=registered.auth_method,
                dynamic=True,
                redirect_uri=redirect_uri,
                secret_expires_at=registered.secret_expires_at,
            ).model_dump()
            _set_pin(server, metadata)
        logger.info("MCP OAuth client registered server_id=%s", server_id)
        return registered

    async def receive_callback(
        self,
        *,
        state: str | None,
        code: str | None,
        error: str | None,
        iss: str | None = None,
        browser_token: str | None = None,
    ) -> CallbackOutcome:
        """A dashboard-started sign-in is finished by that dashboard, so the code is passed on and
        nothing is spent.
        """
        if not state:
            return CallbackOutcome(error="invalid_request")
        landing = await self.landing(state)
        conversation = landing.known and not landing.needs_dashboard
        if conversation and not _holds_flow(browser_token, state):
            logger.warning("MCP sign-in callback refused reason=other_browser")
            return CallbackOutcome(error="sign_in_failed", conversation=True)
        if error or not code:
            return_to = await self.abandon(state)
            # A short code the authorization server chose; anything else is not passed on.
            refused = error if error and _SAFE_ERROR.fullmatch(error) else "invalid_request"
            if not landing.needs_dashboard:
                return CallbackOutcome(error=refused, conversation=conversation)
            return CallbackOutcome(error=refused, state=state, return_to=return_to)
        if not landing.known:
            return CallbackOutcome(error="unknown_state")
        if landing.needs_dashboard:
            return CallbackOutcome(state=state, code=code, iss=iss)
        try:
            done = await self.complete(state=state, code=code, iss=iss)
        except (McpConnectionFlowError, McpConnectionUpstreamError) as exc:
            logger.info("MCP sign-in callback refused reason=%s", type(exc).__name__)
            return CallbackOutcome(error="sign_in_failed", conversation=True)
        return CallbackOutcome(
            connected=done.server_id, return_to=done.return_to, conversation=True, server_name=done.server_name
        )

    async def landing(self, state: str) -> FlowLanding:
        async with self._uow:
            flow = await self._flows.peek(_state_hash(state))
            if flow is None:
                return FlowLanding(known=False)
            return FlowLanding(known=True, needs_dashboard=flow.identity_id is not None)

    async def abandon(self, state: str) -> str | None:
        async with self._uow:
            flow = await self._flows.consume(_state_hash(state))
            return None if flow is None else flow.return_to

    async def complete(
        self, *, state: str, code: str, identity_id: uuid.UUID | None = None, iss: str | None = None
    ) -> CompletedConnection:
        """The state is consumed whatever happens, so it finishes at most one sign-in; ``iss`` is
        checked (RFC 9207).
        """
        async with self._uow:
            flow = await self._flows.consume(_state_hash(state))
            pending = (
                None
                if flow is None
                else _Pending(
                    server_id=flow.server_id,
                    workspace_id=flow.workspace_id,
                    user_id=flow.user_id,
                    identity_id=flow.identity_id,
                    encrypted_code_verifier=flow.encrypted_code_verifier,
                    client_id=flow.client_id,
                    client_auth_method=flow.client_auth_method,
                    token_endpoint=flow.token_endpoint,
                    revocation_endpoint=flow.revocation_endpoint,
                    resource=flow.resource,
                    redirect_uri=flow.redirect_uri,
                    server_url=flow.server_url,
                    issuer=flow.issuer,
                    requires_iss=flow.requires_iss,
                    return_to=flow.return_to,
                    for_check=flow.for_check,
                    for_shared=flow.for_shared,
                    shared_account_generation=flow.shared_account_generation,
                    expires_at=flow.expires_at,
                )
            )
            server = await self._servers.find(pending.server_id) if pending is not None else None
        if pending is None:
            raise McpConnectionFlowError("This sign-in is unknown or was already finished. Start it again.")
        if _is_expired(pending.expires_at, datetime.now(UTC)):
            raise McpConnectionFlowError("This sign-in took too long. Start it again.")
        if pending.identity_id is not None and pending.identity_id != identity_id:
            logger.warning("MCP sign-in refused reason=other_identity server_id=%s", pending.server_id)
            raise McpConnectionFlowError("This sign-in was started by another person. Start your own.")
        if (iss is not None or pending.requires_iss) and (
            iss is None or pending.issuer is None or iss != pending.issuer
        ):
            logger.warning("MCP sign-in refused reason=issuer_mismatch server_id=%s", pending.server_id)
            raise McpConnectionFlowError("This answer did not come from the server you were signing in to.")
        mode = McpCredentialMode.SHARED if pending.for_shared else McpCredentialMode.PER_USER
        try:
            client = (
                _client_for(server, client_id=pending.client_id, auth_method=pending.client_auth_method)
                if server is not None and server.credential_mode == mode
                else None
            )
            verifier = decrypt_secret(pending.encrypted_code_verifier)
        except (SecretDecryptionError, SecretBoxUnavailableError):
            # OTARI_SECRET_KEY changed or went away since the sign-in started. The state is spent, so it starts again.
            logger.warning("MCP sign-in secrets unreadable server_id=%s", pending.server_id)
            raise McpConnectionFlowError("This sign-in can no longer be finished. Start it again.") from None
        if server is None or client is None:
            raise McpConnectionFlowError("The server changed while you were signing in. Start it again.")
        if server.url != pending.server_url:
            # Its tokens are for the URL the sign-in was started for, whatever an edit kept of the client.
            logger.warning("MCP sign-in refused reason=url_changed server_id=%s", pending.server_id)
            raise McpConnectionFlowError("The server changed while you were signing in. Start it again.")
        if (server.oauth_client_token_endpoint, server.oauth_client_revocation_endpoint) != (
            pending.token_endpoint,
            pending.revocation_endpoint,
        ):
            # The client was saved again, or pinned elsewhere, since this sign-in started: its secret
            # is not sent to the endpoints discovered then, and they are not recorded on a connection.
            logger.warning("MCP sign-in refused reason=token_endpoint_changed server_id=%s", pending.server_id)
            raise McpConnectionFlowError("The server changed while you were signing in. Start it again.")
        workspace_id = server.workspace_id or pending.workspace_id
        if workspace_id is None and not (pending.for_check or pending.for_shared):
            raise McpConnectionFlowError("This sign-in can no longer be finished. Start it again.")
        # Copied now: the row is read again below into this same object.
        url_before = server.url
        try:
            tokens = await _mcp_oauth.exchange_code(
                pending.token_endpoint,
                client,
                code=code,
                redirect_uri=pending.redirect_uri,
                verifier=verifier,
                resource=pending.resource,
            )
        except McpOAuthTokenError as exc:
            if exc.refuses_client:
                await self._forget_registered_client(pending.server_id, pending.client_id)
            raise McpConnectionUpstreamError(f"Could not finish the sign-in: {exc}") from None
        refusal: str | None = None
        async with self._uow:
            # Locks in the order the removals take them: the workspace (a member's removal, the
            # workspace's deletion), then the server row (its edit or deletion), then the user
            # (their deletion, inside ``may_connect``). Whichever of the two commits second sees
            # the other.
            if workspace_id is not None:
                await self._eligibility.hold(workspace_id)
            # The exchange took seconds. Tokens issued for the server as it was are not stored
            # against the server as a manager has since made it.
            current = await self._servers.find(pending.server_id, lock=True)
            client_now = stored_oauth_client(current) if current is not None else None
            if (
                current is None
                or current.url != url_before
                or current.credential_mode != mode
                or client_now is None
                or client_now.client_id != pending.client_id
            ):
                refusal = "The server changed while you were signing in. Start it again."
            elif (
                current.workspace_id is None
                and workspace_id is not None
                and (
                    # A workspace deleted during the exchange holds no lock and reads as reaching every server.
                    await self._eligibility.organization_of(workspace_id) != current.organization_id
                    or not await self._views.reaches(workspace_id, current)
                )
            ):
                refusal = "This server is no longer available in your workspace."
            elif pending.for_check:
                pass
            elif pending.for_shared:
                if pending.shared_account_generation != current.shared_account_generation:
                    logger.info("MCP shared sign-in refused reason=account_ended server_id=%s", pending.server_id)
                    refusal = "The server's shared account was ended while you were signing in. Start it again."
                elif pending.identity_id is None or not (
                    # Whoever manages the server as it is now: a promotion during the exchange makes it the
                    # organization's, whose account a workspace's manager may not set.
                    await self._eligibility.may_manage(current.workspace_id, pending.identity_id)
                    if current.workspace_id is not None
                    else await self._eligibility.may_manage_organization(current.organization_id, pending.identity_id)
                ):
                    logger.info("MCP shared sign-in refused reason=no_longer_manager server_id=%s", pending.server_id)
                    refusal = "You can no longer manage this server's workspace."
                else:
                    await self._connections.put_shared(
                        pending.server_id,
                        connected_by=pending.identity_id,
                        encrypted_access_token=_encrypted(tokens.access_token),
                        encrypted_refresh_token=_encrypted(tokens.refresh_token) if tokens.refresh_token else None,
                        expires_at=_expiry(tokens, datetime.now(UTC)),
                        scope=tokens.scope,
                        client_id=pending.client_id,
                        client_auth_method=pending.client_auth_method,
                        token_endpoint=pending.token_endpoint,
                        revocation_endpoint=pending.revocation_endpoint,
                        resource=pending.resource,
                        server_url=url_before,
                    )
                    current.encrypted_token = None
                    current.health = None
            elif workspace_id is None or not await self._eligibility.may_connect(workspace_id, pending.user_id):
                logger.info("MCP sign-in refused reason=no_longer_eligible server_id=%s", pending.server_id)
                refusal = "You no longer have access to this server's workspace."
            else:
                # Under the locks above, so a removal waiting on them sees this connection and ends it.
                await self._connections.put(
                    pending.server_id,
                    pending.user_id,
                    encrypted_access_token=_encrypted(tokens.access_token),
                    encrypted_refresh_token=_encrypted(tokens.refresh_token) if tokens.refresh_token else None,
                    expires_at=_expiry(tokens, datetime.now(UTC)),
                    scope=tokens.scope,
                    client_id=pending.client_id,
                    client_auth_method=pending.client_auth_method,
                    token_endpoint=pending.token_endpoint,
                    revocation_endpoint=pending.revocation_endpoint,
                    resource=pending.resource,
                    server_url=url_before,
                )
        if refusal is not None:
            revocation = _revocation(
                pending.server_id,
                current.oauth_client_revocation_endpoint if current is not None else None,
                pending.revocation_endpoint,
                client,
                tokens.refresh_token or tokens.access_token,
            )
            if revocation is not None:
                revoke_in_background([revocation])
            raise McpConnectionFlowError(refusal)
        if pending.for_check:
            logger.info("MCP check sign-in finished server_id=%s", pending.server_id)
            return CompletedConnection(
                server_id=server.id,
                workspace_id=workspace_id,
                server_name=server.name,
                server_scope="workspace" if server.workspace_id is not None else "organization",
                return_to=pending.return_to,
                server_url=url_before,
                check_token=tokens.access_token,
                revocation=_revocation(
                    pending.server_id,
                    server.oauth_client_revocation_endpoint,
                    pending.revocation_endpoint,
                    client,
                    tokens.refresh_token or tokens.access_token,
                ),
            )
        if pending.for_shared:
            logger.info("MCP shared sign-in finished server_id=%s", pending.server_id)
            return CompletedConnection(
                server_id=server.id,
                workspace_id=workspace_id,
                server_name=server.name,
                server_scope="workspace" if server.workspace_id is not None else "organization",
                return_to=pending.return_to,
                server_url=url_before,
                shared=True,
            )
        logger.info("MCP sign-in finished server_id=%s user_id=%s", pending.server_id, pending.user_id)
        return CompletedConnection(
            server_id=server.id,
            workspace_id=workspace_id,
            server_name=server.name,
            server_scope="workspace" if server.workspace_id is not None else "organization",
            return_to=pending.return_to,
            server_url=url_before,
            user_id=pending.user_id,
        )

    async def _forget_registered_client(self, server_id: uuid.UUID, client_id: str) -> None:
        async with self._uow:
            server = await self._servers.find(server_id, lock=True)
            stored = stored_oauth_client(server) if server is not None else None
            if server is not None and stored is not None and stored.dynamic and stored.client_id == client_id:
                server.oauth_client = None
                _set_pin(server, None)
                logger.info("MCP OAuth client dropped server_id=%s reason=refused", server_id)

    async def end_for_deleted_user(self, user_id: str) -> None:
        """One block, so the deletion and these removals commit together and nothing is revoked
        before they have.
        """
        async with self._uow:
            revocations, unread, _ = await collect_revocations(self._connections, self._servers, user_id=user_id)
            await self._connections.remove_for_user(user_id)
            await self._flows.remove_for_user(user_id)
        revoke_in_background(revocations, unread=unread)

    async def disconnect(
        self,
        *,
        server_id: uuid.UUID,
        user_id: str,
        still_managed: Callable[[WorkspaceMcpServer | None], object] | None = None,
    ) -> None:
        """The revocation is best effort; a manager ending another person's connection names
        ``still_managed``.
        """
        async with self._uow:
            if still_managed is not None:
                still_managed(await self._servers.find(server_id, lock=True))
            # Locked, so a renewal in flight finishes first and it is the token it stored that is revoked.
            connection = await self._connections.find(server_id, user_id, lock=True)
            if connection is None:
                raise McpConnectionNotFoundError(server_id)
            server = await self._servers.find(server_id)
            revocation_endpoint = connection.revocation_endpoint
            encrypted_token = connection.encrypted_refresh_token or connection.encrypted_access_token
            client_id, auth_method = connection.client_id, connection.client_auth_method
            await self._connections.remove(connection)
            await self._flows.remove_for_user(user_id, [server_id])
        logger.info("MCP connection ended server_id=%s user_id=%s", server_id, user_id)
        await self._revoke_now(server, revocation_endpoint, encrypted_token, client_id, auth_method)

    async def disconnect_shared(
        self, *, server_id: uuid.UUID, still_managed: Callable[[WorkspaceMcpServer | None], object]
    ) -> None:
        """``still_managed`` asks again of the server once locked, raising where a promotion has
        since taken it out of their hands.
        """
        async with self._uow:
            server = await self._servers.find(server_id, lock=True)
            still_managed(server)
            connection = await self._connections.find_shared(server_id, lock=True)
            if connection is None or server is None:
                raise McpConnectionNotFoundError(server_id)
            revocation_endpoint = connection.revocation_endpoint
            encrypted_token = connection.encrypted_refresh_token or connection.encrypted_access_token
            client_id, auth_method = connection.client_id, connection.client_auth_method
            await self._connections.remove(connection)
            await self._flows.remove_for_server(server_id)
            # A shared sign-in already exchanging its code has left no flow to remove; this is what it finds.
            server.shared_account_generation += 1
            server.health = None
        logger.info("MCP shared connection ended server_id=%s", server_id)
        await self._revoke_now(server, revocation_endpoint, encrypted_token, client_id, auth_method)

    async def _revoke_now(
        self,
        server: WorkspaceMcpServer | None,
        revocation_endpoint: str | None,
        encrypted_token: str,
        client_id: str,
        auth_method: str,
    ) -> None:
        if revocation_endpoint is None or server is None:
            return
        server_id = server.id
        try:
            client = _client_for(server, client_id=client_id, auth_method=auth_method)
            revocation = (
                None
                if client is None
                else _revocation(
                    server_id,
                    server.oauth_client_revocation_endpoint,
                    revocation_endpoint,
                    client,
                    decrypt_secret(encrypted_token),
                )
            )
            if revocation is not None:
                try:
                    async with asyncio.timeout(_REVOCATION_DEADLINE_SECONDS):
                        revoked = await _mcp_oauth.revoke(
                            revocation.endpoint, revocation.client, token=revocation.token
                        )
                except TimeoutError:
                    revoked = False
                logger.info("MCP connection revocation server_id=%s confirmed=%s", server_id, revoked)
        except (ValueError, SecretBoxUnavailableError):
            logger.warning("MCP connection revocation skipped server_id=%s reason=unreadable", server_id)


@dataclass(frozen=True, slots=True)
class _Refreshed:
    token: str | None = None
    generation: str | None = None
    sign_in_required: bool = False
    refused_client_id: str | None = None


# One renewal at a time per connection inside this process. The row lock orders renewals across
# workers on PostgreSQL; this also orders them where the database takes no row lock (SQLite).
_refresh_locks: weakref.WeakValueDictionary[tuple[uuid.UUID, str | None], asyncio.Lock] = weakref.WeakValueDictionary()
# Renewals whose caller went away, kept referenced until they finish: the loop holds tasks weakly.
_renewals: set[asyncio.Task[_Refreshed]] = set()


def _generation(connection: McpUserConnection | McpSharedConnection) -> str:
    """A shared account's sign-in replaces the row, so its creation time names it; renewals update
    the row and keep the same generation.
    """
    return connection.created_at.isoformat()


def _issued_for(connection: McpUserConnection | McpSharedConnection, server: McpServerRef) -> bool:
    return server.url is None or connection.server_url == server.url


def _require_issued_for(connection: McpUserConnection | McpSharedConnection, server: McpServerRef) -> None:
    """A URL edit and a new sign-in landing between the URL and token reads would send the new token
    to the old URL.
    """
    if not _issued_for(connection, server):
        logger.warning("MCP token withheld reason=url_changed server_id=%s", server.id)
        raise McpConnectionUnavailableError(server.id)


class McpUserTokens:
    """``release`` returns the pooled connection before a renewal, which holds the row lock across
    the authorization server call.
    """

    def __init__(
        self,
        connections: McpUserConnectionRepository,
        *,
        unit_of_work: Callable[[], AbstractAsyncContextManager[UnitOfWork]] = create_unit_of_work,
        release: Callable[[], Awaitable[object]] | None = None,
    ) -> None:
        self._connections = connections
        self._unit_of_work = unit_of_work
        self._release = release

    async def connected(self, user_id: str | None, server_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        if user_id is None:
            return set()
        return await self._connections.connected_server_ids(user_id, server_ids)

    async def with_shared_account(self, server_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        return set(await self._connections.shared_for_servers(server_ids))

    async def token_for(self, row: WorkspaceMcpServer | McpServerRef, user_id: str) -> str:
        # Copied before anything may release the session and expire the row.
        server = row if isinstance(row, McpServerRef) else McpServerRef.of(row)
        connection = await self._connections.find(server.id, user_id)
        if connection is None:
            raise McpSignInRequiredError(server.id, name=server.name, user_id=user_id)
        _require_issued_for(connection, server)
        now = datetime.now(UTC)
        stale = decrypt_secret(connection.encrypted_access_token)
        if not _needs_refresh(connection, now):
            return stale
        # Copied before the renewal releases the session, which can expire the row.
        expires_at = connection.expires_at
        outcome = await self._shielded_renew(server, user_id, stale=stale, rejected=False)
        if outcome.sign_in_required:
            raise McpSignInRequiredError(server.id, name=server.name, user_id=user_id)
        if outcome.token is not None:
            return outcome.token
        if _is_expired(expires_at, datetime.now(UTC)):
            raise McpConnectionUnavailableError(server.id)
        return stale

    async def shared_token_for(self, row: WorkspaceMcpServer | McpServerRef) -> str | None:
        account = await self.shared_account_for(row)
        return account[0] if account is not None else None

    async def shared_account_for(self, row: WorkspaceMcpServer | McpServerRef) -> tuple[str, str] | None:
        server = row if isinstance(row, McpServerRef) else McpServerRef.of(row)
        connection = await self._connections.find_shared(server.id)
        if connection is None:
            return None
        _require_issued_for(connection, server)
        generation = _generation(connection)
        stale = decrypt_secret(connection.encrypted_access_token)
        if not _needs_refresh(connection, datetime.now(UTC)):
            return stale, generation
        expires_at = connection.expires_at
        outcome = await self._shielded_renew(server, None, stale=stale, rejected=False)
        if outcome.sign_in_required:
            return None
        if outcome.token is not None and outcome.generation is not None:
            # Read together under the lock: a sign-in that replaced the account meanwhile is named by its own.
            return outcome.token, outcome.generation
        if _is_expired(expires_at, datetime.now(UTC)):
            raise McpConnectionUnavailableError(server.id)
        return stale, generation

    async def shared_generation(self, server_id: uuid.UUID) -> str | None:
        connection = await self._connections.find_shared(server_id)
        return _generation(connection) if connection is not None else None

    async def renew_rejected_shared(self, row: WorkspaceMcpServer | McpServerRef, rejected: str) -> tuple[str, str]:
        server = row if isinstance(row, McpServerRef) else McpServerRef.of(row)
        outcome = await self._shielded_renew(server, None, stale=rejected, rejected=True)
        if outcome.token is None or outcome.generation is None:
            raise McpConnectionUnavailableError(server.id)
        return outcome.token, outcome.generation

    async def renew_rejected(self, row: WorkspaceMcpServer | McpServerRef, user_id: str, rejected: str) -> str:
        """A token can be revoked before its recorded expiry, so a refusal is the only sign; renewed
        once regardless of expiry.
        """
        server = row if isinstance(row, McpServerRef) else McpServerRef.of(row)
        outcome = await self._shielded_renew(server, user_id, stale=rejected, rejected=True)
        if outcome.sign_in_required:
            raise McpSignInRequiredError(server.id, name=server.name, user_id=user_id)
        if outcome.token is None:
            raise McpConnectionUnavailableError(server.id)
        return outcome.token

    async def _shielded_renew(
        self, server: McpServerRef, user_id: str | None, *, stale: str, rejected: bool
    ) -> _Refreshed:
        """Once the lock is held the renewal runs in a task that releases it, because a rotated
        refresh token must be stored to keep the grant.
        """
        if self._release is not None:
            await self._release()
        key = (server.id, user_id)
        lock = _refresh_locks.get(key)
        if lock is None:
            lock = _refresh_locks[key] = asyncio.Lock()
        await lock.acquire()
        # Nothing awaits between taking the lock and starting the task that releases it.
        task = asyncio.get_running_loop().create_task(
            self._renew(lock, server, user_id, stale=stale, rejected=rejected)
        )
        _renewals.add(task)
        task.add_done_callback(_renewals.discard)
        try:
            return await asyncio.shield(task)
        except DATABASE_ERRORS as exc:
            logger.warning(
                "MCP token renewal could not run server_id=%s error=%s", server.id, describe_database_error(exc)
            )
            return _Refreshed()

    async def _renew(
        self, lock: asyncio.Lock, server: McpServerRef, user_id: str | None, *, stale: str, rejected: bool
    ) -> _Refreshed:
        """Renewals of one connection are serialized by row lock and re-read, because a server may
        end the grant when a spent refresh token is resent.
        """
        try:
            async with self._unit_of_work() as uow, uow:
                outcome = await self._renew_locked(uow, server, user_id, stale=stale, rejected=rejected)
        finally:
            lock.release()
        if outcome.refused_client_id is not None:
            # After the connection's lock is released: a shared account's disconnection locks the
            # server row before the connection, and taking them the other way round here would deadlock.
            await self._forget_refused_client(server.id, outcome.refused_client_id)
        return outcome

    async def _forget_refused_client(self, server_id: uuid.UUID, client_id: str) -> None:
        try:
            async with self._unit_of_work() as uow, uow:
                row = await WorkspaceMcpServerRepository(uow).find(server_id, lock=True)
                held = stored_oauth_client(row) if row is not None else None
                if row is not None and held is not None and held.dynamic and held.client_id == client_id:
                    row.oauth_client = None
                    _set_pin(row, None)
                    logger.info("MCP OAuth client dropped server_id=%s reason=refused", server_id)
        except DATABASE_ERRORS as exc:
            logger.warning(
                "MCP OAuth client could not be dropped server_id=%s error=%s", server_id, describe_database_error(exc)
            )

    async def _renew_locked(
        self, uow: UnitOfWork, server: McpServerRef, user_id: str | None, *, stale: str, rejected: bool
    ) -> _Refreshed:
        connections = McpUserConnectionRepository(uow)
        connection: McpUserConnection | McpSharedConnection | None
        if user_id is None:
            connection = await connections.find_shared(server.id, lock=True)
        else:
            connection = await connections.find(server.id, user_id, lock=True)
        if connection is None:
            return _Refreshed(sign_in_required=True)
        if not _issued_for(connection, server):
            return _Refreshed()
        now = datetime.now(UTC)
        current = decrypt_secret(connection.encrypted_access_token)
        if current != stale and (rejected or not _needs_refresh(connection, now)):
            return _Refreshed(token=current, generation=_generation(connection))
        client = _client_from(server.client, client_id=connection.client_id, auth_method=connection.client_auth_method)
        if client is not None and not _approved(server.token_endpoint, connection.token_endpoint, client):
            # The client's secret is not approved for this connection's token endpoint; only a new
            # sign-in helps past the token's lifetime.
            logger.warning("MCP token renewal refused reason=endpoint_not_approved server_id=%s", server.id)
            if not rejected and not _is_expired(connection.expires_at, now):
                return _Refreshed()
            return _Refreshed(sign_in_required=True)
        if connection.encrypted_refresh_token is None or client is None:
            if not rejected and not _is_expired(connection.expires_at, now):
                return _Refreshed()
            await connections.remove(connection)
            logger.info("MCP connection ended server_id=%s user_id=%s reason=not_renewable", server.id, user_id)
            return _Refreshed(sign_in_required=True)
        try:
            # A deadline on the exchange: its timeouts are per read, and the row stays locked meanwhile.
            # It covers sending and reading only, so an answer that arrived is always stored below.
            tokens = await _mcp_oauth.refresh(
                connection.token_endpoint,
                client,
                refresh_token=decrypt_secret(connection.encrypted_refresh_token),
                resource=connection.resource,
                deadline=RENEWAL_DEADLINE_SECONDS,
            )
        except McpOAuthTokenError as exc:
            # Only a client Otari registered itself is replaced at the next sign-in, so its grants
            # end here.
            registered = server.client
            gone = exc.is_permanent or (exc.refuses_client and registered is not None and registered.dynamic)
            if not gone:
                logger.warning(
                    "MCP token renewal failed server_id=%s status=%s error=%s",
                    server.id,
                    exc.status_code,
                    exc.error_code,
                )
                return _Refreshed()
            await connections.remove(connection)
            logger.info(
                "MCP connection ended server_id=%s user_id=%s reason=%s",
                server.id,
                user_id,
                exc.error_code or f"http_{exc.status_code}",
            )
            return _Refreshed(sign_in_required=True, refused_client_id=None if exc.is_permanent else client.client_id)
        await connections.store_tokens(
            connection,
            encrypted_access_token=_encrypted(tokens.access_token),
            encrypted_refresh_token=_encrypted(tokens.refresh_token) if tokens.refresh_token else None,
            expires_at=_expiry(tokens, now),
            # An omitted scope means the grant's scope is unchanged (RFC 6749 section 5.1).
            scope=tokens.scope if tokens.scope is not None else connection.scope,
        )
        logger.info("MCP token renewed server_id=%s user_id=%s", server.id, user_id)
        return _Refreshed(token=tokens.access_token, generation=_generation(connection))


__all__ = [
    "CALLBACK_PATH",
    "McpConnectionEligibility",
    "UserAliases",
    "McpRevocation",
    "McpServerRef",
    "renews_through",
    "revocations_for",
    "collect_revocations",
    "revoke_in_background",
    "sign_in_problem",
    "sign_in_unavailable",
    "CallbackOutcome",
    "DASHBOARD_CALLBACK_ROUTE",
    "CompletedConnection",
    "FlowLanding",
    "McpConnectionService",
    "McpUserTokens",
    "StoredMcpOAuthClient",
    "callback_url",
    "client_metadata",
    "checked_return_to",
    "require_per_user_support",
    "stored_oauth_client",
]
