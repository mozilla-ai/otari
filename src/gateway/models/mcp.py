from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from contextlib import asynccontextmanager

from pydantic import BaseModel, ConfigDict, Field, StrictBool
from pydantic.json_schema import SkipJsonSchema

# At most 50 servers per workspace (``MAX_MCP_SERVERS_PER_WORKSPACE``), declared here so the bound
# is enforceable at parse time.
MAX_MCP_SERVER_IDS = 50

# Hex characters kept from the revision digest, well inside the 1-to-128-character wire format.
REVISION_LENGTH = 32

TokenRenewer = Callable[[str], Awaitable[str]]


class AttachedTimeBudget:
    """Token renewal, URL checks and connecting all draw on one budget, so a hanging attached server
    costs a request at most this much; servers the request named are not drawn.
    """

    def __init__(self, seconds: float) -> None:
        self._left = seconds

    def left(self) -> float:
        return self._left

    def charge(self, seconds: float) -> None:
        self._left = max(0.0, self._left - seconds)

    @asynccontextmanager
    async def spend(self) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            async with asyncio.timeout(self._left):
                yield
        finally:
            self.charge(loop.time() - started)


class McpServerConfig(BaseModel):
    """Inline MCP server configuration accepted by generation requests.

    Streamable HTTP transport. The `url` must be reachable from the gateway process.

    URL safety (SSRF guard against private/link-local/reserved IP ranges, plus
    rejecting plain ``http://`` when ``authorization_token`` is set) is
    enforced by :func:`gateway.services.url_safety.validate_mcp_url`, called
    from the async request pipeline (``prepare_gateway_tools``) rather than
    here at parse time: the safety check does a DNS lookup, which must be
    awaited so it can't block the event loop, and Pydantic validators run
    synchronously during request-body parsing.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=1)
    authorization_token: str | None = None
    purpose_hint: str | None = Field(default=None, max_length=2000)
    allowed_tools: list[str] | None = None
    # A stored server's; an inline one names what it wants in ``allowed_tools``.
    blocked_tools: SkipJsonSchema[list[str] | None] = Field(default=None, exclude=True)
    # Admission's, never the caller's: it overwrites whatever a body carries and is on neither the
    # wire nor a revision. ``None`` means every tool.
    caller_tool_patterns: SkipJsonSchema[list[str] | None] = Field(default=None, exclude=True)
    caller_access_source: SkipJsonSchema[str | None] = Field(default=None, exclude=True)
    stored_server_id: SkipJsonSchema[str | None] = Field(default=None, exclude=True)
    # Admission's: ``shared`` or ``per_user``, so what a request learns is not recorded once the
    # server has switched to the other.
    credential_mode: SkipJsonSchema[str | None] = Field(default=None, exclude=True)
    # The workspace attached it and the request did not name it, so one that cannot be reached is
    # left out rather than failing the request.
    attached: SkipJsonSchema[bool] = Field(default=False, exclude=True)
    renew_token: SkipJsonSchema[TokenRenewer | None] = Field(default=None, exclude=True)
    attached_budget: SkipJsonSchema[AttachedTimeBudget | None] = Field(default=None, exclude=True)


def is_mcp_tool_exposed(
    name: str, *, allowed_tools: Collection[str] | None, blocked_tools: Collection[str] | None
) -> bool:
    """The server's own ceiling, over every access rule. ``allowed_tools`` of ``[]`` exposes nothing."""
    return (allowed_tools is None or name in allowed_tools) and name not in (blocked_tools or ())


class ResolvedMcpServer(BaseModel):
    """One stored MCP server, resolved for the authenticated workspace.

    The internal counterpart of :class:`McpServerConfig`: the same connection
    details, plus the two fields the stored-server endpoints need and an inline
    request body cannot carry. ``id`` is what the exactly-one-matching-entry
    check compares, and ``enabled`` is what separates the disabled-server 404
    from a server the caller cannot see at all.

    Lives here rather than beside the resolver, because a port may name only a model.
    """

    # ``enabled`` defaults true, but an explicit value is strict: lax coercion would read a
    # resolver's ``"no"`` as enabled.
    model_config = ConfigDict(extra="ignore")

    id: uuid.UUID
    name: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=1)
    authorization_token: str | None = None
    # Stands for the credential in the revision: a per-user server's token changes at every renewal,
    # which no application authorized against.
    credential_revision: str | None = None
    enabled: StrictBool = True
    # Not part of the revision: who may reach a server is the caller's concern, not its
    # configuration.
    everyone_tools: list[str] = Field(default_factory=lambda: ["*"])
    read_tools: list[str] = Field(default_factory=list)
    purpose_hint: str | None = Field(default=None, max_length=2000)
    allowed_tools: list[str] | None = None
    blocked_tools: list[str] | None = None
    # On an organization's server, its limit on the workspace's callers, ``@read`` expanded. Not in
    # the revision, like ``everyone_tools``.
    tool_limit: list[str] | None = None
    renew_token: SkipJsonSchema[TokenRenewer | None] = Field(default=None, exclude=True)
    credential_mode: SkipJsonSchema[str | None] = Field(default=None, exclude=True)

    @property
    def revision(self) -> str:
        """Pure function of the fields that change what an execution does; ``name`` and
        ``purpose_hint`` are excluded and the credential contributes only a digest.
        """
        fields: dict[str, object] = {
            "url": self.url,
            "credential": _credential_fingerprint(self.credential_revision or self.authorization_token),
            "enabled": self.enabled,
            "allowed_tools": None if self.allowed_tools is None else sorted(self.allowed_tools),
        }
        if self.blocked_tools:
            # Left out when empty: a revision an application already holds must survive an upgrade.
            fields["blocked_tools"] = sorted(self.blocked_tools)
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:REVISION_LENGTH]


def _credential_fingerprint(token: str | None) -> str:
    if token is None:
        return ""
    return hashlib.sha256(token.encode()).hexdigest()
