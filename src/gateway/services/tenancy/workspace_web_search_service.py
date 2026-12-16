"""A policy may veto and narrow, never grant; the backend is an operator concern, so nothing here
can point a workspace elsewhere.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.exceptions.tools_exceptions import WebSearchPolicyResolutionFailedError, WebSearchPolicyResolutionFailure
from gateway.models.tenancy import User, Workspace
from gateway.models.tools import CodeExecutor, ResolvedWebSearchConfig, WebTool, WorkspaceWebSearchConfig
from gateway.services.tenancy import authorization
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.web_retrieval_policy import read_domain_list

if TYPE_CHECKING:
    from gateway.services.tools import WorkspaceSearchKeys

# The largest result ceiling the column holds (a 32-bit integer); a larger value is refused as
# malformed rather than failing in the database.
_MAX_STORED_RESULTS = 2_147_483_647
_MAX_PROVIDER_OPTION_KEYS = 30
_MAX_PROVIDER_OPTIONS_BYTES = 4096
_MAX_PURPOSE_HINT_LENGTH = 2048


class InvalidStoredWebSearchDomainError(ValueError): ...


def _normalize_domains(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    hosts = read_domain_list([raw for raw in value if not (isinstance(raw, str) and not raw.strip())])
    return list(hosts) if hosts else None


def _check_provider_options(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Bounded by key count and serialized size: the count alone would admit a multi-megabyte value."""
    if value is None:
        return None
    if len(value) > _MAX_PROVIDER_OPTION_KEYS:
        raise ValueError(f"at most {_MAX_PROVIDER_OPTION_KEYS} provider_options keys are allowed")
    if len(json.dumps(value, default=str)) > _MAX_PROVIDER_OPTIONS_BYTES:
        raise ValueError(f"provider_options must serialize to at most {_MAX_PROVIDER_OPTIONS_BYTES} bytes")
    return value or None


class WorkspaceWebSearchConfigUpdate(BaseModel):
    """The configuration to store for a workspace, as a whole.

    ``PUT`` semantics, ported from the hosted ``WorkspaceWebSearchConfigUpdate``:
    what is sent is what the workspace has afterwards, so an omitted field is
    cleared rather than left as it was.
    """

    # Required rather than defaulted: no row means unnarrowed here, so either default would surprise
    # somebody.
    enabled: bool = Field(
        description=(
            "False refuses web access for this workspace through otari_web_search, "
            "otari_web_fetch, and POST /api/v1/search."
        )
    )
    max_results: int | None = Field(
        default=None,
        gt=0,
        le=_MAX_STORED_RESULTS,
        description=(
            "Search only: ceiling on results one search returns, through otari_web_search and "
            "POST /api/v1/search; it only ever lowers the count a request asks for. Unset, the "
            "max_results of the tool or the organization key is the limit, or else the provider's own maximum."
        ),
    )
    purpose_hint: str | None = Field(
        default=None,
        max_length=_MAX_PURPOSE_HINT_LENGTH,
        description="Search only: hint used when a request declares otari_web_search without one of its own",
    )
    allowed_domains: list[str] | None = Field(
        default=None,
        description=(
            "Filters Search results and constrains initial and redirected Fetch destinations; "
            "intersected with any list the request sends"
        ),
    )
    blocked_domains: list[str] | None = Field(
        default=None,
        description=(
            "Filters Search results and blocks initial and redirected Fetch destinations; "
            "added to any list the request sends"
        ),
    )
    provider_options: dict[str, Any] | None = Field(
        default=None,
        description="Search only: provider-specific knobs forwarded to the backend; request keys win",
    )
    search_executor: CodeExecutor | None = Field(
        default=None,
        description=(
            "Who runs a provider-native web-search declaration (Anthropic's web_search_<date>, OpenAI's "
            "web_search) for this workspace: 'auto' (the provider when it runs the tool natively for the "
            "model, else this gateway's search), 'otari' or 'provider'. Pins over the request's "
            "Otari-Web-Search header; null leaves the header in charge. The deployment's "
            "web_search_intercept still claims every search"
        ),
    )
    fetch_executor: CodeExecutor | None = Field(
        default=None,
        description=(
            "Who runs a provider-native web-fetch declaration (Anthropic's web_fetch_<date>) for this "
            "workspace, in search_executor's vocabulary. Pins over the request's Otari-Web-Fetch header; "
            "null leaves the header in charge"
        ),
    )

    @field_validator("search_executor", "fetch_executor", mode="before")
    @classmethod
    def _parse_executor(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        parsed = CodeExecutor.parse(value)
        return value if parsed is None else parsed

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def _check_domains(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_domains(value)

    @field_validator("provider_options")
    @classmethod
    def _validate_provider_options(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return _check_provider_options(value)


class WorkspaceWebSearchConfigPublic(BaseModel):
    """A workspace's web-search configuration, or the unconfigured one it has without a row."""

    workspace_id: uuid.UUID
    # False when the workspace has no row: everything else is then the deployment's own behavior,
    # not a stored decision.
    configured: bool
    # Whether the deployment has a search of its own or the workspace has a usable organization
    # search key.
    web_search_configured: bool
    default_enabled: bool
    enabled: bool
    max_results: int | None
    purpose_hint: str | None
    allowed_domains: list[str] | None
    blocked_domains: list[str] | None
    provider_options: dict[str, Any] | None
    search_executor: CodeExecutor | None
    fetch_executor: CodeExecutor | None
    created_at: str | None
    updated_at: str | None

    @classmethod
    def unconfigured(
        cls, workspace_id: uuid.UUID, *, web_search_configured: bool, default_enabled: bool
    ) -> WorkspaceWebSearchConfigPublic:
        return cls(
            workspace_id=workspace_id,
            configured=False,
            web_search_configured=web_search_configured,
            default_enabled=default_enabled,
            enabled=default_enabled,
            max_results=None,
            purpose_hint=None,
            allowed_domains=None,
            blocked_domains=None,
            provider_options=None,
            search_executor=None,
            fetch_executor=None,
            created_at=None,
            updated_at=None,
        )

    @classmethod
    def from_model(
        cls, config: WorkspaceWebSearchConfig, *, web_search_configured: bool, default_enabled: bool
    ) -> WorkspaceWebSearchConfigPublic:
        return cls(
            workspace_id=config.workspace_id,
            configured=True,
            web_search_configured=web_search_configured,
            default_enabled=default_enabled,
            enabled=config.enabled,
            max_results=config.max_results,
            purpose_hint=config.purpose_hint,
            allowed_domains=config.allowed_domains,
            blocked_domains=config.blocked_domains,
            provider_options=config.provider_options,
            search_executor=CodeExecutor.parse(config.search_executor),
            fetch_executor=CodeExecutor.parse(config.fetch_executor),
            created_at=config.created_at.isoformat(),
            updated_at=config.updated_at.isoformat(),
        )


async def resolve_workspace_web_search_config(
    db: AsyncSession,
    workspace_id: uuid.UUID,
) -> ResolvedWebSearchConfig | None:
    """``None`` and a row that narrows nothing are the same outcome for callers; only the management
    surface reports the difference as ``configured``.
    """
    config = await db.get(WorkspaceWebSearchConfig, workspace_id)
    if config is None:
        return None
    return ResolvedWebSearchConfig(
        enabled=config.enabled,
        max_results=config.max_results,
        purpose_hint=config.purpose_hint,
        allowed_domains=_stored_domains(config.allowed_domains),
        blocked_domains=_stored_domains(config.blocked_domains),
        provider_options=config.provider_options,
        authorized_tools=None,
        # A stored value outside the vocabulary reads as no pin, so an old row does not fail every
        # request.
        search_executor=CodeExecutor.parse(config.search_executor),
        fetch_executor=CodeExecutor.parse(config.fetch_executor),
    )


def _stored_domains(value: object) -> tuple[str, ...] | None:
    try:
        return read_domain_list(value)
    except ValueError as exc:
        raise InvalidStoredWebSearchDomainError("stored web-search domain list is invalid") from exc


HasSearchKey = Callable[[uuid.UUID], Awaitable[bool]]


_NO_NARROWING = ResolvedWebSearchConfig(
    enabled=True,
    max_results=None,
    purpose_hint=None,
    allowed_domains=None,
    blocked_domains=None,
    provider_options=None,
    authorized_tools=None,
)
_NOT_TURNED_ON = replace(_NO_NARROWING, enabled=False)


class WorkspaceWebSearchPolicies:
    def __init__(self, db: AsyncSession, *, search_keys: WorkspaceSearchKeys, on_without_policy: bool) -> None:
        self._db = db
        self._search_keys = search_keys
        self._on_without_policy = on_without_policy

    async def resolve(
        self, workspace_id: uuid.UUID, requested_tools: Sequence[WebTool]
    ) -> ResolvedWebSearchConfig | None:
        # A stored row authorizes no tool by name, so requested tools decide only which keys are
        # read.
        try:
            policy = await resolve_workspace_web_search_config(self._db, workspace_id)
        except InvalidStoredWebSearchDomainError:
            raise WebSearchPolicyResolutionFailedError(WebSearchPolicyResolutionFailure.STORED_POLICY_INVALID) from None
        if policy is None and not self._on_without_policy:
            return _NOT_TURNED_ON
        search = WebTool.SEARCH in requested_tools
        keys = await self._search_keys.keys_for(
            workspace_id, search=search, fetch=search or WebTool.FETCH in requested_tools
        )
        if keys.search is None and keys.fetch is None:
            return policy
        return replace(policy or _NO_NARROWING, credential=keys.search, fetch_credential=keys.fetch)

    async def access(self, workspace_id: uuid.UUID) -> tuple[bool, ResolvedWebSearchConfig]:
        """The policy carries the search and fetch keys whatever the switch says; an invalid stored
        row refuses every web declaration.
        """
        try:
            stored = await resolve_workspace_web_search_config(self._db, workspace_id)
        except InvalidStoredWebSearchDomainError:
            stored, allowed = None, False
        else:
            allowed = stored.enabled if stored is not None else self._on_without_policy
        keys = await self._search_keys.keys_for(workspace_id, search=True, fetch=True)
        return allowed, replace(stored or _NO_NARROWING, credential=keys.search, fetch_credential=keys.fetch)

    async def executors(self, workspace_id: uuid.UUID) -> tuple[CodeExecutor | None, CodeExecutor | None]:
        """Reads the pins alone: a stored domain rule governs only a tool Otari runs, so an invalid
        one must not refuse a keyword the provider runs.
        """
        config = await self._db.get(WorkspaceWebSearchConfig, workspace_id)
        if config is None:
            return None, None
        return CodeExecutor.parse(config.search_executor), CodeExecutor.parse(config.fetch_executor)


class WorkspaceWebSearchService:
    def __init__(
        self, db: AsyncSession, *, web_search_configured: bool, default_enabled: bool, has_search_key: HasSearchKey
    ):
        self.db = db
        self.organizations = OrganizationService(db, membership_listener=None)
        # Passed in rather than read here: whether a backend is configured is a question about the
        # running config, which the route layer already holds.
        self.web_search_configured = web_search_configured
        self.default_enabled = default_enabled
        self.has_search_key = has_search_key

    async def get_config(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceWebSearchConfigPublic:
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)
        config = await self.db.get(WorkspaceWebSearchConfig, workspace.id)
        if config is None:
            return await self._unconfigured(workspace.id)
        return await self._public(config, workspace.id)

    async def set_config(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        request: WorkspaceWebSearchConfigUpdate,
    ) -> WorkspaceWebSearchConfigPublic:
        """Read-then-insert with no lock, so the primary key refuses the second writer; the ``PUT``
        is idempotent, so the loser re-reads the winner's row.
        """
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)
        # Read off the row once: a rollback below expires every instance, so `workspace.id`
        # afterwards would be a lazy load that cannot be awaited.
        resolved_id = workspace.id

        config = await self.db.get(WorkspaceWebSearchConfig, resolved_id)
        if config is None:
            config = WorkspaceWebSearchConfig(workspace_id=resolved_id)
            self.db.add(config)
        self._apply(config, request)

        try:
            await self._commit()
        except IntegrityError:
            # `_commit` has already rolled back, which makes this read usable: a failed flush leaves
            # the session unusable and raises `PendingRollbackError`.
            config = await self.db.get(WorkspaceWebSearchConfig, resolved_id)
            if config is None:
                raise
            self._apply(config, request)
            await self._commit()
        await self.db.refresh(config)
        return await self._public(config, resolved_id)

    async def clear_config(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceWebSearchConfigPublic:
        """Idempotent: a workspace with no row answers with the unconfigured shape rather than a
        404.
        """
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)

        config = await self.db.get(WorkspaceWebSearchConfig, workspace.id)
        if config is not None:
            await self.db.delete(config)
            await self._commit()
        return await self._unconfigured(workspace.id)

    async def _commit(self) -> None:
        """SQLAlchemy leaves a session with a failed flush unusable, so skipping the rollback gives
        `PendingRollbackError` instead of the real error.
        """
        try:
            await self.db.commit()
        except SQLAlchemyError:
            await self.db.rollback()
            raise

    @staticmethod
    def _apply(config: WorkspaceWebSearchConfig, request: WorkspaceWebSearchConfigUpdate) -> None:
        config.enabled = request.enabled
        config.max_results = request.max_results
        config.purpose_hint = _blank_to_none(request.purpose_hint)
        config.allowed_domains = request.allowed_domains
        config.blocked_domains = request.blocked_domains
        config.provider_options = request.provider_options
        config.search_executor = request.search_executor.value if request.search_executor is not None else None
        config.fetch_executor = request.fetch_executor.value if request.fetch_executor is not None else None

    async def _can_search(self, workspace_id: uuid.UUID) -> bool:
        return self.web_search_configured or await self.has_search_key(workspace_id)

    async def _public(
        self, config: WorkspaceWebSearchConfig, workspace_id: uuid.UUID
    ) -> WorkspaceWebSearchConfigPublic:
        return WorkspaceWebSearchConfigPublic.from_model(
            config, web_search_configured=await self._can_search(workspace_id), default_enabled=self.default_enabled
        )

    async def _unconfigured(self, workspace_id: uuid.UUID) -> WorkspaceWebSearchConfigPublic:
        return WorkspaceWebSearchConfigPublic.unconfigured(
            workspace_id,
            web_search_configured=await self._can_search(workspace_id),
            default_enabled=self.default_enabled,
        )

    async def _resolve_manageable(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        """Visibility first, so a workspace the caller may not see answers 404, indistinguishable
        from a nonexistent one; the role check then answers 403.
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )
        return workspace


def _blank_to_none(value: str | None) -> str | None:
    """A cleared text input arrives as ``""``, which would store an empty hint that reads as
    configured while injecting nothing.
    """
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
