"""A mandated guardrail can only make fewer requests succeed, so an entry may carry a URL and
credential; composition is organization-controlled only.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast, get_args

from fastapi import BackgroundTasks
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session
from gateway.exceptions.guardrails_exceptions import (
    OrganizationGuardrailAlreadyExistsError,
    OrganizationGuardrailArgumentsNotDeclaredError,
    OrganizationGuardrailArgumentsUnreadableError,
    OrganizationGuardrailCheckFailedError,
    OrganizationGuardrailCredentialNeedsUrlError,
    OrganizationGuardrailCredentialRequiredError,
    OrganizationGuardrailDefinitionNotFoundError,
    OrganizationGuardrailKwargsUnreadableError,
    OrganizationGuardrailLimitReachedError,
    OrganizationGuardrailNoEndpointError,
    OrganizationGuardrailNotFoundError,
    OrganizationGuardrailScopeConflictError,
    OrganizationGuardrailSingleBackendError,
    OrganizationGuardrailTestsItsDefinitionError,
    OrganizationGuardrailUnsafeUrlError,
)
from gateway.exceptions.organizations_exceptions import WorkspaceNotFoundError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.log_config import logger
from gateway.models.guardrails import (
    DEFAULT_DIRECTIONS,
    GuardrailConfig,
    GuardrailDirection,
    GuardrailMode,
    OrganizationGuardrail,
    OrganizationGuardrailDefinition,
    OrganizationGuardrailWorkspace,
    distinct_directions,
)
from gateway.models.secret_fields import (
    carries_redaction,
    changes_beside_secrets,
    redact_secret_like_values,
    restore_is_unsafe,
    restore_redacted_values,
    stored_secrets_survive,
)
from gateway.models.tenancy import User
from gateway.ports.growth_signal_port import GrowthAction, GrowthActivationEvent, GrowthSignalPort
from gateway.repositories.tenancy import WorkspaceRepository
from gateway.services.guardrail_catalog import reaches_service, refused_arguments, tenant_arguments
from gateway.services.guardrails import (
    GuardrailsNotReachableError,
    GuardrailVerdict,
    InProcessGuardrail,
    deployment_guardrails_url,
    require_base_url,
    run_input_guardrails,
)
from gateway.services.memory import GuardrailOutcome, GuardrailsUnavailableError
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_mapping,
    decrypt_secret,
    encrypt_mapping,
    encrypt_secret,
    readable_mapping,
)
from gateway.services.tenancy.organization_guardrail_runner import handle as held_guardrail
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.url_safety import UnsafeURLError, validate_mcp_url

# A fan-out bound, not a latency bound: guardrails run sequentially and each fail-open entry spends
# its whole deadline.
MAX_GUARDRAILS_PER_ORGANIZATION = 10

# The scope list is written whole on every write, so it needs a bound; a larger organization uses
# ``applies_to_all_workspaces``.
MAX_SCOPED_WORKSPACES = 500

_MAX_LIST_LIMIT = 1000

_MAX_TEST_TEXT = 10_000

# Sentinel for "this PATCH did not mention the field", which differs from "cleared it".
_UNSET = object()


class OrganizationGuardrailCreate(BaseModel):
    """Request body for mandating a guardrail across an organization.

    ``credential`` is never stored as sent: it is encrypted with
    ``OTARI_SECRET_KEY`` and only the ciphertext is kept, the same convention
    `tools.WorkspaceMcpServer` and `providers.ProviderCredential` use. It is
    sent to the endpoint as ``Authorization: Bearer`` when the guardrail runs,
    so it authenticates this gateway to the guardrails service the entry names.
    A guardrail *vendor's* own key is not this: the guardrails service builds
    its guardrails from the operator's YAML and holds those itself.

    A credential therefore requires ``url``. The deployment's ``guardrails_url``
    is not necessarily encrypted (the shipped compose file makes it a same-host
    ``http://`` sidecar) and this row cannot see what it is set to, so an entry
    that fell back to it could not promise the bearer was sent over https. See
    `_require_url_for_credential`.
    """

    # The generator fills every string with "string", which this schema refuses for `url`, and
    # generated samples reach readers through the OpenAPI spec.
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "profile": "prompt-injection",
                "mode": "block",
                "url": "https://guardrails.internal.example",
                "credential": "sk-guardrails-...",
                "applies_to_all_workspaces": True,
            }
        }
    )

    profile: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] = Field(
        description="Profile name configured on the guardrails service, unique within the organization",
    )
    url: str | None = Field(
        default=None,
        max_length=2048,
        description="Guardrails endpoint for this entry; null uses the deployment's guardrails_url",
    )
    credential: str | None = Field(
        default=None,
        max_length=8192,
        description=(
            "Bearer credential for this entry's endpoint. Requires url to be set, and https: "
            "an entry with no endpoint of its own falls back to the deployment's guardrails_url, "
            "which is commonly a same-host http sidecar. Encrypted at rest, never returned"
        ),
    )
    definition_id: uuid.UUID | None = Field(
        default=None,
        description=(
            "A guardrail definition of this organization for Otari to build and run itself, "
            "instead of calling a profile on a guardrails service. Mutually exclusive with url "
            "and credential, which name a service"
        ),
    )
    mode: GuardrailMode = Field(
        default="monitor",
        description=(
            "monitor records the verdict and forwards the request; block refuses flagged input or a flagged "
            "answer with 403 and withholds a flagged tool result or tool call"
        ),
    )
    on: Annotated[list[GuardrailDirection], AfterValidator(distinct_directions)] = Field(
        default_factory=lambda: list(DEFAULT_DIRECTIONS),
        min_length=1,
        description=(
            "What the guardrail reads: input (the caller's input), tool_results, tool_calls (each call "
            "before it runs or reaches the client), output (the model's answer)"
        ),
    )
    on_unavailable: Literal["block", "monitor"] = Field(
        default="block",
        description="What a block-mode entry does when the guardrails service cannot be reached or gives no verdict",
    )
    validate_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Extra kwargs for the check itself, sent to the guardrails service or handed to the "
            "guardrail this entry's definition builds"
        ),
    )
    enabled: bool = Field(default=True, description="False stops the guardrail everywhere without discarding it")
    applies_to_all_workspaces: bool = Field(
        default=False,
        description=(
            "True runs this in every workspace of the organization, including one created later; "
            "false runs it only in the workspaces named by workspace_ids"
        ),
    )
    workspace_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_SCOPED_WORKSPACES,
        description="Workspaces this guardrail runs in. Must be empty when applies_to_all_workspaces is true",
    )
    applies_to_memory: bool = Field(
        default=True,
        description=(
            "True also runs this over what agents propose to agent memory in those workspaces, before it is kept; "
            "false checks requests only"
        ),
    )

    @model_validator(mode="after")
    def _reject_redundant_scope(self) -> OrganizationGuardrailCreate:
        """The flag wins at resolve time, so storing both would keep a workspace list that never
        decides anything.
        """
        if self.applies_to_all_workspaces and self.workspace_ids:
            raise ValueError("workspace_ids must be empty when applies_to_all_workspaces is true")
        return self


class OrganizationGuardrailUpdate(BaseModel):
    """Partial update. Only the fields the caller sets are applied.

    ``credential`` and ``url`` have three states rather than two, which is what
    a write-only field and its nullable partner need: omit to leave the stored
    value alone, send ``""`` to clear it, send a value to replace it. An
    explicit ``null`` also leaves them alone, matching
    `WorkspaceMcpServerUpdate`: a client that serializes its whole form back,
    with an empty credential box it never filled in, must not destroy a
    credential it was never shown. An edit that sends the checks somewhere else
    is the exception: the credential and any secret ``validate_kwargs`` were
    entered for where they went, so the edit must send them again or clear them.

    ``workspace_ids`` replaces the scope whole when sent; ``[]`` clears it.

    ``definition_id`` diverges: an explicit ``null`` **clears** it. The rule
    above protects a field the client was never shown, and this one is returned
    on every read, so a form sending ``null`` is sending back a field it was
    given rather than an empty box it never filled in. Omitting it still leaves
    the link alone.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "mode": "monitor",
                "url": "https://guardrails.internal.example",
                "credential": "sk-guardrails-...",
            }
        }
    )

    # ``None`` is this schema's not-sent marker and the validator refuses it, so
    # ``SkipJsonSchema[None]`` keeps the spec from advertising ``null``.
    profile: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | SkipJsonSchema[None]
    ) = None
    url: str | None = Field(default=None, max_length=2048)
    credential: str | None = Field(default=None, max_length=8192)
    definition_id: uuid.UUID | None = Field(
        default=None,
        description=(
            "The organization's own definition this mandate runs. Unlike url and credential, "
            "an explicit null clears the link; omit the field to leave it as it is"
        ),
    )
    mode: GuardrailMode | SkipJsonSchema[None] = None
    on: Annotated[list[GuardrailDirection], AfterValidator(distinct_directions)] | SkipJsonSchema[None] = Field(
        default=None, min_length=1
    )
    on_unavailable: Literal["block", "monitor"] | SkipJsonSchema[None] = None
    validate_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replaces the stored kwargs whole. A parameter sent as *** keeps the value stored "
            "under that name, which is how a credential-shaped one survives an edit of the rest "
            "of the entry"
        ),
    )
    enabled: bool | SkipJsonSchema[None] = None
    applies_to_all_workspaces: bool | SkipJsonSchema[None] = None
    workspace_ids: list[uuid.UUID] | None = Field(default=None, max_length=MAX_SCOPED_WORKSPACES)
    applies_to_memory: bool | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _reject_explicit_nulls(self) -> OrganizationGuardrailUpdate:
        """A ``NOT NULL`` violation arrives as the same ``IntegrityError`` the unique index raises,
        so it would be reported as a profile collision.
        """
        nulled = [
            field
            for field in (
                "profile",
                "mode",
                "on",
                "on_unavailable",
                "enabled",
                "applies_to_all_workspaces",
                "applies_to_memory",
            )
            if field in self.model_fields_set and getattr(self, field) is None
        ]
        if nulled:
            raise ValueError(f"{', '.join(nulled)} cannot be null; omit the field to leave it unchanged")
        return self


class OrganizationGuardrailPublic(BaseModel):
    """The API-facing shape. Never carries the credential, nor a credential-shaped parameter.

    ``validate_kwargs`` is the second place a credential lives on this row, and
    the one with no column of its own: a guardrail class can take a vendor key
    as a parameter, so the form offers a box for it and whatever is typed there
    is stored as plain JSON. It is masked the way
    ``org_provider_keys.client_args`` is, by the *name* of the entry rather than
    by what the guardrail catalog says about it, so the mask still applies when
    the guardrails service is down and no catalog can be read.
    """

    id: uuid.UUID
    organization_id: uuid.UUID
    profile: str
    url: str | None
    has_credential: bool
    # Returned in clear, which is what makes an explicit null on the update schema a clear.
    definition_id: uuid.UUID | None
    mode: str
    on: list[GuardrailDirection]
    on_unavailable: str
    validate_kwargs: dict[str, Any] | None = Field(
        description=(
            "Extra kwargs for the check itself, sent to the guardrails service or handed to the "
            "guardrail this entry's definition builds. A parameter whose name looks "
            "credential-shaped comes back as *** rather than its stored value; sending that *** "
            "back keeps what is stored"
        ),
    )
    enabled: bool
    applies_to_all_workspaces: bool
    # Empty for an entry that applies to every workspace, where the scope rows are not consulted.
    workspace_ids: list[uuid.UUID]
    applies_to_memory: bool
    created_at: str
    updated_at: str

    @classmethod
    def from_model(
        cls,
        guardrail: OrganizationGuardrail,
        *,
        validate_kwargs: dict[str, Any] | None,
        workspace_ids: list[uuid.UUID],
    ) -> OrganizationGuardrailPublic:
        return cls(
            id=guardrail.id,
            organization_id=guardrail.organization_id,
            profile=guardrail.profile,
            url=guardrail.url,
            has_credential=guardrail.encrypted_credential is not None,
            definition_id=guardrail.definition_id,
            mode=guardrail.mode,
            on=_stored_directions(guardrail.on),
            on_unavailable=guardrail.on_unavailable,
            validate_kwargs=redact_secret_like_values(validate_kwargs),
            enabled=guardrail.enabled,
            applies_to_all_workspaces=guardrail.applies_to_all_workspaces,
            workspace_ids=[] if guardrail.applies_to_all_workspaces else workspace_ids,
            applies_to_memory=guardrail.applies_to_memory,
            created_at=guardrail.created_at.isoformat(),
            updated_at=guardrail.updated_at.isoformat(),
        )


class OrganizationGuardrailsPublic(BaseModel):
    data: list[OrganizationGuardrailPublic]
    count: int


class OrganizationGuardrailTest(BaseModel):
    """Text to run one mandate's check over, as a request would."""

    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(min_length=1, max_length=_MAX_TEST_TEXT)] = Field(
        description="The input to check, as a request's user text would reach it"
    )
    validate_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Per-check arguments to send in place of the stored ones; omitted sends the stored ones. "
            "A *** keeps the value stored under that name"
        ),
    )


class OrganizationGuardrailTestResult(BaseModel):
    """The guardrails service's verdict on the text, in the fields a request's check reports."""

    valid: bool | None = Field(description="False when the guardrail flagged the text, null when it gave no verdict")
    explanation: str | None = Field(description="The service's reason, when it gives one")
    score: float | None = Field(description="The service's score, when it gives one")


@dataclass(frozen=True)
class ResolvedOrganizationGuardrail:
    """A value type, not the ORM row, so admission does not lazily touch the session and no secret
    rides on the request-body model :class:`GuardrailConfig`.
    """

    config: GuardrailConfig
    credential: str | None
    definition_id: uuid.UUID | None


async def resolve_organization_guardrails(
    db: AsyncSession,
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID,
    for_memory: bool = False,
) -> list[ResolvedOrganizationGuardrail]:
    """One uncached indexed read per completion request; both ids come off the authenticating key,
    and an undecryptable credential raises, never runs open. ``for_memory`` keeps only those that
    also check what agents propose to its memory (``applies_to_memory``).
    """
    stmt = (
        select(OrganizationGuardrail)
        .outerjoin(
            OrganizationGuardrailWorkspace,
            and_(
                OrganizationGuardrailWorkspace.organization_guardrail_id == OrganizationGuardrail.id,
                OrganizationGuardrailWorkspace.workspace_id == workspace_id,
            ),
        )
        .where(
            OrganizationGuardrail.organization_id == organization_id,
            OrganizationGuardrail.enabled.is_(True),
            or_(
                OrganizationGuardrail.applies_to_all_workspaces.is_(True),
                OrganizationGuardrailWorkspace.workspace_id.is_not(None),
            ),
        )
        .order_by(OrganizationGuardrail.profile)
    )
    if for_memory:
        stmt = stmt.where(OrganizationGuardrail.applies_to_memory.is_(True))
    rows = (await db.execute(stmt)).scalars().all()
    return [
        ResolvedOrganizationGuardrail(
            config=GuardrailConfig(
                profile=row.profile,
                url=row.url,
                mode=_stored_mode(row.mode),
                on=_stored_directions(row.on),
                on_unavailable=_stored_mode(row.on_unavailable),
                validate_kwargs=decrypt_mapping(row.encrypted_validate_kwargs) or {},
            ),
            credential=decrypt_secret(row.encrypted_credential) if row.encrypted_credential else None,
            definition_id=row.definition_id,
        )
        for row in rows
    ]


def _stored_directions(value: object) -> list[GuardrailDirection]:
    known = get_args(GuardrailDirection)
    directions = [d for d in value if d in known] if isinstance(value, list) else []
    return cast("list[GuardrailDirection]", directions) or list(DEFAULT_DIRECTIONS)


async def run_organization_guardrails(
    mandates: Sequence[ResolvedOrganizationGuardrail],
    text: str,
    *,
    organization_id: uuid.UUID,
    default_url: str | None,
    held: Callable[[uuid.UUID, uuid.UUID], InProcessGuardrail | None],
) -> GuardrailVerdict:
    """Run an organization's mandates over ``text`` as a request's input is run, with no caller or policy layer.

    For what reaches no completion endpoint but still answers to the organization's mandates, such as what an
    agent proposes to memory. Each mandate keeps its own endpoint, credential, ``mode`` and ``on_unavailable``,
    and one that names a definition is answered by the guardrail this worker holds (``held``, the runner's
    lookup), exactly as :func:`gateway.api.routes._pipeline.merge_guardrail_layers` leaves them when nothing
    else is merged in: a profile an organization mandates once, so nothing here overlays.

    Every entry is mandated, so an endpoint that fails its safety check is the mandate being unevaluable, governed
    by its own settings, and never a caller's malformed request.

    Raises:
        GuardrailsNotReachableError: a mandate that fails closed could not be evaluated, or gave no verdict.
    """
    return await run_input_guardrails(
        [mandate.config for mandate in mandates],
        text,
        default_url=default_url,
        credentials={mandate.config.profile: mandate.credential for mandate in mandates if mandate.credential},
        mandated=frozenset(mandate.config.profile for mandate in mandates),
        in_process={
            mandate.config.profile: held(organization_id, mandate.definition_id)
            for mandate in mandates
            if mandate.definition_id is not None
        },
    )


class _MemoryMandate:
    """The guardrails an organization mandates for one workspace, run over a memory proposal."""

    def __init__(
        self, config: GatewayConfig, organization_id: uuid.UUID, mandates: list[ResolvedOrganizationGuardrail]
    ) -> None:
        self._config = config
        self._organization_id = organization_id
        self._mandates = mandates

    async def check(self, text: str) -> GuardrailOutcome:
        try:
            verdict = await run_organization_guardrails(
                self._mandates,
                text,
                organization_id=self._organization_id,
                default_url=deployment_guardrails_url(self._config),
                held=held_guardrail,
            )
        except GuardrailsNotReachableError as exc:
            # The reason names the profile and the endpoint, for the operator, and never what was checked.
            logger.warning("A mandated guardrail could not check a memory proposal: %s", exc)
            raise GuardrailsUnavailableError from None
        return GuardrailOutcome(
            blocked=tuple(result.profile for result in verdict.flagged if result.mode == "block"),
            monitored=tuple(result.profile for result in verdict.flagged if result.mode != "block"),
            unchecked=tuple(result.profile for result in verdict.results if result.status != "evaluated"),
        )


class MemoryMandates:
    """The guardrails an organization mandates for a workspace's agent memory, read as the request path reads them."""

    def __init__(self, config: GatewayConfig) -> None:
        self._config = config

    async def mandated(self, organization_id: uuid.UUID, workspace_id: uuid.UUID) -> _MemoryMandate | None:
        try:
            # On a session of its own, closed before any check runs, so no transaction idles over one.
            async with create_session() as session:
                mandates = await resolve_organization_guardrails(
                    session, organization_id=organization_id, workspace_id=workspace_id, for_memory=True
                )
        except (SecretBoxUnavailableError, SecretDecryptionError) as exc:
            # As on a request, a mandate whose credential will not open is not run unauthenticated.
            logger.error(
                "Organization guardrail credential could not be decrypted for organization %s: %s",
                organization_id,
                exc,
            )
            raise GuardrailsUnavailableError from None
        return _MemoryMandate(self._config, organization_id, mandates) if mandates else None


def _stored_mode(value: str) -> Literal["block", "monitor"]:
    """Unreachable through the API, and resolves to ``block`` because a security control must not
    silently stop enforcing when something writes around the schemas.
    """
    return "monitor" if value == "monitor" else "block"


def _require_url_for_credential(url: str | None, has_credential: bool) -> None:
    """Without a URL the entry goes to the deployment's ``guardrails_url``, possibly plain ``http``,
    sending the bearer in clear.
    """
    if has_credential and url is None:
        raise OrganizationGuardrailCredentialNeedsUrlError()


def _require_single_backend(url: str | None, has_credential: bool, definition_id: uuid.UUID | None) -> None:
    """Checked before :func:`_require_url_for_credential`, or a credential beside a definition would
    get a misleading error.
    """
    if definition_id is not None and (url is not None or has_credential):
        raise OrganizationGuardrailSingleBackendError()


async def _require_declared_arguments(
    profile: str,
    url: str | None,
    definition_id: uuid.UUID | None,
    arguments: dict[str, Any] | None,
    deployment_url: str | None,
) -> None:
    if definition_id is not None or not arguments or not deployment_url:
        return
    if not reaches_service(url, deployment_url):
        return
    refused = refused_arguments(arguments, await tenant_arguments(deployment_url, profile))
    if refused:
        raise OrganizationGuardrailArgumentsNotDeclaredError(profile, refused)


def _keeps_stored_arguments(stored: dict[str, Any] | None, request: OrganizationGuardrailUpdate) -> bool:
    if stored is None:
        return False
    sent = "validate_kwargs" in request.model_fields_set
    return stored_secrets_survive(stored, request.validate_kwargs, sent=sent)


def _changes_beside_secrets(stored: dict[str, Any] | None, submitted: dict[str, Any] | None) -> bool:
    """Any text argument can decide where a secret goes, so only a mask sent where a value is stored
    counts as no change.
    """
    if stored is None:
        return True
    return changes_beside_secrets(stored, restore_redacted_values(submitted, stored) or {})


async def _validate_url(url: str, *, has_credential: bool) -> None:
    """Checked at write to catch a mistake when it is made, and again on the request path, which
    still holds when DNS moves under a URL that was safe when stored.
    """
    try:
        require_base_url(url)
        await validate_mcp_url(url, has_authorization_token=has_credential)
    except UnsafeURLError as exc:
        raise OrganizationGuardrailUnsafeUrlError(str(exc)) from exc


def _encrypted_kwargs(validate_kwargs: dict[str, Any] | None) -> str | None:
    try:
        return encrypt_mapping(validate_kwargs or None)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("organization guardrail credentials") from None


def _encrypted(credential: str) -> str:
    try:
        return encrypt_secret(credential)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("organization guardrail credentials") from None


class OrganizationGuardrailService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.organizations = OrganizationService(db, membership_listener=None)

    async def _manageable_organization_id(self, user: User) -> uuid.UUID:
        """One gate for reads and writes: a row names an external endpoint this gateway connects to
        and which carry a credential, which not every member needs.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        return organization.id

    async def _get_or_404(self, organization_id: uuid.UUID, guardrail_id: uuid.UUID) -> OrganizationGuardrail:
        guardrail = await self.db.get(OrganizationGuardrail, guardrail_id)
        if guardrail is None or guardrail.organization_id != organization_id:
            raise OrganizationGuardrailNotFoundError(guardrail_id)
        return guardrail

    async def _require_definition_in_organization(self, organization_id: uuid.UUID, definition_id: uuid.UUID) -> None:
        """Not the isolation control (the composite foreign key is); another organization's
        definition reads as not found, so there is no existence oracle.
        """
        found = (
            await self.db.execute(
                select(OrganizationGuardrailDefinition.id).where(
                    OrganizationGuardrailDefinition.id == definition_id,
                    OrganizationGuardrailDefinition.organization_id == organization_id,
                )
            )
        ).scalar_one_or_none()
        if found is None:
            raise OrganizationGuardrailDefinitionNotFoundError(definition_id)

    async def _scope_ids(self, guardrail_ids: list[uuid.UUID]) -> dict[uuid.UUID, list[uuid.UUID]]:
        if not guardrail_ids:
            return {}
        rows = (
            await self.db.execute(
                select(
                    OrganizationGuardrailWorkspace.organization_guardrail_id,
                    OrganizationGuardrailWorkspace.workspace_id,
                ).where(OrganizationGuardrailWorkspace.organization_guardrail_id.in_(guardrail_ids))
            )
        ).all()
        scoped: dict[uuid.UUID, list[uuid.UUID]] = {guardrail_id: [] for guardrail_id in guardrail_ids}
        for guardrail_id, workspace_id in rows:
            scoped[guardrail_id].append(workspace_id)
        return scoped

    async def _public(self, guardrail: OrganizationGuardrail) -> OrganizationGuardrailPublic:
        scoped = await self._scope_ids([guardrail.id])
        return OrganizationGuardrailPublic.from_model(
            guardrail,
            validate_kwargs=readable_mapping(guardrail.encrypted_validate_kwargs),
            workspace_ids=scoped.get(guardrail.id, []),
        )

    async def _require_workspaces_in_organization(
        self, organization_id: uuid.UUID, workspace_ids: list[uuid.UUID]
    ) -> list[uuid.UUID]:
        """Checked before any write so a foreign workspace id fails instead of silently narrowing
        the scope; reported as not found, so there is no cross-tenant existence oracle.
        """
        requested = list(dict.fromkeys(workspace_ids))
        if not requested:
            return []
        found = {
            workspace.id
            for workspace in await WorkspaceRepository(self.db).get_by_ids(set(requested))
            if workspace.organization_id == organization_id
        }
        missing = set(requested) - found
        if missing:
            raise WorkspaceNotFoundError(next(iter(sorted(missing, key=str))))
        return requested

    async def _replace_scope(self, guardrail_id: uuid.UUID, workspace_ids: list[uuid.UUID]) -> None:
        await self.db.execute(
            delete(OrganizationGuardrailWorkspace).where(
                OrganizationGuardrailWorkspace.organization_guardrail_id == guardrail_id
            )
        )
        for workspace_id in workspace_ids:
            self.db.add(
                OrganizationGuardrailWorkspace(organization_guardrail_id=guardrail_id, workspace_id=workspace_id)
            )

    async def list_guardrails(
        self,
        *,
        user: User,
        skip: int = 0,
        limit: int = 100,
    ) -> OrganizationGuardrailsPublic:
        organization_id = await self._manageable_organization_id(user)
        limit = min(limit, _MAX_LIST_LIMIT)
        total = (
            await self.db.execute(
                select(func.count())
                .select_from(OrganizationGuardrail)
                .where(OrganizationGuardrail.organization_id == organization_id)
            )
        ).scalar_one()
        rows = list(
            (
                await self.db.execute(
                    select(OrganizationGuardrail)
                    .where(OrganizationGuardrail.organization_id == organization_id)
                    .order_by(OrganizationGuardrail.profile)
                    .offset(skip)
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        scoped = await self._scope_ids([row.id for row in rows])
        return OrganizationGuardrailsPublic(
            data=[
                OrganizationGuardrailPublic.from_model(
                    row,
                    validate_kwargs=readable_mapping(row.encrypted_validate_kwargs),
                    workspace_ids=scoped.get(row.id, []),
                )
                for row in rows
            ],
            count=total,
        )

    async def create_guardrail(
        self,
        *,
        user: User,
        request: OrganizationGuardrailCreate,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
        deployment_url: str | None = None,
    ) -> OrganizationGuardrailPublic:
        """``deployment_url`` is the operator's guardrails service, which a mandate with no ``url``
        is sent to; the first-guardrail event reads current state.
        """
        organization_id = await self._manageable_organization_id(user)

        existing = (
            await self.db.execute(
                select(func.count())
                .select_from(OrganizationGuardrail)
                .where(OrganizationGuardrail.organization_id == organization_id)
            )
        ).scalar_one()
        if existing >= MAX_GUARDRAILS_PER_ORGANIZATION:
            raise OrganizationGuardrailLimitReachedError(MAX_GUARDRAILS_PER_ORGANIZATION)

        url = _blank_to_none(request.url)
        credential = _blank_to_none(request.credential)
        _require_single_backend(url, credential is not None, request.definition_id)
        _require_url_for_credential(url, credential is not None)
        if url is not None:
            await _validate_url(url, has_credential=credential is not None)
        if request.definition_id is not None:
            await self._require_definition_in_organization(organization_id, request.definition_id)
        await _require_declared_arguments(
            request.profile, url, request.definition_id, request.validate_kwargs, deployment_url
        )
        workspace_ids = await self._require_workspaces_in_organization(
            organization_id, [] if request.applies_to_all_workspaces else request.workspace_ids
        )

        guardrail = OrganizationGuardrail(
            organization_id=organization_id,
            profile=request.profile,
            url=url,
            encrypted_credential=_encrypted(credential) if credential else None,
            definition_id=request.definition_id,
            mode=request.mode,
            on=list(request.on),
            on_unavailable=request.on_unavailable,
            encrypted_validate_kwargs=_encrypted_kwargs(restore_redacted_values(request.validate_kwargs, None)),
            enabled=request.enabled,
            applies_to_all_workspaces=request.applies_to_all_workspaces,
            applies_to_memory=request.applies_to_memory,
        )
        self.db.add(guardrail)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            await self.db.rollback()
            raise OrganizationGuardrailAlreadyExistsError(request.profile) from exc

        await self._replace_scope(guardrail.id, workspace_ids)
        await self._commit()
        await self.db.refresh(guardrail)
        if growth is not None and background_tasks is not None:
            await growth.record_action(
                background_tasks=background_tasks,
                action=GrowthAction.GUARDRAIL_CREATED,
                user_id=user.id,
                email=user.email,
                organization_id=organization_id,
            )
        if existing == 0 and growth is not None and background_tasks is not None and user.email is not None:
            await growth.record_activation(
                background_tasks=background_tasks,
                event=GrowthActivationEvent.FIRST_GUARDRAIL_CONFIGURED,
                user_id=user.id,
                email=user.email,
            )
        return await self._public(guardrail)

    async def update_guardrail(
        self,
        *,
        user: User,
        guardrail_id: uuid.UUID,
        request: OrganizationGuardrailUpdate,
        deployment_url: str | None = None,
    ) -> OrganizationGuardrailPublic:
        organization_id = await self._manageable_organization_id(user)
        guardrail = await self._get_or_404(organization_id, guardrail_id)
        # Locked and re-read: an edit that moved the endpoint meanwhile must be what this decides
        # against, or a secret restored from the old row would land on the new endpoint.
        await self.db.refresh(guardrail, with_for_update=True)

        fields = request.model_fields_set
        # Resolved before writing because URL and credential together decide whether an http
        # endpoint is admissible, even if the request never names the URL.
        new_credential: Any = _UNSET
        if "credential" in fields and request.credential is not None:
            new_credential = _blank_to_none(request.credential)
        effective_has_credential = (
            (new_credential is not None) if new_credential is not _UNSET else guardrail.encrypted_credential is not None
        )
        new_url: Any = _UNSET
        if "url" in fields and request.url is not None:
            new_url = _blank_to_none(request.url)
        effective_url = new_url if new_url is not _UNSET else guardrail.url
        # Read through ``model_fields_set`` because a sent null is the clear.
        new_definition_id: Any = request.definition_id if "definition_id" in fields else _UNSET
        effective_definition_id = new_definition_id if new_definition_id is not _UNSET else guardrail.definition_id
        # Checked against the pair so both ways in are closed: adding a credential to an entry with
        # no endpoint, and clearing the endpoint of one that keeps its credential.
        _require_single_backend(effective_url, effective_has_credential, effective_definition_id)
        _require_url_for_credential(effective_url, effective_has_credential)
        # Credentials are never shown, so moving the endpoint or definition, or changing the profile
        # or arguments, requires re-entering or clearing them.
        moves = (effective_url, effective_definition_id) != (guardrail.url, guardrail.definition_id)
        keeps_credential = new_credential is _UNSET and guardrail.encrypted_credential is not None
        reprofiles = request.profile is not None and request.profile != guardrail.profile
        stored_arguments = readable_mapping(guardrail.encrypted_validate_kwargs)
        changes_arguments = "validate_kwargs" in fields and _changes_beside_secrets(
            stored_arguments, request.validate_kwargs
        )
        if (moves and keeps_credential) or (
            (moves or reprofiles or changes_arguments) and _keeps_stored_arguments(stored_arguments, request)
        ):
            logger.warning("Organization guardrail edit refused reason=stored_secrets_elsewhere id=%s", guardrail.id)
            raise OrganizationGuardrailCredentialRequiredError
        # Unreadable arguments were entered for the old destination, and an edit never overwrites
        # ciphertext it cannot read, so a move or rename waits until they can be read.
        if (moves or reprofiles) and stored_arguments is None and guardrail.encrypted_validate_kwargs is not None:
            logger.warning("Organization guardrail edit refused reason=arguments_unreadable id=%s", guardrail.id)
            raise OrganizationGuardrailArgumentsUnreadableError
        if effective_url is not None:
            await _validate_url(effective_url, has_credential=effective_has_credential)
        if new_definition_id is not _UNSET and new_definition_id is not None:
            await self._require_definition_in_organization(organization_id, new_definition_id)
        reaches_the_service = bool(deployment_url) and (
            effective_definition_id is None
            and reaches_service(effective_url, deployment_url or "")
            and not (guardrail.definition_id is None and reaches_service(guardrail.url, deployment_url or ""))
        )
        if "validate_kwargs" in fields or reprofiles or reaches_the_service:
            await _require_declared_arguments(
                request.profile if request.profile is not None else guardrail.profile,
                effective_url,
                effective_definition_id,
                request.validate_kwargs if "validate_kwargs" in fields else stored_arguments,
                deployment_url,
            )

        applies_to_all = (
            request.applies_to_all_workspaces
            if request.applies_to_all_workspaces is not None
            else guardrail.applies_to_all_workspaces
        )
        scope_change: list[uuid.UUID] | None = None
        if applies_to_all:
            if request.workspace_ids:
                raise OrganizationGuardrailScopeConflictError()
            # Cleared rather than left inert, or they would reinstate an unreviewed workspace set
            # when the flag is switched off.
            scope_change = []
        elif request.workspace_ids is not None:
            scope_change = await self._require_workspaces_in_organization(organization_id, request.workspace_ids)

        if new_url is not _UNSET:
            guardrail.url = new_url
        if new_credential is not _UNSET:
            guardrail.encrypted_credential = _encrypted(new_credential) if new_credential else None
        if new_definition_id is not _UNSET:
            guardrail.definition_id = new_definition_id
        if request.profile is not None:
            guardrail.profile = request.profile
        if request.mode is not None:
            guardrail.mode = request.mode
        if request.on is not None:
            guardrail.on = list(request.on)
        if request.on_unavailable is not None:
            guardrail.on_unavailable = request.on_unavailable
        if "validate_kwargs" in fields:
            # ``from_model`` masks credential-shaped entries, so a resubmitted ``***`` keeps the
            # stored value.
            stored_kwargs = readable_mapping(guardrail.encrypted_validate_kwargs)
            if restore_is_unsafe(
                stored_kwargs, request.validate_kwargs, sealed=guardrail.encrypted_validate_kwargs is not None
            ):
                raise OrganizationGuardrailKwargsUnreadableError
            restored = restore_redacted_values(request.validate_kwargs, stored_kwargs)
            guardrail.encrypted_validate_kwargs = _encrypted_kwargs(restored)
        if request.enabled is not None:
            guardrail.enabled = request.enabled
        if request.applies_to_all_workspaces is not None:
            guardrail.applies_to_all_workspaces = request.applies_to_all_workspaces
        if request.applies_to_memory is not None:
            guardrail.applies_to_memory = request.applies_to_memory

        # Flushed first because `_replace_scope`'s DELETE autoflushes this UPDATE, letting a profile
        # collision escape as a raw ``IntegrityError``.
        attempted_profile = guardrail.profile
        try:
            await self.db.flush()
        except IntegrityError as exc:
            await self.db.rollback()
            raise OrganizationGuardrailAlreadyExistsError(attempted_profile) from exc

        if scope_change is not None:
            await self._replace_scope(guardrail.id, scope_change)

        try:
            await self._commit()
        except IntegrityError as exc:
            raise OrganizationGuardrailAlreadyExistsError(attempted_profile) from exc
        await self.db.refresh(guardrail)
        return await self._public(guardrail)

    async def test_guardrail(
        self,
        *,
        user: User,
        guardrail_id: uuid.UUID,
        request: OrganizationGuardrailTest,
        default_url: str | None,
    ) -> OrganizationGuardrailTestResult:
        """Runs as ``block`` with ``on_unavailable="block"`` whatever is stored, so a failure is
        reported rather than recorded as inconclusive. Works on a paused mandate too.
        """
        organization_id = await self._manageable_organization_id(user)
        guardrail = await self._get_or_404(organization_id, guardrail_id)
        if guardrail.definition_id is not None:
            raise OrganizationGuardrailTestsItsDefinitionError()
        url = guardrail.url
        if url is None and not default_url:
            raise OrganizationGuardrailNoEndpointError()
        profile = guardrail.profile
        credential = decrypt_secret(guardrail.encrypted_credential) if guardrail.encrypted_credential else None
        stored_kwargs = readable_mapping(guardrail.encrypted_validate_kwargs)
        if (
            "validate_kwargs" in request.model_fields_set
            and carries_redaction(request.validate_kwargs)
            and _changes_beside_secrets(stored_kwargs, request.validate_kwargs)
        ):
            logger.warning("Organization guardrail test refused reason=stored_secrets_elsewhere id=%s", guardrail.id)
            raise OrganizationGuardrailCredentialRequiredError
        validate_kwargs = (
            restore_redacted_values(request.validate_kwargs, stored_kwargs)
            if "validate_kwargs" in request.model_fields_set
            else stored_kwargs
        ) or {}
        # Ends the read so no transaction idles over a call of up to 30 seconds.
        await self.db.rollback()
        await _require_declared_arguments(profile, url, None, validate_kwargs, default_url)

        config = GuardrailConfig(
            profile=profile, url=url, mode="block", on_unavailable="block", validate_kwargs=validate_kwargs
        )
        try:
            verdict = await run_input_guardrails(
                [config],
                request.text,
                default_url=default_url,
                credentials={profile: credential} if credential else None,
                allow_no_verdict=True,
            )
        except UnsafeURLError as exc:
            raise OrganizationGuardrailUnsafeUrlError(str(exc)) from exc
        except GuardrailsNotReachableError as exc:
            reason = type(exc.__cause__ or exc).__name__
            logger.warning("Testing organization guardrail %s failed: %s", profile, reason)
            raise OrganizationGuardrailCheckFailedError() from exc
        result = verdict.results[0]
        return OrganizationGuardrailTestResult(
            valid=result.valid,
            explanation=None if result.explanation is None else str(result.explanation),
            score=float(result.score)
            if isinstance(result.score, int | float) and not isinstance(result.score, bool)
            else None,
        )

    async def delete_guardrail(self, *, user: User, guardrail_id: uuid.UUID) -> None:
        organization_id = await self._manageable_organization_id(user)
        guardrail = await self._get_or_404(organization_id, guardrail_id)
        await self.db.delete(guardrail)
        await self._commit()

    async def _commit(self) -> None:
        """A failed flush leaves the session unusable, so skipping the rollback raises
        ``PendingRollbackError`` instead of the real error.
        """
        try:
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise


def _blank_to_none(value: str | None) -> str | None:
    """A cleared text input arrives as ``""``, which is how the three-state fields say "clear it";
    storing it would read as configured while carrying nothing.
    """
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
