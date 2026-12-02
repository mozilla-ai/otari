"""Organization-scoped guardrail configuration: CRUD, and the request-path resolve.

The fourth and last of the config planes #655 asked about, and the only one whose
rows sit *above* the deployment rather than below it. ``guardrails_url`` stays a
deployment concern in ``runtime_settings`` (``routes/tool_settings.py``), request
handlers still run whatever a caller asks for, and a deployment that configures
no organization guardrails behaves exactly as it did (otari#654).

**What a row is.** One guardrail an organization mandates: a profile on the
guardrails service, an optional endpoint and credential of its own, the two
failure-handling modes a request-body entry already carries, and the switch that
decides whether it runs in every workspace of the organization or only in the
ones its scope names. At admission the rows in scope for the request's workspace
are merged into the effective guardrail list, exactly as a routing policy's
mandate already is, with the stricter setting winning on every axis.

**Why this stays inside the #655/#678 rule** even though it is a layer adding
configuration rather than narrowing one: a mandated guardrail can only make
fewer requests succeed, never more. That is also why an entry may carry a URL
and a credential where a workspace code execution policy may not. A
sandbox is a capability the tenant would be acquiring; a guardrail is a
restriction the tenant is accepting, and a caller can already point a
request-body guardrail at an endpoint of their own
(``models/guardrails.GuardrailConfig.url``), so nothing here is reachable that
was not reachable before.

**Composition with the layer below is org-controlled only.** There is no
workspace opt-in and no workspace opt-out: a veto would widen what succeeds
beyond what the organization permitted, which is the one thing #678 forbids.
otari-ai's ``organization_guardrail_key_access`` row, with its three states
two of which mean off, therefore reduces here to plain membership.

**Deliberate divergences from otari-ai's ``OrganizationGuardrailKeyService``:**

- ``profile`` is unique per organization, where otari-ai keys on a
  ``nickname`` so one profile may be configured twice. This request path merges
  guardrails by profile and always has, so a second row of one profile could
  never run; refusing it at the write beats losing it at admission.
- No ``key_source``. Platform-managed and platform-generated guardrail sources
  are commercial depth (otari-ai#1699); bring-your-own is the whole of the
  open-core shape, so the credential column is either set or it is not.
- An ``enabled`` flag on the row, which otari-ai's model has no equivalent of:
  an organization can stop a guardrail without losing the credential and the
  workspace list it took to set up.
- ``extra_kwargs_for_creation`` is dropped. This repository's guardrails service
  builds its guardrails at boot from the operator's own YAML, so creation kwargs
  are not ours to send; ``validate_kwargs`` is what ``POST /validate`` accepts.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast, get_args

from fastapi import BackgroundTasks
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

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
from gateway.services.guardrails import GuardrailsNotReachableError, require_base_url, run_input_guardrails
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    decrypt_mapping,
    decrypt_secret,
    encrypt_mapping,
    encrypt_secret,
    readable_mapping,
)
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.url_safety import UnsafeURLError, validate_mcp_url

# What one organization may mandate. Every guardrail in scope for a workspace is
# one more call the request waits on before the provider is reached, and
# `run_input_guardrails` awaits them one after another, so the number is a
# fan-out bound and *not* the latency bound an earlier comment here claimed:
# entries that fail open (monitor, or block with `on_unavailable="monitor"`)
# each spend their whole deadline before the next one starts. A fail-closed
# entry raises on the first failure, so the bad case needs a scope full of
# observing entries pointed at something unreachable.
#
# How long that deadline is depends on the shape of the row, which is why no
# single number belongs in the sentence above. A remote entry gets the
# guardrails service's 30 seconds. A definition this gateway builds and runs
# itself gets the runner's 10, and spends them holding one of
# `guardrail_thread_pool_size` threads, a second bound that is across the
# worker rather than within one request.
#
# Chosen to sit near the 8 a single request may carry in its own `guardrails`
# field, since that is the fan-out this path was already built to absorb. The
# real fix for the worst case is one admission deadline across the whole set,
# which would change the shared execution path rather than this plane, so it is
# deliberately not in otari#654.
MAX_GUARDRAILS_PER_ORGANIZATION = 10

# The scope list is written whole on every create and update, so without a bound
# it is the one way to put an unbounded value in this surface's request body.
# Well above any plausible organization; a larger one uses
# ``applies_to_all_workspaces``, which is what it is for.
MAX_SCOPED_WORKSPACES = 500

_MAX_LIST_LIMIT = 1000

# A test is one request's worth of text, as a definition's test is.
_MAX_TEST_TEXT = 10_000

# Sentinel for "this PATCH did not mention the field", which is not the same as
# "this PATCH cleared it": see `OrganizationGuardrailUpdate`.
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

    # A body that would actually be accepted, which the derived one is not: the
    # generator fills every string with "string", and this schema refuses that
    # for `url` (`CreateSearchToolRequest` carries one for the same reason).
    # Generated samples reach a reader through the OpenAPI spec, so an example
    # that fails validation teaches the wrong shape.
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

    @model_validator(mode="after")
    def _reject_redundant_scope(self) -> OrganizationGuardrailCreate:
        """Refuse a workspace list alongside ``applies_to_all_workspaces``.

        The two say different things about the same guardrail, and the flag
        wins at resolve time, so accepting both would store a list that never
        decides anything while reading as though it does.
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

    # Same reason as the create body above: a credential requires an https
    # endpoint, so the derived `"url": "string"` sample would be refused.
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "mode": "monitor",
                "url": "https://guardrails.internal.example",
                "credential": "sk-guardrails-...",
            }
        }
    )

    # ``SkipJsonSchema[None]`` on the fields backing NOT NULL columns: ``None``
    # is this schema's "not sent" marker and the validator below refuses it as a
    # value, so the published schema must not advertise ``null`` as accepted.
    # Without it the OpenAPI spec and the generated TypeScript client tell a
    # client that ``{"profile": null}`` is valid and the server answers 422.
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

    @model_validator(mode="after")
    def _reject_explicit_nulls(self) -> OrganizationGuardrailUpdate:
        """Refuse an explicit ``null`` for a column that cannot hold one.

        Caught here rather than at the flush, for the reason
        `WorkspaceMcpServerUpdate` catches it: a ``NOT NULL`` violation arrives
        as the same ``IntegrityError`` the unique index raises, and the service
        would report a profile collision that never happened.
        """
        nulled = [
            field
            for field in ("profile", "mode", "on", "on_unavailable", "enabled", "applies_to_all_workspaces")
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
    # Returned in clear, which is what makes an explicit null on the update
    # schema a clear rather than the "leave it alone" the fields above it mean.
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
    # Empty for an entry that applies to every workspace, where the scope rows
    # are not consulted at all: reporting a list there would invite a client to
    # edit one that decides nothing.
    workspace_ids: list[uuid.UUID]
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
        """``validate_kwargs`` is passed in decrypted, because the row holds it sealed."""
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
    """One organization guardrail as the request path reads it.

    A value type rather than the ORM row, for the reason
    `ResolvedCodeExecutionPolicy` is one: the admission check must not lazily
    touch the session after the request has moved on, and nothing ORM-identified
    should ride into a streaming response that outlives the handler.

    The credential is carried beside the config rather than on it because
    :class:`GuardrailConfig` is a *request body* model, whose ``credential`` is
    the caller's own. Keeping a stored secret off it means no merge can leave
    one on an entry whose URL the caller chose.

    ``definition_id`` is set when this organization runs the guardrail itself,
    and it is the whole of what the request path needs: the runner holds the
    built guardrail under that id, so nothing here reads the definition row or
    decrypts anything it stores. An entry that names one carries no ``url`` and
    no credential, which the write path enforces.
    """

    config: GuardrailConfig
    credential: str | None
    definition_id: uuid.UUID | None


async def resolve_organization_guardrails(
    db: AsyncSession,
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> list[ResolvedOrganizationGuardrail]:
    """The organization's guardrails that are in effect for one workspace.

    One indexed read, on every request that reaches a completion endpoint,
    which is inherent rather than incidental: a mandate nobody
    looked for is not a mandate. It is deliberately not cached and not overlaid
    onto the config object, per the seam #678 settled: an organization that turns
    a guardrail on expects the next request to run it, not the next process.

    No authorization check, and none is missing: both ids come off the key that
    authenticated the request (`services/workspace_scope.py`), never off a
    header.

    Ordered by profile so a request's guardrails run in a stable order and a
    test can assert one.

    Raises `secret_box.SecretDecryptionError` when a stored credential will not
    decrypt. Running the check unauthenticated instead would send the request to
    an endpoint the organization configured a credential for and take whatever
    it said, which for a ``block`` guardrail is an enforcement decision made on
    a call that was never authorized.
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
    """Narrow a stored ``on``, keeping the directions it names and falling back to the default.

    Its writers are the request schemas, so anything else is a row written
    around them, and the input is what every mandate read before ``on`` existed.
    """
    known = get_args(GuardrailDirection)
    directions = [d for d in value if d in known] if isinstance(value, list) else []
    return cast("list[GuardrailDirection]", directions) or list(DEFAULT_DIRECTIONS)


def _stored_mode(value: str) -> Literal["block", "monitor"]:
    """Narrow a stored mode string, resolving anything unexpected to ``block``.

    The column is a plain string and the two request schemas, whose fields are
    already ``Literal["block", "monitor"]``, are its only writers, so this is
    unreachable through the API. It resolves to the enforcing side rather than
    the observing one because the alternative is a guardrail that silently stops
    enforcing when something writes around those schemas, which is the failure
    a security control must not have.
    """
    return "monitor" if value == "monitor" else "block"


def _require_url_for_credential(url: str | None, has_credential: bool) -> None:
    """Refuse a credential on an entry that names no endpoint of its own.

    The entry would then be sent to the deployment's ``guardrails_url``, which
    may be plain ``http``, so the bearer could cross the wire in clear. Naming the endpoint is what routes
    it through :func:`_validate_url`, whose ``has_authorization_token`` arm
    refuses ``http`` outright; requiring one here is what makes the field's
    "sent over https" contract true rather than conditional on how the operator
    happened to configure a setting this row cannot see.

    The cost is that an operator wanting to authenticate to the deployment's own
    guardrails service has to name it here as well. That is a URL they already
    have, and it has to be https either way, so nothing reachable is lost.
    """
    if has_credential and url is None:
        raise OrganizationGuardrailCredentialNeedsUrlError()


def _require_single_backend(url: str | None, has_credential: bool, definition_id: uuid.UUID | None) -> None:
    """Refuse a mandate that names both a guardrails service and a definition.

    Both unset stays the ordinary row, the one falling back to the deployment's
    ``guardrails_url``, which is why ``ck_organization_guardrails_single_backend``
    is not an XOR either.

    The credential arm has no counterpart in that constraint, and is the reason
    this is checked before :func:`_require_url_for_credential` rather than after:
    a credential sent beside a definition would otherwise be answered "a
    credential needs a url", sending the caller to add the very field that makes
    the contradiction explicit.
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
    """Refuse arguments a mandate would send the operator's guardrails service beyond what it admits.

    Only a mandate with no definition, and no ``url`` or one naming that service (`reaches_service`),
    goes there, and `tenant_arguments` says what it admits. Arguments that cannot be read are not
    checked: nothing can send them either.
    """
    if definition_id is not None or not arguments or not deployment_url:
        return
    if not reaches_service(url, deployment_url):
        return
    refused = refused_arguments(arguments, await tenant_arguments(deployment_url, profile))
    if refused:
        raise OrganizationGuardrailArgumentsNotDeclaredError(profile, refused)


def _keeps_stored_arguments(stored: dict[str, Any] | None, request: OrganizationGuardrailUpdate) -> bool:
    """Whether an edit leaves a readable stored secret argument in place that its caller did not enter.

    Arguments that cannot be read are not counted: an edit that moves the check drops them instead
    (`update_guardrail`), since a key that opened them again would send them to the new destination.
    """
    if stored is None:
        return False
    sent = "validate_kwargs" in request.model_fields_set
    return stored_secrets_survive(stored, request.validate_kwargs, sent=sent)


def _changes_beside_secrets(stored: dict[str, Any] | None, submitted: dict[str, Any] | None) -> bool:
    """Whether submitted arguments change what a restored secret rides with, as `changes_beside_secrets` reads it.

    A guardrails service may let any text among the arguments decide where the secret goes: an
    ``api_base``, a host written without a scheme, the provider in a ``model_id``. Compared once the
    masks are put back, so only a mask sent where a value is stored counts as no change: what sits
    under a secret-shaped name can be a destination too (a ``token_url``, an address nested in a
    ``credentials`` object). Nothing read back is a change.
    """
    if stored is None:
        return True
    return changes_beside_secrets(stored, restore_redacted_values(submitted, stored) or {})


async def _validate_url(url: str, *, has_credential: bool) -> None:
    """Run the same SSRF/TLS check a request-body guardrail URL faces, at write time.

    Checked here as well as on the request path
    (`services.guardrails.run_input_guardrails` validates every entry's URL)
    rather than instead of it: this catches an operator's mistake at the moment
    they make it, and the request-path check is what still holds when DNS moves
    under a URL that was safe when it was stored.
    """
    try:
        require_base_url(url)
        await validate_mcp_url(url, has_authorization_token=has_credential)
    except UnsafeURLError as exc:
        raise OrganizationGuardrailUnsafeUrlError(str(exc)) from exc


def _encrypted_kwargs(validate_kwargs: dict[str, Any] | None) -> str | None:
    """Encrypt a mandate's per-check arguments for storage. Nothing to store stays None."""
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
    """CRUD for the caller's organization's guardrails. Writes are management-gated."""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.organizations = OrganizationService(db, membership_listener=None)

    async def _manageable_organization_id(self, user: User) -> uuid.UUID:
        """The caller's organization, having checked they may manage its guardrails.

        One gate for reads and writes alike, unlike
        `organization_pricing_service` next door, which opens its list to any
        member. A row here names an external endpoint this gateway connects to
        and says which of them carry a credential, which is
        `workspace_mcp_server_service`'s reason for gating its list too. Rates
        are not a secret from the people billed at them; an organization's
        guardrail topology is not something every member needs.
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
        """Refuse a mandate naming a definition this organization does not hold.

        Not the isolation control: ``fk_organization_guardrails_definition``
        carries ``organization_id`` into the reference, so another
        organization's definition is unreachable whatever this checks. This is
        the *answer*. A foreign key violation arrives as the same
        ``IntegrityError`` the profile index raises, and the write path reports
        one of those as a profile collision, so without this a caller who
        mistyped an id is told something false about a field they got right.

        A definition in another organization reads as not found, as everywhere
        else, so this is not an existence oracle across tenants.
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
        """The scoped workspace ids for a page of guardrails, in one query.

        One read for the whole page rather than one per row: the list endpoint
        would otherwise be an N+1 over a table an organization edits by hand.
        """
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
        """Refuse the whole write if a scope entry names a workspace elsewhere.

        Checked before anything is written, so a foreign or unknown workspace id
        fails the request rather than silently dropping that one from the scope
        and leaving a guardrail narrower than the operator believes.
        A workspace in another organization is reported as not found, like
        everywhere else, so this is not an existence oracle across tenants.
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
        """Set the guardrail's scope to exactly ``workspace_ids``."""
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
        """One page of the organization's guardrails, and the total."""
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
        """Mandate a guardrail, encrypting its credential before it is stored.

        ``deployment_url`` is the operator's guardrails service, which a mandate with no ``url`` of
        its own is sent to and whose catalog holds what it may send there.

        With ``growth``, the guardrail is reported as ``GUARDRAIL_CREATED``, and
        the organization's first as ``FIRST_GUARDRAIL_CONFIGURED`` for ``user``
        too, derived as the first key is: a read of current state, so deleting
        every guardrail re-arms it.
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
            # Nothing stored to restore from, so this keeps whatever was sent:
            # a ``***`` on a create is a literal the caller typed. Written as
            # the restore anyway, so the column's rule is visible at both writes
            # rather than only at the one where it has an effect.
            encrypted_validate_kwargs=_encrypted_kwargs(restore_redacted_values(request.validate_kwargs, None)),
            enabled=request.enabled,
            applies_to_all_workspaces=request.applies_to_all_workspaces,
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
        """Apply the fields this request set, leaving the rest as they were.

        ``deployment_url`` is as for `create_guardrail`.
        """
        organization_id = await self._manageable_organization_id(user)
        guardrail = await self._get_or_404(organization_id, guardrail_id)
        # Locked and read again: an edit that moved the endpoint meanwhile must be what this one decides
        # against, or a secret restored from the old row would land on the new endpoint.
        await self.db.refresh(guardrail, with_for_update=True)

        fields = request.model_fields_set
        # Resolved before anything is written, because the URL check and the
        # credential together decide whether an http endpoint is admissible: a
        # request that adds a credential to a stored http URL must be refused
        # even though it never mentioned the URL.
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
        # Read through `model_fields_set` rather than against None, because
        # here a sent null is the clear: see this request model's docstring.
        new_definition_id: Any = request.definition_id if "definition_id" in fields else _UNSET
        effective_definition_id = new_definition_id if new_definition_id is not _UNSET else guardrail.definition_id
        # Checked against the *pair* rather than either half, so the two ways in
        # are both closed: adding a credential to an entry that has no endpoint,
        # and clearing the endpoint from one that keeps its credential. Same for
        # the backends: a request naming one of them is refused against the one
        # already stored, which the request alone cannot see.
        _require_single_backend(effective_url, effective_has_credential, effective_definition_id)
        _require_url_for_credential(effective_url, effective_has_credential)
        # The credential and the secret arguments were entered for where the check went, and nobody is
        # shown them, so a move does not carry them along: the edit enters them again or clears them.
        # Nor does a secret argument stay through a change of the profile or of the arguments beside it,
        # any of which a guardrails service may let decide where it goes. Refused before the new host
        # is looked up.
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
        # Arguments nobody can read now were entered for where the check went, and a key that opened them
        # again would send them wherever it goes by then. Dropping them would lose them for good on a
        # replica whose secret key is wrong or unset, and an edit never overwrites ciphertext it cannot
        # read, so a move or a rename waits until they can be read.
        if (moves or reprofiles) and stored_arguments is None and guardrail.encrypted_validate_kwargs is not None:
            logger.warning("Organization guardrail edit refused reason=arguments_unreadable id=%s", guardrail.id)
            raise OrganizationGuardrailArgumentsUnreadableError
        if effective_url is not None:
            await _validate_url(effective_url, has_credential=effective_has_credential)
        if new_definition_id is not _UNSET and new_definition_id is not None:
            await self._require_definition_in_organization(organization_id, new_definition_id)
        # Checked when the edit sends arguments, renames the profile, or brings the entry to the
        # operator's service; an edit of anything else (pausing it in an outage, say) is let through.
        reaches_the_service = bool(deployment_url) and (
            effective_definition_id is None
            and reaches_service(effective_url, deployment_url or "")
            and not (guardrail.definition_id is None and reaches_service(guardrail.url, deployment_url or ""))
        )
        renames = request.profile is not None and request.profile != guardrail.profile
        if "validate_kwargs" in fields or renames or reaches_the_service:
            await _require_declared_arguments(
                request.profile if request.profile is not None else guardrail.profile,
                effective_url,
                effective_definition_id,
                request.validate_kwargs
                if "validate_kwargs" in fields
                else readable_mapping(guardrail.encrypted_validate_kwargs),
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
            # Cleared rather than left inert. The resolver ignores these rows
            # while the flag is set, so keeping them would change nothing today
            # and reinstate a workspace set nobody had looked at the moment
            # somebody switched the flag back off. Empty is the conservative
            # direction: the entry then runs nowhere until a workspace is chosen.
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
            # ``from_model`` masks a credential-shaped entry, so an editor
            # resubmitting the whole set sends ``***`` for the ones it was never
            # shown; those keep their stored value.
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

        # Flushed here rather than left to the commit, and *before* the scope is
        # rewritten, for the reason `workspace_mcp_server_service.update_server`
        # flushes: `_replace_scope` issues a DELETE, and the autoflush that
        # statement triggers is what would emit this row's UPDATE. A profile
        # collision would then escape from inside that helper as a raw
        # `IntegrityError`, with the session left unrolled-back, instead of the
        # conflict the caller is owed. Read the profile off the row first: the
        # rollback expires every instance in the session, so reading
        # `guardrail.profile` afterwards would be a lazy load in a place that
        # cannot await one.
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
        """Post some text to the service a mandate names and return its verdict.

        The endpoint, credential and safety check a request would use, but run
        as ``block`` with ``on_unavailable="block"`` whatever is stored, so a
        failure is reported rather than recorded as inconclusive. An answer with
        no verdict comes back as it is. Works on a paused mandate too: pausing
        stops it running, not being checked.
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
        # Ends the read, so no transaction idles over a call of up to 30 seconds.
        await self.db.rollback()
        # After the read has ended, since the catalog may be fetched from the service.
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
        """Drop the guardrail and its scope rows, which cascade with it."""
        organization_id = await self._manageable_organization_id(user)
        guardrail = await self._get_or_404(organization_id, guardrail_id)
        await self.db.delete(guardrail)
        await self._commit()

    async def _commit(self) -> None:
        """Commit, rolling back before any failure escapes.

        Required rather than tidy: SQLAlchemy leaves a session with a failed
        flush unusable, so a caller that skips the rollback gets
        ``PendingRollbackError`` from the next statement instead of the error
        that actually happened. Everything is re-raised after the
        rollback, ``IntegrityError`` included, which is what the unique-profile
        handling above catches.
        """
        try:
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise


def _blank_to_none(value: str | None) -> str | None:
    """Treat a whitespace-only value as absent.

    A cleared text input arrives as ``""``, which is how this surface's
    three-state fields say "clear it"; storing the empty string instead would
    read as configured while carrying nothing.
    """
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
