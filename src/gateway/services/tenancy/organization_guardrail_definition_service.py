"""An organization's own definitions of the guardrails this gateway runs itself.

The mandate next door (`organization_guardrail_service`) says *where* a check
runs and how hard it bites. A definition says *what* the check is: which of the
guardrails `services/guardrail_catalog` lists to construct, and the arguments to
construct it with. So an organization can define a check rather than only name a
profile some service already serves, and it does that the way it adds a provider
key: pick from a catalog, fill typed fields, paste the vendor credential.

**This module only writes the rows.** Building each one into a vendor client is
the runner's job (`organization_guardrail_runner`), and running one is
`services/guardrails`'. What lands here is the store and its rules.

**A write commits first and builds afterwards, never the other way round.** The
row is the truth and the runner holds a copy of it, so a vendor that will not
answer must not roll back a definition the form already accepted. What the build
did is reported on the response instead.

**It reports the build anyway, and does not import the runner to do it.** A read
of a definition answers two questions at once, what was saved and whether it is
running, and the second belongs to the runner. The runner already imports this
module, for the one function that undoes the secret split, so importing it back
would close a cycle. The composition root passes the two functions in instead
(`api/deps/`), which is also what lets a test say what a worker holds without
one.

**Almost every rule is read off the catalog.** A list of guardrails, arguments
or credentials written in this module could only ever drift from the picker it
exists to accept, and the drift would surface as a row the form offered and
nothing can build. So `builtin_guardrail_spec` is the single derivation, and the
two rules it cannot give say at their own sites why: whose credentials a Bedrock
row would spend (`_refuse_bedrock_without_keys`), and which stored values are
addresses this gateway would dial (`_dialable_urls`, which reads the value
because upstream types every URL as a plain string).

**Secrets are split by the catalog's ``secret`` flag**, not by the shape of a
name: the plain values go to ``create_kwargs`` and every secret into one
encrypted map. The guardrails disagree about how many credentials they need
(Bedrock three, watsonx two, most one, some none), so a column each would chase
every guardrail upstream adds. ``create_kwargs`` comes back in clear on purpose,
the secrets having already been taken out of it by flag, and the form has to
round-trip an endpoint and a project id.

**This service holds no session.** Its queries are the repository's, its commits
are the Unit of Work's blocks, and the one thing it reaches for by session is
the role gate, which it receives already built. `OrganizationService` is still
in the old shape, and that seam is where it shows.
"""

from __future__ import annotations

import ipaddress
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterator
from datetime import datetime
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import urlsplit

from any_guardrail.base import GuardrailName
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.json_schema import SkipJsonSchema

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.guardrails_exceptions import (
    OrganizationGuardrailDefinitionAlreadyExistsError,
    OrganizationGuardrailDefinitionArgumentsError,
    OrganizationGuardrailDefinitionCheckFailedError,
    OrganizationGuardrailDefinitionCredentialRequiredError,
    OrganizationGuardrailDefinitionInUseError,
    OrganizationGuardrailDefinitionLimitReachedError,
    OrganizationGuardrailDefinitionNotFoundError,
    OrganizationGuardrailDefinitionNotRunningError,
    OrganizationGuardrailDefinitionUnsafeUrlError,
    OrganizationGuardrailNotBuildableError,
    OrganizationGuardrailNotDefinableError,
)
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.log_config import logger
from gateway.models.guardrails import OrganizationGuardrailDefinition
from gateway.models.secret_fields import REDACTED_VALUE, changes_beside_secrets, restore_redacted_values
from gateway.models.tenancy import User
from gateway.repositories.tenancy import OrganizationGuardrailDefinitionRepository
from gateway.services.guardrail_catalog import (
    BuiltInGuardrailSpec,
    builtin_guardrail_spec,
    definable_by_an_organization,
)
from gateway.services.guardrails import GuardrailsNotReachableError
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
)
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.url_safety import (
    UnresolvableHostError,
    UnsafeURLError,
    validate_mcp_url,
    validate_public_https_url_shape,
)

# What one organization may define. A different bound from
# `MAX_GUARDRAILS_PER_ORGANIZATION` next door and bounding something else: that
# one counts sequential calls a request waits on, while each enabled definition
# here becomes a built vendor client held in memory by every worker. An
# organization can mandate the same definition under several profiles, so
# neither number constrains the other.
#
# Ten to start, and check-then-act like its neighbor. #1411 covers both.
MAX_DEFINITIONS_PER_ORGANIZATION = 10

_MAX_LIST_LIMIT = 1000

# The one rule below that the catalog cannot give us. Bedrock marks both AWS
# keys optional because boto3 has somewhere else to look: with neither supplied
# it falls back to the host's instance role, which belongs to the operator, so an
# organization's definition would quietly run on the deployment's own AWS
# identity. Upstream cannot mark them required without refusing every caller who
# means that fallback, and the catalog states what upstream declares, so the rule
# lives at the store that has an opinion about whose credentials are being spent.
_BEDROCK_KEY_PAIR = ("aws_access_key_id", "aws_secret_access_key")

# The hosts each guardrail whose vendor library dials its own connection may be
# pointed at. Those libraries follow redirects to any host and scheme
# (``requests.post``, azure-core's redirect policy) and give Otari no client to
# pin, so an address of a tenant's own, public when saved, could answer with a
# redirect to the metadata service or to this host. On the vendor's own domain,
# neither a redirect nor a re-pointed name is a tenant's to make. An entry is an
# exact host, or a suffix starting with a dot for a vendor that documents a
# subdomain per resource.
_VENDOR_HOSTS: dict[str, frozenset[str]] = {
    # any-guardrail 0.7.7 sets no default endpoint and Alinia publishes no API
    # host (the vendor site, alinia.ai, and Mozilla AI's integration post use a
    # placeholder), so no address a definition names can be checked against one.
    GuardrailName.ALINIA.value: frozenset(),
    # any-guardrail 0.7.7 default ``https://api.lakera.ai/v2/guard``; the regional
    # hosts are from Lakera's API reference,
    # https://docs.lakera.ai/api-reference/lakera-api/guard/screen-content
    GuardrailName.LAKERA_GUARD.value: frozenset(
        {"api.lakera.ai", "eu.api.lakera.ai", "us.api.lakera.ai", "ap-southeast-1.api.lakera.ai"}
    ),
    # any-guardrail 0.7.7 default ``https://api.patronus.ai/v1/evaluate``.
    GuardrailName.PATRONUS.value: frozenset({"api.patronus.ai"}),
    # azure-ai-contentsafety 1.0.0 (``ContentSafetyClient``'s ``endpoint``):
    # ``https://<resource-name>.cognitiveservices.azure.com``. Prompt Shields calls
    # the same Content Safety resource.
    GuardrailName.AZURE_CONTENT_SAFETY.value: frozenset({".cognitiveservices.azure.com"}),
    GuardrailName.AZURE_PROMPT_SHIELDS.value: frozenset({".cognitiveservices.azure.com"}),
}

# The characters a host in a guardrail definition may hold, once IDNA-encoded.
# The unpinned vendor libraries parse a URL with requests and urllib3, which read
# a host differently from ``urlsplit`` around a backslash, userinfo or an escape
# (``https://evil.example\x.cognitiveservices.azure.com``), so a host that is
# not plainly letters, digits, dots and hyphens is refused rather than parsed twice.
_HOST_CHARACTERS = re.compile(r"[a-z0-9.-]+")

# What makes a stored value an address rather than a word. Seven of the eight
# definable guardrails take one, under three spellings already (`endpoint`,
# `base_url`, `url`), so a list of argument names here would go stale the next
# time upstream invents a fourth, and it could be wrong in both directions. A
# value carrying a scheme can only ever be too generous, and too generous means
# one string checked that nobody would have dialed.
_SCHEME_MARKER = "://"


class OrganizationGuardrailDefinitionCreate(BaseModel):
    """Request body for defining a guardrail Otari will build and call itself.

    ``create_kwargs`` carries both halves of the form: the plain arguments and
    the vendor credentials. Which is which is the catalog's answer, not this
    schema's, so a credential lands in the encrypted map whatever it is called
    and a caller cannot move one into the plain column by naming it oddly.

    Per-call arguments are not offered. This row says what a guardrail is built
    with; what travels with each check is the mandate's ``validate_kwargs``.
    """

    # A body the server would actually accept, which the derived one is not: the
    # generator fills every string with "string", and ``guardrail_name`` has to
    # name a guardrail the catalog lists. A sample that fails validation teaches
    # the wrong shape, and it reaches a reader through the OpenAPI spec
    # (`OrganizationGuardrailCreate` carries one for the same reason).
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "prod-lakera",
                "guardrail_name": "lakera_guard",
                "create_kwargs": {"api_key": "lakera-...", "endpoint": "https://api.lakera.ai"},
                "enabled": True,
            }
        }
    )

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] = Field(
        description="The organization's own label for this definition, unique within the organization",
    )
    guardrail_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] = Field(
        description="The any-guardrail class to build, as the built-in guardrail catalog names it",
    )
    create_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Constructor arguments for the guardrail. Every argument the catalog marks secret is "
            "encrypted at rest and never returned; the rest are stored and returned as sent"
        ),
    )
    enabled: bool = Field(default=True, description="False stops the guardrail everywhere it is mandated")


class OrganizationGuardrailDefinitionUpdate(BaseModel):
    """Partial update. Only the fields the caller sets are applied.

    ``create_kwargs`` replaces the arguments whole when sent, and an argument the
    catalog marks secret keeps its stored value where the caller echoes back the
    ``***`` a read gave them. Omitting it leaves both columns untouched *and
    reads neither*, which is what lets an admin on a deployment whose
    ``OTARI_SECRET_KEY`` has moved still flip ``enabled`` and repair the row by
    typing the credential again.

    Changing ``guardrail_name`` without sending ``create_kwargs`` re-splits the
    stored arguments under the new class, because the plain/secret split is the
    old class's answer and would otherwise go stale.

    A stored credential is kept through ``***`` only while ``guardrail_name``
    and every argument that is not a credential, but a top-level number or
    switch, stay as they were: an edit that changes any of them and sends
    ``***`` is refused, so the credentials are typed again.
    """

    # Same reason as the create body: the derived `"guardrail_name": "string"`
    # sample would be refused.
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "create_kwargs": {"api_key": "***", "endpoint": "https://eu.api.lakera.ai"},
                "enabled": False,
            }
        }
    )

    # ``SkipJsonSchema[None]`` on the fields backing NOT NULL columns, as
    # `OrganizationGuardrailUpdate` explains: ``None`` is this schema's "not
    # sent" marker and the validator below refuses it as a value, so the
    # published schema must not advertise ``null`` as accepted.
    name: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | SkipJsonSchema[None]
    ) = None
    guardrail_name: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | SkipJsonSchema[None]
    ) = None
    create_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replaces the constructor arguments whole. An argument sent as *** keeps the value "
            "stored under that name; a secret left out is cleared. Omit the field to leave the "
            "stored arguments alone, and {} to clear them"
        ),
    )
    enabled: bool | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _reject_explicit_nulls(self) -> OrganizationGuardrailDefinitionUpdate:
        """Refuse an explicit ``null`` for a column that cannot hold one.

        Caught here for the reason `OrganizationGuardrailUpdate` catches it: a
        ``NOT NULL`` violation arrives as the same ``IntegrityError`` the unique
        index raises, so the service would report a name collision that never
        happened.
        """
        nulled = [
            field
            for field in ("name", "guardrail_name", "enabled")
            if field in self.model_fields_set and getattr(self, field) is None
        ]
        if nulled:
            raise ValueError(f"{', '.join(nulled)} cannot be null; omit the field to leave it unchanged")
        return self


# What a worker holds for one version of one definition. The first three are the
# runner's to answer; `disabled` is this module's, because a definition that is
# switched off is never handed to the runner at all.
GuardrailBuildState = Literal["built", "failed", "pending", "disabled"]

# What the store needs from whatever builds these rows, passed in rather than
# imported: see the module docstring. Typed to the runner's three answers, so a
# fourth one added there has to be accounted for here rather than narrowed away.
BuildStateOf = Callable[[uuid.UUID, uuid.UUID, datetime], Literal["built", "failed", "pending"]]
# Why this worker refused to build a definition's current version under one of this store's rules, or None.
BuildRefusalOf = Callable[[uuid.UUID, uuid.UUID, datetime], str | None]
RebuildDefinition = Callable[[UnitOfWork, uuid.UUID, uuid.UUID], Awaitable[Literal["built", "failed", "pending"]]]


class _Verdict(Protocol):
    # Read-only, because the runner's own verdict is a frozen dataclass.
    @property
    def valid(self) -> bool: ...
    @property
    def explanation(self) -> str | None: ...
    @property
    def score(self) -> float | None: ...


class _BuiltGuardrail(Protocol):
    async def check(self, prompt: str, **validate_kwargs: Any) -> _Verdict: ...


# The guardrail this worker holds built for a definition, or None. Passed in for
# the reason the two above are.
HandleOf = Callable[[uuid.UUID, uuid.UUID], _BuiltGuardrail | None]

# A test is one request's worth of text, not a document.
_MAX_TEST_TEXT = 10_000


class OrganizationGuardrailDefinitionPublic(BaseModel):
    """The API-facing shape. Carries the names of the stored secrets and none of their values."""

    id: uuid.UUID
    organization_id: uuid.UUID
    name: str
    guardrail_name: str
    create_kwargs: dict[str, Any] = Field(
        description=(
            "The constructor arguments the catalog does not mark secret, as they were stored. "
            "Returned in clear: the secrets were taken out of this map by flag, and a form has to "
            "round-trip an endpoint or a project id"
        ),
    )
    create_secrets: dict[str, str] = Field(
        description=(
            "The secret constructor arguments this definition holds, each as ***. Sending one back "
            "unchanged keeps the stored value; sending a new one rotates it, and leaving one out "
            "clears it"
        ),
    )
    secrets_decryptable: bool = Field(
        description=(
            "False when the stored secrets cannot be read with the current OTARI_SECRET_KEY, in "
            "which case create_secrets is empty and the definition needs its credentials sent again"
        ),
    )
    enabled: bool
    build_state: GuardrailBuildState = Field(
        description=(
            "Whether the worker that answered this request holds a guardrail built from this "
            "version of the definition. built means it does and the check runs; failed means "
            "that worker tried these exact arguments and could not build them, so every mandate "
            "pointing here is unevaluable; pending means it holds nothing for this version yet, "
            "which is the answer right after a write and on any worker that has not caught up "
            "within the refresh interval; disabled means the definition is switched off and "
            "nothing is built on purpose. It answers for one worker, so two reads can disagree "
            "while a write propagates. Why a build failed is not reported here: see build_refusal "
            "for a rule this definition breaks, and the gateway's log for anything else"
        ),
    )
    build_refusal: str | None = Field(
        default=None,
        description=(
            "When build_state is failed because the definition breaks one of the gateway's own rules "
            "(an address off the vendor's hosts or not public, or an endpoint without its own "
            "credential), which rule and which argument. Null otherwise, including when the vendor's "
            "library failed, whose reason stays in the gateway's log because it can repeat what was sent"
        ),
    )
    created_at: str
    updated_at: str

    @classmethod
    def from_model(
        cls,
        definition: OrganizationGuardrailDefinition,
        *,
        secret_names: list[str],
        secrets_decryptable: bool,
        build_state: GuardrailBuildState,
        build_refusal: str | None = None,
    ) -> OrganizationGuardrailDefinitionPublic:
        return cls(
            id=definition.id,
            organization_id=definition.organization_id,
            name=definition.name,
            guardrail_name=definition.guardrail_name,
            create_kwargs=dict(definition.create_kwargs),
            create_secrets=dict.fromkeys(secret_names, REDACTED_VALUE),
            secrets_decryptable=secrets_decryptable,
            enabled=definition.enabled,
            build_state=build_state,
            build_refusal=build_refusal if build_state == "failed" else None,
            created_at=definition.created_at.isoformat(),
            updated_at=definition.updated_at.isoformat(),
        )


class OrganizationGuardrailDefinitionsPublic(BaseModel):
    data: list[OrganizationGuardrailDefinitionPublic]
    count: int


class OrganizationGuardrailDefinitionTest(BaseModel):
    """Text to run one definition's guardrail over, as a request would."""

    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(min_length=1, max_length=_MAX_TEST_TEXT)] = Field(
        description="The input to check, as a request's user text would reach it"
    )
    validate_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-check arguments, as a mandate's validate_kwargs would hand them to this guardrail",
    )


class OrganizationGuardrailDefinitionTestResult(BaseModel):
    """The guardrail's own verdict on the text, in the fields a request's check reports."""

    valid: bool = Field(description="False when the guardrail flagged the text")
    explanation: str | None = Field(description="The vendor's reason, when it gives one")
    score: float | None = Field(description="The vendor's score, when it gives one")


def _names(values: list[str]) -> str:
    """Render parameter names for a refusal message, in a stable order."""
    return ", ".join(sorted(values))


def _definable_spec(guardrail_name: str) -> BuiltInGuardrailSpec:
    """The catalog row for a guardrail this organization may define, or a refusal.

    Three questions in order, because each has a different answer for the caller:
    what this gateway can construct, whose money a construction spends, and
    whether a stored row can say enough to construct it at all.
    """
    spec = builtin_guardrail_spec(guardrail_name)
    if spec is None:
        raise OrganizationGuardrailNotBuildableError(guardrail_name)
    if not definable_by_an_organization(guardrail_name):
        raise OrganizationGuardrailNotDefinableError(guardrail_name)
    _refuse_unconfigurable(spec)
    return spec


def _refuse_unconfigurable(spec: BuiltInGuardrailSpec) -> None:
    """Refuse a guardrail that no stored row could describe, whatever it supplied.

    Both arms are empty against the installed any-guardrail, which is the point:
    each closes a shape a future release could arrive in rather than describing
    one that is here. The requirement-group rule below takes the same posture,
    every group upstream declares today carrying environment variables of its
    own.

    A required constructor argument that cannot be written down has no field to
    arrive in. A required *per-call* argument has no column at all: this row says
    what a guardrail is built with, and the mandate is what carries arguments to
    each check, so a guardrail that cannot run without one is not a guardrail a
    definition alone describes. ``any_llm.policy`` is exactly that shape and is
    already refused a step earlier, for spending the deployment's own money.
    """
    unwritable = [
        parameter.name
        for parameter in spec.create_parameters
        if parameter.required and not parameter.env_var and not parameter.storable
    ]
    if unwritable:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' cannot be defined here: {_names(unwritable)} must be supplied and "
            "cannot be stored, being a live object rather than configuration"
        )
    per_call = [
        parameter.name for parameter in spec.validate_parameters if parameter.required and not parameter.env_var
    ]
    if per_call:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' cannot be defined here: {_names(per_call)} must be sent with every "
            "check, and a definition stores only what a guardrail is built with"
        )


def _storable_alternatives(spec: BuiltInGuardrailSpec, parameter_name: str) -> list[str]:
    """What a caller can supply in place of an argument that cannot be stored.

    Read off the catalog two ways rather than written out per guardrail. Where the
    refused argument belongs to requirement groups, those groups already name its
    alternatives: watsonx offers ``api_client`` as the substitute for ``api_key``,
    ``url`` and the project or space, so the storable members of its groups are
    the path that works. Where it belongs to no group, as Bedrock's
    ``boto3_session`` does, the guardrail's own storable secrets are that path,
    the session existing to carry exactly those credentials.
    """
    storable = {parameter.name for parameter in spec.create_parameters if parameter.storable}
    grouped = {
        member
        for group in spec.requirement_groups
        if parameter_name in group.parameters
        for member in group.parameters
        if member in storable
    }
    if grouped:
        return sorted(grouped)
    return sorted(parameter.name for parameter in spec.create_parameters if parameter.secret and parameter.storable)


def _validate_arguments(spec: BuiltInGuardrailSpec, arguments: dict[str, Any]) -> None:
    """Refuse build arguments the guardrail cannot be constructed from.

    Run *before* the split, and that order is load-bearing: an argument no spec
    declares carries no ``secret`` flag, so validating afterwards would have
    already dropped a credential under an unexpected name into the plain column.
    """
    declared = {parameter.name: parameter for parameter in spec.create_parameters}

    # No guardrail takes extra keyword arguments, so an unknown name would fail
    # at build time anyway. Refusing it here is what keeps an unrecognized name
    # from being stored in the first place.
    unknown = [name for name in arguments if name not in declared]
    if unknown:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' takes no build argument named {_names(unknown)}"
        )

    # Not covered by the check above, because a live-object parameter *is*
    # declared. Without this it reads as an ordinary secret, serializes into the
    # encrypted map, saves, and fails much later inside a vendor SDK.
    unstorable = sorted(name for name in arguments if not declared[name].storable)
    if unstorable:
        detail = "; ".join(
            f"{name} cannot be stored, being a live object rather than configuration: "
            f"supply {_names(_storable_alternatives(spec, name))} instead"
            for name in unstorable
        )
        raise OrganizationGuardrailDefinitionArgumentsError(f"'{spec.guardrail_name}': {detail}")

    # Only the ones no environment variable can supply. The carve-out is
    # load-bearing: `required` folds in upstream's effectively-required flag, so
    # `lakera_guard.api_key` reads required although `LAKERA_API_KEY` supplies
    # it, and demanding it would refuse a legitimate row.
    missing = [
        parameter.name
        for parameter in declared.values()
        if parameter.required and not parameter.env_var and parameter.storable and parameter.name not in arguments
    ]
    if missing:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' needs {_names(missing)}, which no environment variable supplies"
        )

    for group in spec.requirement_groups:
        # A group whose members an environment variable can satisfy is left
        # alone, for the same reason a required env-backed parameter is: whether
        # the variable is set belongs to the process that builds the guardrail,
        # not to this one.
        if group.env_vars:
            continue
        if not set(group.parameters) & set(arguments):
            raise OrganizationGuardrailDefinitionArgumentsError(f"'{spec.guardrail_name}': {group.description}")

    _refuse_bedrock_without_keys(spec, arguments)
    _refuse_mistyped_strings(spec, arguments)
    _refuse_ambiguous_addresses(arguments)
    _refuse_off_vendor_addresses(spec.guardrail_name, arguments)
    _refuse_operator_values(spec, arguments)


def _refuse_mistyped_strings(spec: BuiltInGuardrailSpec, arguments: dict[str, Any]) -> None:
    """Refuse a value the catalog types as a string that is not one.

    A credential is the reason: the vendors read ``api_key or os.getenv(...)``, so
    ``false``, ``0`` or ``[]`` would fall through to the operator's variable.
    """
    wrong = [
        parameter.name
        for parameter in spec.create_parameters
        if parameter.type == "string"
        and parameter.name in arguments
        and arguments[parameter.name] is not None
        and not isinstance(arguments[parameter.name], str)
    ]
    if wrong:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' takes {_names(wrong)} as text, and was sent something else"
        )


def _address_shape_problem(url: str) -> str | None:
    """Why ``url`` could be read as two different addresses, or ``None``. Reads the text only.

    Refuses whitespace, control characters, a backslash or user information
    anywhere, and a host that is neither an IP literal nor plain letters, digits,
    dots and hyphens once IDNA-encoded.
    """
    if "\\" in url or any(character.isspace() or ord(character) < 0x20 or ord(character) == 0x7F for character in url):
        return "it contains whitespace, a control character or a backslash"
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        return "it is not a valid URL"
    if "@" in parts.netloc:
        return f"host {host!r} is written with user information, which is not allowed here"
    if not host:
        return "it names no host"
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    try:
        encoded = host.encode("idna").decode("ascii")
    except UnicodeError:
        return f"host {host!r} is not a valid name"
    if not _HOST_CHARACTERS.fullmatch(encoded):
        return f"host {host!r} holds characters other than letters, digits, dots and hyphens"
    return None


def _refuse_ambiguous_addresses(arguments: dict[str, Any]) -> None:
    """Refuse an address in the arguments that HTTP libraries could read differently, before any host is compared."""
    for argument, url in _dialable_urls(arguments):
        problem = _address_shape_problem(url)
        if problem is not None:
            raise OrganizationGuardrailDefinitionUnsafeUrlError(argument, problem)


# Whether every organization's definition must carry its own credentials, set from
# ``organization_guardrails_need_own_credentials`` at startup (``require_own_credentials``).
_own_credentials_required = False


def require_own_credentials(required: bool) -> None:
    """Set whether an organization's guardrail definitions may leave a credential to the environment."""
    global _own_credentials_required
    _own_credentials_required = required


def _refuse_operator_values(spec: BuiltInGuardrailSpec, arguments: dict[str, Any]) -> None:
    """Refuse a definition that leaves a credential to the environment where that is not allowed.

    The guardrail would fill the gap from the operator's variable
    (``LAKERA_API_KEY``, ``OPENAI_API_KEY``, ``WATSONX_APIKEY``) and send it to
    whatever address the definition names, so one that names its own address
    always needs every secret an environment variable could supply, and every
    requirement group one could satisfy (watsonx's project or space). A
    deployment that turns on ``organization_guardrails_need_own_credentials``
    needs them of every definition, so no organization's checks run on the
    operator's accounts.
    """
    names_an_address = any(True for _ in _dialable_urls(arguments))
    if not names_an_address and not _own_credentials_required:
        return
    # Only text counts: a vendor reads ``api_key or os.getenv(...)``, so any falsy or blank value
    # would be replaced by the operator's.
    supplied = {name for name, value in arguments.items() if isinstance(value, str) and value.strip()}
    missing = [
        parameter.name
        for parameter in spec.create_parameters
        if parameter.secret and parameter.env_var and parameter.storable and parameter.name not in supplied
    ]
    missing.extend(
        " or ".join(sorted(member for member in group.parameters if member != "api_client"))
        for group in spec.requirement_groups
        if group.env_vars and not set(group.parameters) & supplied
    )
    if not missing:
        return
    if names_an_address:
        reason = "it names its own endpoint, and the environment's values are the operator's and would be sent there"
    else:
        reason = "the environment's values are the operator's, and an organization's checks do not run on them"
    raise OrganizationGuardrailDefinitionArgumentsError(
        f"'{spec.guardrail_name}' needs {_names(missing)} in the definition: {reason}"
    )


def _refuse_off_vendor_addresses(guardrail_name: str, arguments: dict[str, Any]) -> None:
    """Refuse an address, for a guardrail whose vendor library dials it unpinned, that is off the vendor's domain.

    See ``_VENDOR_HOSTS``. Guardrails not listed there are dialed through the
    pinned client, so their address is held to the public-address rule instead.
    """
    allowed = _VENDOR_HOSTS.get(guardrail_name)
    if allowed is None:
        return
    for argument, url in _dialable_urls(arguments):
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
        if host in allowed or any(entry.startswith(".") and host.endswith(entry) for entry in allowed):
            continue
        if not allowed:
            reason = f"'{guardrail_name}' publishes no API host this gateway can check, so it takes no endpoint here"
        else:
            reason = f"'{guardrail_name}' is reached only on its vendor's own hosts ({_names(sorted(allowed))})"
        raise OrganizationGuardrailDefinitionUnsafeUrlError(argument, reason)


async def stored_arguments_problem(guardrail_name: str, arguments: dict[str, Any]) -> str | None:
    """Why stored build arguments may not be built from now, or ``None``: the save-time rules, run again.

    A row written before a rule existed is held to it when its guardrail is
    built, so the runner refuses it rather than dialing what it names.

    Raises:
        UnresolvableHostError: an address's host did not resolve, which says
            nothing lasting about the row; the runner tries again later.
    """
    spec = builtin_guardrail_spec(guardrail_name)
    try:
        _refuse_ambiguous_addresses(arguments)
        if spec is not None:
            _refuse_mistyped_strings(spec, arguments)
        _refuse_off_vendor_addresses(guardrail_name, arguments)
        if spec is not None:
            _refuse_bedrock_without_keys(spec, arguments)
            _refuse_operator_values(spec, arguments)
        for argument, url in _dialable_urls(arguments):
            validate_public_https_url_shape(url, label=argument)
        for argument, url in _dialable_urls(arguments):
            await validate_mcp_url(url, has_authorization_token=True, label=argument)
    except UnresolvableHostError:
        raise
    except (OrganizationGuardrailDefinitionArgumentsError, OrganizationGuardrailDefinitionUnsafeUrlError) as exc:
        return str(exc)
    except UnsafeURLError as exc:
        return str(exc)
    return None


def _refuse_bedrock_without_keys(spec: BuiltInGuardrailSpec, arguments: dict[str, Any]) -> None:
    """Refuse a Bedrock definition that would run on the host's own AWS identity.

    See ``_BEDROCK_KEY_PAIR`` for why this one rule is written out. Both keys,
    not either: boto3 falls back to the instance role unless it has the pair.
    """
    if spec.guardrail_name != GuardrailName.BEDROCK_GUARDRAILS.value:
        return
    missing = [
        name
        for name in _BEDROCK_KEY_PAIR
        if not (isinstance(arguments.get(name), str) and str(arguments.get(name)).strip())
    ]
    if missing:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' needs {_names(list(_BEDROCK_KEY_PAIR))}; without both it would "
            "use the credentials of the host this gateway runs on"
        )


def _dialable_urls(value: Any, label: str = "") -> Iterator[tuple[str, str]]:
    """Every address under ``value``, each with the argument path it was found at.

    Walks into dicts and lists because ``create_kwargs`` is JSON and two real
    build arguments are containers (`alinia.detection_config` is a dict,
    `patronus.evaluators` a list), so a scan of the top level alone would walk
    past an address inside either. The path is what makes a refusal name the
    field a form has to fix.
    """
    if isinstance(value, str):
        if _SCHEME_MARKER in value:
            yield label, value
    elif isinstance(value, dict):
        for key, nested in value.items():
            yield from _dialable_urls(nested, f"{label}.{key}" if label else str(key))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _dialable_urls(nested, f"{label}[{index}]")


async def _validate_argument_urls(arguments: dict[str, Any]) -> None:
    """Refuse a build argument naming an address this gateway must not dial.

    At the write and not per check, which is the opposite of the remote mandate
    next door (`organization_guardrail_service._validate_url` says why it does
    both): a later step builds a vendor client from these arguments and hands it
    the socket, so there is no per-request moment here to re-check in, and a DNS
    lookup per definition per request would buy nothing that owning the socket
    would let us act on.

    ``has_authorization_token=True`` always, which is what refuses plain
    ``http``: a definition holds the vendor's credential beside its endpoint,
    and nothing in the guardrail's schema says which secret pairs with which
    URL, so every address here is treated as one a credential travels to.
    """
    for argument, url in _dialable_urls(arguments):
        try:
            await validate_mcp_url(url, has_authorization_token=True, label="guardrail endpoint")
        except UnsafeURLError as exc:
            raise OrganizationGuardrailDefinitionUnsafeUrlError(argument, str(exc)) from exc


def _split_by_secret_flag(
    spec: BuiltInGuardrailSpec, arguments: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate the arguments into the plain column and the encrypted map.

    By the catalog's ``secret`` flag rather than by the shape of a name, which is
    what `models/secret_fields` has to fall back on for a free-form settings
    dict: here the guardrail's own schema says which argument is a credential, so
    a vendor key cannot reach the plain column by being named unusually.
    """
    secrets = {parameter.name for parameter in spec.create_parameters if parameter.secret}
    plain = {name: value for name, value in arguments.items() if name not in secrets}
    hidden = {name: value for name, value in arguments.items() if name in secrets}
    return plain, hidden


def _encrypted_secrets(secrets: dict[str, Any]) -> str | None:
    """One ciphertext for the whole map, or None when there is nothing to keep.

    ``sort_keys`` so reordering a form does not produce different ciphertext for
    the same credentials.
    """
    if not secrets:
        return None
    try:
        return encrypt_secret(json.dumps(secrets, sort_keys=True))
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("organization guardrail definitions") from None


def _stored_secrets(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    """The definition's decrypted secret arguments.

    Raises:
        SecretBoxUnavailableError: no ``OTARI_SECRET_KEY`` is configured.
        SecretDecryptionError: the key configured cannot read this ciphertext.
        json.JSONDecodeError: the plaintext is not the map this service wrote.
    """
    if not definition.encrypted_create_secrets:
        return {}
    decoded = json.loads(decrypt_secret(definition.encrypted_create_secrets))
    return dict(decoded)


def build_arguments(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    """Every argument `AnyGuardrail.create` would be handed for this definition.

    The split above keeps a credential out of the plain column; a build needs
    both halves back. Exactly one function undoes it, so the runner that
    constructs these guardrails decrypts through this rather than reaching for
    the ciphertext itself.

    Raises what the decryption raises, which the runner records as a build
    failure like any other: a row whose secrets the current key cannot read is
    a row this deployment cannot build.
    """
    return {**definition.create_kwargs, **_stored_secrets(definition)}


def _readable_secrets(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    """The decrypted secrets, translating an unreadable map into an answer a caller can act on.

    A rotated or lost ``OTARI_SECRET_KEY`` is the caller's problem to fix here and
    not a 500: they fix it by sending the credentials again, which the message
    says. A *missing* key is the deployment's problem, so it keeps its own 500.
    """
    try:
        return _stored_secrets(definition)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("organization guardrail definitions") from None
    except (SecretDecryptionError, json.JSONDecodeError) as exc:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"The stored secrets of '{definition.name}' cannot be read with the current OTARI_SECRET_KEY, "
            "so this change needs create_kwargs sent with the credentials in it"
        ) from exc


def _arguments_after(
    definition: OrganizationGuardrailDefinition,
    request: OrganizationGuardrailDefinitionUpdate,
    guardrail_name: str,
) -> dict[str, Any] | None:
    """The build arguments this request leaves the definition with, or None to keep both columns.

    Four cases, and which of them decrypts is the whole point:

    - Nothing sent and the same guardrail: keep both columns and read neither. An
      admin whose ``OTARI_SECRET_KEY`` has moved can still rename the row or turn
      it off.
    - Nothing sent and a new guardrail: the stored split is the old class's
      answer, so the stored arguments are decrypted, merged and re-split.
      Changing the class is the one edit that cannot leave them alone.
    - Sent with no ``***`` in it: taken as sent, and still no decryption. This is
      how a caller repairs a row whose secrets cannot be read.
    - Sent with a ``***``: the stored value under that name is kept, a new value
      rotates it, and a secret left out is cleared.
    """
    if request.create_kwargs is None:
        if guardrail_name == definition.guardrail_name:
            return None
        return {**definition.create_kwargs, **_readable_secrets(definition)}

    if not any(value == REDACTED_VALUE for value in request.create_kwargs.values()):
        return dict(request.create_kwargs)

    stored = {**definition.create_kwargs, **_readable_secrets(definition)}
    return restore_redacted_values(request.create_kwargs, stored) or {}


def _keeps_stored_secrets(
    definition: OrganizationGuardrailDefinition, request: OrganizationGuardrailDefinitionUpdate
) -> bool:
    """Whether the arguments an edit leaves keep a stored secret its caller did not send again.

    The two ways `_arguments_after` carries one: a ``***`` sent back, and a change of guardrail
    with nothing sent, which merges the stored secrets into the new class's arguments.
    """
    if definition.encrypted_create_secrets is None:
        return False
    if request.create_kwargs is None:
        return True
    return any(value == REDACTED_VALUE for value in request.create_kwargs.values())


def _public(
    definition: OrganizationGuardrailDefinition, *, build_state: GuardrailBuildState, build_refusal: str | None = None
) -> OrganizationGuardrailDefinitionPublic:
    """The read shape, reporting an unreadable secret map rather than failing the listing.

    The `routes/providers.py::_is_decryptable` posture: one row nobody can
    decrypt must not cost an organization the page that would let them fix it.
    """
    try:
        secrets = _stored_secrets(definition)
    except (SecretBoxUnavailableError, SecretDecryptionError, json.JSONDecodeError):
        return OrganizationGuardrailDefinitionPublic.from_model(
            definition,
            secret_names=[],
            secrets_decryptable=False,
            build_state=build_state,
            build_refusal=build_refusal,
        )
    return OrganizationGuardrailDefinitionPublic.from_model(
        definition,
        secret_names=sorted(secrets),
        secrets_decryptable=True,
        build_state=build_state,
        build_refusal=build_refusal,
    )


class OrganizationGuardrailDefinitionService:
    """CRUD for the caller's organization's guardrail definitions.

    Every method runs its database work in one Unit of Work block, so a write
    that refuses halfway leaves nothing behind.
    """

    def __init__(
        self,
        *,
        definitions: OrganizationGuardrailDefinitionRepository,
        organizations: OrganizationService,
        uow: UnitOfWork,
        build_state: BuildStateOf,
        build_refusal: BuildRefusalOf,
        rebuild: RebuildDefinition,
        handle: HandleOf,
    ) -> None:
        self._definitions = definitions
        self._organizations = organizations
        self._uow = uow
        self._build_state = build_state
        self._build_refusal = build_refusal
        self._rebuild = rebuild
        self._handle = handle

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        """Stage clearing the guardrail secrets these organizations hold, for the caller's transaction."""
        await self._definitions.forget_secrets(organization_ids, workspace_ids)

    async def _rebuilt(self, definition: OrganizationGuardrailDefinition) -> GuardrailBuildState:
        """Bring this worker in step with a row that just changed, and say what it holds.

        Called after the block that wrote the row, never inside it. The row is
        the truth and the runner is a copy of it, so a vendor that will not
        answer must not roll back a definition the form already accepted; the
        outcome is reported instead. That also keeps a vendor handshake out of
        an open transaction.

        A disabled row still goes through, because the point of the call is to
        drop what this worker held rather than to build anything.
        """
        state = await self._rebuild(self._uow, definition.organization_id, definition.id)
        return "disabled" if not definition.enabled else state

    def _state_of(self, definition: OrganizationGuardrailDefinition) -> GuardrailBuildState:
        """What to report about a row: the runner's answer, or that nobody asked it to build.

        A disabled definition is never handed to the runner, so the runner would
        say `pending` about it forever. `enabled` next to it already says why,
        but a page drawing one health marker should not have to read two fields
        to avoid promising a build that is not coming.
        """
        if not definition.enabled:
            return "disabled"
        return self._build_state(definition.organization_id, definition.id, definition.updated_at)

    def _refusal_of(self, definition: OrganizationGuardrailDefinition) -> str | None:
        """Which of this store's rules the runner refused the definition's current version under, if any."""
        return self._build_refusal(definition.organization_id, definition.id, definition.updated_at)

    async def _manageable_organization_id(self, user: User) -> uuid.UUID:
        """The caller's organization, having checked they may manage its guardrails.

        One gate for reads and writes alike, as the mandates next door have:
        these rows name the vendors an organization has accounts with and say
        which of those accounts have credentials stored here.
        """
        organization = await self._organizations.get_active_organization_for_user(user)
        await self._organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        return organization.id

    async def list_definitions(
        self,
        *,
        user: User,
        skip: int = 0,
        limit: int = 100,
    ) -> OrganizationGuardrailDefinitionsPublic:
        """One page of the organization's definitions, and the total."""
        organization_id = await self._manageable_organization_id(user)
        async with self._uow:
            total = await self._definitions.count_in_organization(organization_id)
            rows = await self._definitions.list_in_organization(
                organization_id, skip=skip, limit=min(limit, _MAX_LIST_LIMIT)
            )
            data = [_public(row, build_state=self._state_of(row), build_refusal=self._refusal_of(row)) for row in rows]
        return OrganizationGuardrailDefinitionsPublic(data=data, count=total)

    async def create_definition(
        self, *, user: User, request: OrganizationGuardrailDefinitionCreate
    ) -> OrganizationGuardrailDefinitionPublic:
        """Define a guardrail, encrypting its vendor credentials before they are stored.

        The response reports whether it then built, which is the one moment an
        admin is watching. A create returning 201 while the build is still
        running would make "not built yet" and "will never build" the same
        reading on the very next list.
        """
        organization_id = await self._manageable_organization_id(user)
        spec = _definable_spec(request.guardrail_name)
        # A create has nothing stored to restore from, so a ``***`` here is a
        # literal the caller typed and stays one.
        _validate_arguments(spec, request.create_kwargs)
        await _validate_argument_urls(request.create_kwargs)
        plain, secrets = _split_by_secret_flag(spec, request.create_kwargs)

        async with self._uow:
            if await self._definitions.count_in_organization(organization_id) >= MAX_DEFINITIONS_PER_ORGANIZATION:
                raise OrganizationGuardrailDefinitionLimitReachedError(MAX_DEFINITIONS_PER_ORGANIZATION)

            definition = OrganizationGuardrailDefinition(
                organization_id=organization_id,
                name=request.name,
                guardrail_name=request.guardrail_name,
                create_kwargs=plain,
                encrypted_create_secrets=_encrypted_secrets(secrets),
                enabled=request.enabled,
            )
            if not await self._definitions.add_unless_name_taken(definition):
                raise OrganizationGuardrailDefinitionAlreadyExistsError(request.name)

        return _public(
            definition, build_state=await self._rebuilt(definition), build_refusal=self._refusal_of(definition)
        )

    async def update_definition(
        self, *, user: User, definition_id: uuid.UUID, request: OrganizationGuardrailDefinitionUpdate
    ) -> OrganizationGuardrailDefinitionPublic:
        """Apply the fields this request set, leaving the rest as they were.

        Then rebuild, so an admin repairing a credential sees it running in the
        same response, and so turning a definition off stops it here rather than
        on the next tick.
        """
        organization_id = await self._manageable_organization_id(user)

        async with self._uow:
            # Locked: an edit that moved the guardrail meanwhile must be what this one decides against.
            definition = await self._definitions.get_in_organization(definition_id, organization_id, for_update=True)
            if definition is None:
                raise OrganizationGuardrailDefinitionNotFoundError(definition_id)

            guardrail_name = request.guardrail_name if request.guardrail_name is not None else definition.guardrail_name
            arguments = _arguments_after(definition, request, guardrail_name)
            if arguments is not None:
                spec = _definable_spec(guardrail_name)
                _validate_arguments(spec, arguments)
                # The stored credentials were entered beside the guardrail and the arguments it had, and
                # nobody is shown them, so they do not stay through a change of either: the edit enters
                # them again. Any text among the arguments can decide where a vendor client sends them (an
                # endpoint, a host, a model), so only a number or a switch may change beside them.
                # Refused before any new address is looked up.
                plain_after, _ = _split_by_secret_flag(spec, arguments)
                moves = guardrail_name != definition.guardrail_name or changes_beside_secrets(
                    definition.create_kwargs, plain_after
                )
                if moves and _keeps_stored_secrets(definition, request):
                    logger.warning(
                        "Organization guardrail definition edit refused reason=stored_secrets_elsewhere id=%s",
                        definition.id,
                    )
                    raise OrganizationGuardrailDefinitionCredentialRequiredError
                # Inside the block, which holds a snapshot open across a DNS
                # lookup. Deliberate: the arguments to check are the ones this
                # request leaves the row with, and those are merged from the
                # stored columns, so checking outside would mean a second
                # transaction and a re-read with a window between them. The
                # row's lock is held across it, which blocks only another edit
                # of this definition, and an admin write is not the path that
                # pays for that.
                await _validate_argument_urls(arguments)
                plain, secrets = _split_by_secret_flag(spec, arguments)
                definition.create_kwargs = plain
                definition.encrypted_create_secrets = _encrypted_secrets(secrets)

            if request.name is not None:
                definition.name = request.name
            if request.guardrail_name is not None:
                definition.guardrail_name = guardrail_name
            if request.enabled is not None:
                definition.enabled = request.enabled

            # Read off the row before the flush. A refused name rolls the block
            # back, which expires every instance in the session, so reading it
            # afterwards would be a lazy load where none can be awaited.
            attempted_name = definition.name
            if not await self._definitions.flush_unless_name_taken():
                raise OrganizationGuardrailDefinitionAlreadyExistsError(attempted_name)

        return _public(
            definition, build_state=await self._rebuilt(definition), build_refusal=self._refusal_of(definition)
        )

    async def test_definition(
        self, *, user: User, definition_id: uuid.UUID, request: OrganizationGuardrailDefinitionTest
    ) -> OrganizationGuardrailDefinitionTestResult:
        """Run the guardrail this worker holds for a definition over some text.

        The built guardrail a request would use, not a fresh build: a test is
        there to answer "does what is running work", and building again would
        test something else. The vendor call is made outside any transaction,
        as a request's check is.
        """
        organization_id = await self._manageable_organization_id(user)
        async with self._uow:
            definition = await self._definitions.get_in_organization(definition_id, organization_id)
            if definition is None:
                raise OrganizationGuardrailDefinitionNotFoundError(definition_id)
            enabled = definition.enabled

        guardrail = self._handle(organization_id, definition_id) if enabled else None
        if guardrail is None:
            raise OrganizationGuardrailDefinitionNotRunningError()
        try:
            verdict = await guardrail.check(request.text, **request.validate_kwargs)
        except GuardrailsNotReachableError as exc:
            # Its message names the definition and the exception's type and
            # nothing the vendor said, which is what makes it loggable.
            logger.warning("Testing organization guardrail definition failed: %s", exc)
            raise OrganizationGuardrailDefinitionCheckFailedError() from exc
        return OrganizationGuardrailDefinitionTestResult(
            valid=verdict.valid, explanation=verdict.explanation, score=verdict.score
        )

    async def delete_definition(self, *, user: User, definition_id: uuid.UUID) -> None:
        """Drop a definition and the credentials it holds.

        Use ``enabled: false`` instead to stop the guardrail while keeping both,
        which is also the answer when a mandate still names it: the link is
        ``RESTRICT`` so that dropping a definition cannot silently stop a
        guardrail running, and the refusal names the mandates holding it.
        """
        organization_id = await self._manageable_organization_id(user)
        async with self._uow:
            definition = await self._definitions.get_in_organization(definition_id, organization_id)
            if definition is None:
                raise OrganizationGuardrailDefinitionNotFoundError(definition_id)
            if not await self._definitions.delete_unless_mandated(definition):
                raise OrganizationGuardrailDefinitionInUseError(
                    await self._definitions.mandating_profiles(definition_id)
                )

        # The row is gone, so this drops what the worker held rather than
        # building anything. Without it the guardrail would keep running here
        # until the next tick.
        await self._rebuild(self._uow, organization_id, definition_id)
