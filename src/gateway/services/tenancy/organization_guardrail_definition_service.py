"""A write commits first and builds afterwards, so an unresponsive vendor cannot roll back an
accepted definition.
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

# Bounds how many built vendor clients every worker holds in memory; distinct from
# ``MAX_GUARDRAILS_PER_ORGANIZATION``, which counts sequential calls a request waits on.
MAX_DEFINITIONS_PER_ORGANIZATION = 10

_MAX_LIST_LIMIT = 1000

# Bedrock marks both AWS keys optional because boto3 falls back to the host's instance role, which
# would run a definition as the deployment's identity.
_BEDROCK_KEY_PAIR = ("aws_access_key_id", "aws_secret_access_key")

# Vendor libraries follow redirects to any host, so hosts are limited to the vendor's own: exact, or
# a dot-prefixed suffix.
_VENDOR_HOSTS: dict[str, frozenset[str]] = {
    # Alinia publishes no API host and any-guardrail sets no default endpoint, so no address can be
    # checked.
    GuardrailName.ALINIA.value: frozenset(),
    GuardrailName.LAKERA_GUARD.value: frozenset(
        {"api.lakera.ai", "eu.api.lakera.ai", "us.api.lakera.ai", "ap-southeast-1.api.lakera.ai"}
    ),
    GuardrailName.PATRONUS.value: frozenset({"api.patronus.ai"}),
    GuardrailName.AZURE_CONTENT_SAFETY.value: frozenset({".cognitiveservices.azure.com"}),
    GuardrailName.AZURE_PROMPT_SHIELDS.value: frozenset({".cognitiveservices.azure.com"}),
}

# requests and urllib3 parse a host differently from ``urlsplit`` around backslashes, userinfo or
# escapes, so only letters, digits, dots, hyphens pass.
_HOST_CHARACTERS = re.compile(r"[a-z0-9.-]+")

# A value carrying a scheme is treated as an address; a list of argument names would go stale as
# upstream spellings (`endpoint`, `base_url`, `url`) change.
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

    # A sample the server accepts: the derived one fills strings with "string", and
    # ``guardrail_name`` must name a catalog guardrail.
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

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "create_kwargs": {"api_key": "***", "endpoint": "https://eu.api.lakera.ai"},
                "enabled": False,
            }
        }
    )

    # ``None`` is this schema's "not sent" marker and the validator refuses it as a value, so
    # ``SkipJsonSchema[None]`` keeps the published schema from advertising ``null``.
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
        """A ``NOT NULL`` violation arrives as the same ``IntegrityError`` the unique index raises,
        so it would be reported as a name collision.
        """
        nulled = [
            field
            for field in ("name", "guardrail_name", "enabled")
            if field in self.model_fields_set and getattr(self, field) is None
        ]
        if nulled:
            raise ValueError(f"{', '.join(nulled)} cannot be null; omit the field to leave it unchanged")
        return self


GuardrailBuildState = Literal["built", "failed", "pending", "disabled"]

# Passed in rather than imported (see the module docstring) and typed to the runner's three answers,
# so a fourth must be handled here.
BuildStateOf = Callable[[uuid.UUID, uuid.UUID, datetime], Literal["built", "failed", "pending"]]
BuildRefusalOf = Callable[[uuid.UUID, uuid.UUID, datetime], str | None]
RebuildDefinition = Callable[[UnitOfWork, uuid.UUID, uuid.UUID], Awaitable[Literal["built", "failed", "pending"]]]


class _Verdict(Protocol):
    @property
    def valid(self) -> bool: ...
    @property
    def explanation(self) -> str | None: ...
    @property
    def score(self) -> float | None: ...


class _BuiltGuardrail(Protocol):
    async def check(self, prompt: str, /, **validate_kwargs: Any) -> _Verdict: ...


HandleOf = Callable[[uuid.UUID, uuid.UUID], _BuiltGuardrail | None]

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
    return ", ".join(sorted(values))


def _definable_spec(guardrail_name: str) -> BuiltInGuardrailSpec:
    spec = builtin_guardrail_spec(guardrail_name)
    if spec is None:
        raise OrganizationGuardrailNotBuildableError(guardrail_name)
    if not definable_by_an_organization(guardrail_name):
        raise OrganizationGuardrailNotDefinableError(guardrail_name)
    _refuse_unconfigurable(spec)
    return spec


def _refuse_unconfigurable(spec: BuiltInGuardrailSpec) -> None:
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
    """Run before the split: an argument no spec declares has no ``secret`` flag, so a credential
    could land in the plain column.
    """
    declared = {parameter.name: parameter for parameter in spec.create_parameters}

    unknown = [name for name in arguments if name not in declared]
    if unknown:
        raise OrganizationGuardrailDefinitionArgumentsError(
            f"'{spec.guardrail_name}' takes no build argument named {_names(unknown)}"
        )

    # A live-object parameter is declared, so the check above misses it; without this it would
    # serialize as a secret and fail later inside a vendor SDK.
    unstorable = sorted(name for name in arguments if not declared[name].storable)
    if unstorable:
        detail = "; ".join(
            f"{name} cannot be stored, being a live object rather than configuration: "
            f"supply {_names(_storable_alternatives(spec, name))} instead"
            for name in unstorable
        )
        raise OrganizationGuardrailDefinitionArgumentsError(f"'{spec.guardrail_name}': {detail}")

    # Excludes parameters an environment variable can supply: ``required`` folds in upstream's flag,
    # so ``lakera_guard.api_key`` reads required.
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
    """Vendors read ``api_key or os.getenv(...)``, so ``false``, ``0`` or ``[]`` would fall through
    to the operator's variable.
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
    for argument, url in _dialable_urls(arguments):
        problem = _address_shape_problem(url)
        if problem is not None:
            raise OrganizationGuardrailDefinitionUnsafeUrlError(argument, problem)


_own_credentials_required = False


def require_own_credentials(required: bool) -> None:
    global _own_credentials_required
    _own_credentials_required = required


def _refuse_operator_values(spec: BuiltInGuardrailSpec, arguments: dict[str, Any]) -> None:
    """It would fill a missing credential from the operator's variable and send it to the
    definition's address, so such definitions need every secret.
    """
    names_an_address = any(True for _ in _dialable_urls(arguments))
    if not names_an_address and not _own_credentials_required:
        return
    # Only text counts: a vendor reads ``api_key or os.getenv(...)``, so a blank value would be
    # replaced by the operator's.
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
    """Guardrails not in ``_VENDOR_HOSTS`` are dialed through the pinned client, so their address is
    held to the public-address rule instead.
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
    """A row written before a rule existed is held to it when built, and an unresolvable host is
    retried later rather than refused.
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
    """Both keys, not either: boto3 falls back to the instance role unless it has the pair."""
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
    """Walks dicts and lists because ``create_kwargs`` is JSON and some build arguments
    (`alinia.detection_config`, `patronus.evaluators`) are containers.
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
    """Checked at write because the vendor client owns the socket; ``has_authorization_token=True``
    always, which refuses plain ``http``.
    """
    for argument, url in _dialable_urls(arguments):
        try:
            await validate_mcp_url(url, has_authorization_token=True, label="guardrail endpoint")
        except UnsafeURLError as exc:
            raise OrganizationGuardrailDefinitionUnsafeUrlError(argument, str(exc)) from exc


def _split_by_secret_flag(
    spec: BuiltInGuardrailSpec, arguments: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    secrets = {parameter.name for parameter in spec.create_parameters if parameter.secret}
    plain = {name: value for name, value in arguments.items() if name not in secrets}
    hidden = {name: value for name, value in arguments.items() if name in secrets}
    return plain, hidden


def _encrypted_secrets(secrets: dict[str, Any]) -> str | None:
    if not secrets:
        return None
    try:
        return encrypt_secret(json.dumps(secrets, sort_keys=True))
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError("organization guardrail definitions") from None


def _stored_secrets(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    if not definition.encrypted_create_secrets:
        return {}
    decoded = json.loads(decrypt_secret(definition.encrypted_create_secrets))
    return dict(decoded)


def build_arguments(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    """Exactly one function undoes the secret split, so the runner decrypts through this; a row
    whose secrets the current key cannot read is a build failure.
    """
    return {**definition.create_kwargs, **_stored_secrets(definition)}


def _readable_secrets(definition: OrganizationGuardrailDefinition) -> dict[str, Any]:
    """A rotated or lost ``OTARI_SECRET_KEY`` is fixed by sending the credentials again, so it is
    not a 500; a missing key is the deployment's problem and keeps its 500.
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
    """Arguments without ``***`` are taken as sent, with ``***`` the stored value is kept, a new
    value rotates it and a missing secret is cleared.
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
    if definition.encrypted_create_secrets is None:
        return False
    if request.create_kwargs is None:
        return True
    return any(value == REDACTED_VALUE for value in request.create_kwargs.values())


def _public(
    definition: OrganizationGuardrailDefinition, *, build_state: GuardrailBuildState, build_refusal: str | None = None
) -> OrganizationGuardrailDefinitionPublic:
    """One row nobody can decrypt must not cost an organization the page that would let them fix it."""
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
        await self._definitions.forget_secrets(organization_ids, workspace_ids)

    async def _rebuilt(self, definition: OrganizationGuardrailDefinition) -> GuardrailBuildState:
        """Called after the writing block, never inside it, so an unresponsive vendor cannot roll
        back an accepted definition.
        """
        state = await self._rebuild(self._uow, definition.organization_id, definition.id)
        return "disabled" if not definition.enabled else state

    def _state_of(self, definition: OrganizationGuardrailDefinition) -> GuardrailBuildState:
        """A disabled definition is never handed to the runner, so the runner would say `pending`
        about it forever.
        """
        if not definition.enabled:
            return "disabled"
        return self._build_state(definition.organization_id, definition.id, definition.updated_at)

    def _refusal_of(self, definition: OrganizationGuardrailDefinition) -> str | None:
        return self._build_refusal(definition.organization_id, definition.id, definition.updated_at)

    async def _manageable_organization_id(self, user: User) -> uuid.UUID:
        """One gate for reads and writes: these rows name the vendors an organization has accounts
        with and which have credentials stored.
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
        """The response reports whether it built, the one moment an admin is watching; otherwise
        "not built yet" and "will never build" read the same.
        """
        organization_id = await self._manageable_organization_id(user)
        spec = _definable_spec(request.guardrail_name)
        # A create has nothing stored to restore from, so a ``***`` here is a literal the caller
        # typed.
        _validate_arguments(spec, request.create_kwargs)
        await _validate_argument_urls(request.create_kwargs)
        plain, secrets = _split_by_secret_flag(spec, request.create_kwargs)

        async with self._uow:
            # Held across the count and the insert, so concurrent creates cannot pass the limit together.
            await self._organizations.organizations.lock_settings(organization_id)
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
        organization_id = await self._manageable_organization_id(user)

        async with self._uow:
            definition = await self._definitions.get_in_organization(definition_id, organization_id, for_update=True)
            if definition is None:
                raise OrganizationGuardrailDefinitionNotFoundError(definition_id)

            guardrail_name = request.guardrail_name if request.guardrail_name is not None else definition.guardrail_name
            arguments = _arguments_after(definition, request, guardrail_name)
            if arguments is not None:
                spec = _definable_spec(guardrail_name)
                _validate_arguments(spec, arguments)
                # Stored credentials are never shown, and any text argument can decide where a
                # client sends them, so only a number or switch may change beside them.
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
                # Inside the block because arguments are merged from stored columns; the row lock
                # blocks only another edit of this definition.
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

            # Read before the flush: a refused name rolls the block back and expires the session's
            # instances, so a later read would be a lazy load that cannot be awaited.
            attempted_name = definition.name
            if not await self._definitions.flush_unless_name_taken():
                raise OrganizationGuardrailDefinitionAlreadyExistsError(attempted_name)

        return _public(
            definition, build_state=await self._rebuilt(definition), build_refusal=self._refusal_of(definition)
        )

    async def test_definition(
        self, *, user: User, definition_id: uuid.UUID, request: OrganizationGuardrailDefinitionTest
    ) -> OrganizationGuardrailDefinitionTestResult:
        """Runs the built guardrail a request would use, not a fresh build, and makes the vendor
        call outside any transaction.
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
            logger.warning("Testing organization guardrail definition failed: %s", exc)
            raise OrganizationGuardrailDefinitionCheckFailedError() from exc
        return OrganizationGuardrailDefinitionTestResult(
            valid=verdict.valid, explanation=verdict.explanation, score=verdict.score
        )

    async def delete_definition(self, *, user: User, definition_id: uuid.UUID) -> None:
        """``enabled: false`` stops the guardrail while keeping the credentials; a mandate naming
        the definition refuses deletion (``RESTRICT``).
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

        # The row is gone, so this drops what the worker held; otherwise the guardrail keeps running
        # here until the next tick.
        await self._rebuild(self._uow, organization_id, definition_id)
