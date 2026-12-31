"""Profiles come from the guardrails service's ``/profiles``; only ``validate``-stage parameters are
published, since ``create`` is fixed by its YAML.
"""

from __future__ import annotations

import asyncio
import functools
import ipaddress
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

import httpx
from any_guardrail.base import GuardrailName
from any_guardrail.parameter_registry import get_parameter_schema, get_requirement_groups
from any_guardrail.parameters import RequirementGroup
from any_guardrail.registry import GUARDRAIL_METADATA
from any_guardrail.taxonomy import BackendType, GuardrailMetadata
from pydantic import BaseModel, ConfigDict, Field

from gateway.log_config import logger
from gateway.services.url_safety import redact_url_secrets

# Short because an operator watches the page load; ``/profiles`` is answered from memory, so
# slowness means the host is struggling.
_CATALOG_TIMEOUT_S = 5.0

# The timeout does not bound size, so a fast oversized body would be read whole; past either cap the
# service is not the one expected.
_MAX_CATALOG_BYTES = 1024 * 1024
_MAX_PROFILES = 500

ParameterType = Literal["string", "integer", "number", "boolean", "enum", "json"]

# An unknown parameter type falls back to ``json``, upstream's raw-editor signal; the sidecar
# guardrails service may run a newer any-guardrail.
_KNOWN_TYPES: frozenset[str] = frozenset(get_args(ParameterType))


class GuardrailParameterSpec(BaseModel):
    """One ``validate_kwargs`` key a profile accepts, typed for a form control."""

    name: str = Field(description="The keyword argument's name, as it is sent in validate_kwargs")
    type: ParameterType = Field(description="Value shape, so a form can render the matching control")
    required: bool = Field(
        description=(
            "Whether a value must be supplied for the guardrail to run. Folds together the "
            "signature having no default and upstream's effectively-required flag, which covers a "
            "parameter that defaults to a value the guardrail then refuses to run without"
        )
    )
    default: Any = Field(default=None, description="The signature default, or null when there is none")
    choices: list[str] | None = Field(default=None, description="Allowed values for an enum parameter")
    secret: bool = Field(
        default=False,
        description="Whether the value is a credential, so a form masks it and never echoes it back",
    )
    storable: bool = Field(
        default=True,
        description=(
            "Whether a saved value can stand in for this parameter. False for a secret whose type is "
            "json, which upstream uses for a live object (an authenticated SDK client or session) that "
            "cannot be written down. A form offers no field for one"
        ),
    )
    # Only the variable's name, never whether it is set: the catalog is readable by any dashboard
    # session.
    env_var: str | None = Field(
        default=None,
        description=(
            "The environment variable that supplies this parameter when no value is stored, so a form "
            "can offer that instead of demanding a credential the deployment already has"
        ),
    )
    description: str | None = Field(default=None, description="One-line help text from the guardrail's docstring")


class GuardrailProfileSpec(BaseModel):
    """One profile the operator's guardrails service has built."""

    profile: str = Field(description="The name a guardrail entry puts in its profile field")
    guardrail: str = Field(description="The any-guardrail class the profile is built from")
    model_id: str | None = Field(default=None, description="The model the operator pinned, when they pinned one")
    parameters: list[GuardrailParameterSpec] = Field(
        default_factory=list, description="The validate_kwargs this profile accepts"
    )
    parameters_known: bool = Field(
        description=(
            "False when this gateway's any-guardrail is older than the service's and has no schema "
            "for that class. The profile is still selectable; only its typed fields are missing"
        )
    )


class GuardrailCatalog(BaseModel):
    """The profiles a guardrail entry may name, or why they could not be listed."""

    available: bool = Field(description="Whether the guardrails service answered with its profiles")
    reason: str | None = Field(default=None, description="Why the catalog is unavailable, in terms a tenant can act on")
    profiles: list[GuardrailProfileSpec] = Field(default_factory=list)


# Free of the endpoint: any dashboard session can read this, and a URL names infrastructure ``GET
# /v1/tool-settings`` withholds from non-operators.
_NOT_CONFIGURED = "No guardrails service is configured, so its profiles cannot be listed."
_UNREACHABLE = "The guardrails service could not be reached, so its profiles cannot be listed."
_UNSUPPORTED = "The guardrails service does not publish a profile catalog. It may predate the /profiles endpoint."
_MALFORMED = "The guardrails service answered its profile catalog in a shape this gateway does not understand."
_TOO_LARGE = "The guardrails service answered with more profiles than this gateway will list."


class _CatalogTooLargeError(Exception): ...


def _specs_for_stage(name: GuardrailName, stage: str) -> list[GuardrailParameterSpec]:
    return [
        GuardrailParameterSpec(
            name=spec.name,
            type=spec.type.value if spec.type.value in _KNOWN_TYPES else "json",
            # ``required`` alone is a signature property, so a parameter read from an environment
            # variable would render optional and fail at validate time.
            required=spec.required or spec.effectively_required,
            default=spec.default,
            choices=list(spec.choices) if spec.choices is not None else None,
            secret=spec.secret,
            storable=not (spec.secret and spec.type.value == "json"),
            env_var=spec.env_var,
            description=spec.description,
        )
        for spec in get_parameter_schema(name)
        if spec.stage.value == stage
    ]


def _parameter_specs(guardrail: str) -> tuple[list[GuardrailParameterSpec], bool]:
    """An unknown class is reported, not raised: the service may run a newer any-guardrail, and the
    raw editor still configures its profile.
    """
    try:
        name = GuardrailName(guardrail)
    except ValueError:
        logger.info("Guardrail class %r is not in this gateway's any-guardrail registry", guardrail)
        return [], False

    return _specs_for_stage(name, "validate"), True


def _profile_spec(entry: object) -> GuardrailProfileSpec | None:
    if not isinstance(entry, dict):
        return None
    profile = entry.get("name")
    guardrail = entry.get("guardrail_name")
    if not isinstance(profile, str) or not isinstance(guardrail, str):
        return None
    model_id = entry.get("model_id")
    parameters, known = _parameter_specs(guardrail)
    return GuardrailProfileSpec(
        profile=profile,
        guardrail=guardrail,
        model_id=model_id if isinstance(model_id, str) else None,
        parameters=parameters,
        parameters_known=known,
    )


async def _read_capped(response: httpx.Response) -> bytes:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > _MAX_CATALOG_BYTES:
            raise _CatalogTooLargeError
    return bytes(body)


async def fetch_guardrail_catalog(base_url: str | None) -> GuardrailCatalog:
    """Never raises: every failure resolves to ``available=False`` with a reason the form shows
    beside its free-text field.
    """
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return GuardrailCatalog(available=False, reason=_NOT_CONFIGURED)
    # ``guardrails_url`` may carry userinfo, so it is masked before logging; exception messages can
    # carry the URL too.
    shown = redact_url_secrets(url)

    try:
        async with httpx.AsyncClient(timeout=_CATALOG_TIMEOUT_S) as client:
            async with client.stream("GET", f"{url}/profiles") as response:
                if response.status_code == httpx.codes.NOT_FOUND:
                    logger.info("Guardrails service at %s serves no /profiles endpoint", shown)
                    return GuardrailCatalog(available=False, reason=_UNSUPPORTED)
                response.raise_for_status()
                body = json.loads(await _read_capped(response))
    except _CatalogTooLargeError:
        logger.warning("Guardrail catalog from %s exceeded %d bytes", shown, _MAX_CATALOG_BYTES)
        return GuardrailCatalog(available=False, reason=_TOO_LARGE)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        # ``InvalidURL`` is not an ``HTTPError``, and only the PATCH validates ``guardrails_url``,
        # so a malformed env or YAML value arrives here whole.
        logger.warning("Guardrail catalog unavailable from %s: %s", shown, exc.__class__.__name__)
        return GuardrailCatalog(available=False, reason=_UNREACHABLE)
    except (ValueError, RecursionError):
        logger.warning("Guardrail catalog from %s was not JSON", shown)
        return GuardrailCatalog(available=False, reason=_MALFORMED)

    if not isinstance(body, list):
        logger.warning("Guardrail catalog from %s was not a list", shown)
        return GuardrailCatalog(available=False, reason=_MALFORMED)

    if len(body) > _MAX_PROFILES:
        logger.warning("Guardrail catalog from %s held %d profiles", shown, len(body))
        return GuardrailCatalog(available=False, reason=_TOO_LARGE)

    profiles = [spec for spec in (_profile_spec(entry) for entry in body) if spec is not None]
    if len(profiles) != len(body):
        logger.warning(
            "Guardrail catalog from %s held %d rows this gateway could not read", shown, len(body) - len(profiles)
        )
    return GuardrailCatalog(available=True, profiles=sorted(profiles, key=lambda spec: spec.profile))


GUARDRAIL_CATALOG_TTL_S = 30.0
"""How long one worker answers the profile list without asking the service again."""


@dataclass
class _CatalogCache:
    url: str = ""
    fetched_at: float = 0.0
    catalog: GuardrailCatalog | None = None


_cache = _CatalogCache()
# Held across the fetch, so a burst of misses makes one request and a slow answer cannot overwrite a
# newer one.
_cache_lock = asyncio.Lock()


def clear_guardrail_catalog_cache() -> None:
    _cache.catalog = None


async def cached_guardrail_catalog(base_url: str | None) -> GuardrailCatalog:
    """Any API key reaches this read, so the cache limits a worker to one request per TTL;
    unavailable answers are cached too.
    """
    url = (base_url or "").strip().rstrip("/")
    async with _cache_lock:
        fresh = time.monotonic() - _cache.fetched_at < GUARDRAIL_CATALOG_TTL_S
        if _cache.catalog is not None and _cache.url == url and fresh:
            return _cache.catalog
        catalog = await fetch_guardrail_catalog(base_url)
        _cache.url, _cache.fetched_at, _cache.catalog = url, time.monotonic(), catalog
        return catalog


# A tenant's arguments may not replace these: they decide which model the service's own keys pay for
# and what it is told to do.
OPERATOR_ARGUMENTS = frozenset({"model_id", "system_prompt"})


async def tenant_arguments(base_url: str | None, profile: str) -> frozenset[str] | None:
    """Only catalog-declared arguments less ``OPERATOR_ARGUMENTS`` pass: ``AnyLlm`` forwards
    arguments, even ``api_base``, using the operator's keys.
    """
    catalog = await cached_guardrail_catalog(base_url)
    spec = next((entry for entry in catalog.profiles if entry.profile == profile), None) if catalog.available else None
    if spec is None or not spec.parameters_known:
        return None
    return frozenset(parameter.name for parameter in spec.parameters) - OPERATOR_ARGUMENTS


def refused_arguments(arguments: Mapping[str, Any] | None, allowed: frozenset[str] | None) -> list[str]:
    return sorted(set(arguments or {}) - (allowed or frozenset()))


@functools.cache
def _declared_settings() -> frozenset[str]:
    return (
        frozenset(
            spec.name
            for name in GuardrailName
            for spec in _specs_for_stage(name, "validate")
            if spec.type in ("integer", "number", "boolean") and not spec.secret
        )
        - OPERATOR_ARGUMENTS
    )


def held_arguments(arguments: Mapping[str, Any], allowed: frozenset[str] | None) -> dict[str, Any]:
    """Where the catalog describes nothing, only declared numbers and switches (a ``threshold``)
    stay, since they name no destination and cost nothing.
    """
    if allowed is None:
        return {
            name: value
            for name, value in arguments.items()
            if name in _declared_settings() and isinstance(value, int | float)
        }
    return {name: value for name, value in arguments.items() if name in allowed}


def _dialed_host(address: str) -> str | None:
    """httpx reads the URL, taking ``。`` for a dot and a Unicode name as punycode, and an
    IPv4-mapped IPv6 address is that IPv4 address.
    """
    try:
        host = httpx.URL(f"{address.rstrip('/')}/validate").raw_host.decode("ascii").rstrip(".")
    except (httpx.InvalidURL, UnicodeDecodeError):
        return None
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        return host or None
    if isinstance(literal, ipaddress.IPv6Address) and literal.ipv4_mapped is not None:
        return str(literal.ipv4_mapped)
    return str(literal)


def reaches_service(url: str | None, service: str) -> bool:
    """The host holds the operator's keys, so an entry naming it is matched however written; other
    aliases of the service are not recognised.
    """
    if url is None:
        return True
    host = _dialed_host(url)
    return host is not None and host == _dialed_host(service)


# The taxonomy is upstream's own enum, imported rather than re-spelled, so a member upstream adds
# reaches this contract instead of drifting.


class BuiltInGuardrailSpec(GuardrailMetadata):
    """One guardrail this gateway can construct and run itself.

    Upstream's own metadata model, extended rather than copied, so a field it adds
    is carried instead of waiting on an edit here. The four taxonomy enums document
    themselves in the published schema, which is why almost nothing below restates
    what a field name and its type already say; the descriptions that remain are on
    the answers only this gateway can give.

    Inheriting also takes upstream's field serializers, which sort every set-valued
    field on the way out, so the JSON is stable across calls without sorting anything
    here.
    """

    model_config = ConfigDict(frozen=True)

    guardrail_name: str = Field(description="The any-guardrail class, and the name a stored guardrail selects")
    # Redeclared for its description alone: the name reads as "accepts a list", and upstream warns
    # it does not mean that.
    supports_batch: bool = Field(
        default=False, description="Whether several inputs run as one real batched call, not a per-item loop"
    )
    create_parameters: list[GuardrailParameterSpec] = Field(
        default_factory=list,
        description="Constructor arguments, which is where a vendor API key and an endpoint live",
    )
    validate_parameters: list[GuardrailParameterSpec] = Field(
        default_factory=list, description="Per-call arguments, sent with the text on every check"
    )
    requirement_groups: list[RequirementGroup] = Field(
        default_factory=list,
        description=(
            "One-of constraints that no single parameter's required flag can express. At least one "
            "member of each group must be supplied, or one of the environment variables that satisfies it"
        ),
    )


class BuiltInGuardrailCatalog(BaseModel):
    """The guardrails this gateway can build and call itself."""

    guardrails: list[BuiltInGuardrailSpec] = Field(default_factory=list)


def _reachable_over_a_hosted_api(name: GuardrailName) -> bool:
    """``backend`` alone: ``AnyGuardrail.create``'s ``provider`` argument is not in the registry, so
    stored config could not ask for an alternate backend.
    """
    return GUARDRAIL_METADATA[name].backend is BackendType.HOSTED_API


def _builtin_spec(name: GuardrailName) -> BuiltInGuardrailSpec:
    return BuiltInGuardrailSpec(
        **GUARDRAIL_METADATA[name].model_dump(),
        guardrail_name=name.value,
        create_parameters=_specs_for_stage(name, "create"),
        validate_parameters=_specs_for_stage(name, "validate"),
        requirement_groups=get_requirement_groups(name),
    )


def build_builtin_guardrail_catalog() -> BuiltInGuardrailCatalog:
    """The filter is here, not in ``_specs_for_stage``, which the sidecar half shares: an operator's
    own service may run a local model.
    """
    return BuiltInGuardrailCatalog(
        guardrails=sorted(
            (_builtin_spec(name) for name in GuardrailName if _reachable_over_a_hosted_api(name)),
            key=lambda spec: spec.display_name.casefold(),
        )
    )


def builtin_guardrail_spec(guardrail_name: str) -> BuiltInGuardrailSpec | None:
    try:
        name = GuardrailName(guardrail_name)
    except ValueError:
        return None
    return _builtin_spec(name) if _reachable_over_a_hosted_api(name) else None


# ``any_llm`` is not definable by an organization: it takes no credentials and calls an LLM on the
# process environment's key, which nothing meters.
_NOT_DEFINABLE_BY_AN_ORGANIZATION: frozenset[str] = frozenset({GuardrailName.ANYLLM.value})


def definable_by_an_organization(guardrail_name: str) -> bool:
    """This asks whose money the construction spends, not what the gateway can construct
    (``builtin_guardrail_spec``).
    """
    return guardrail_name not in _NOT_DEFINABLE_BY_AN_ORGANIZATION
