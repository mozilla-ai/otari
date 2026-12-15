"""Inference request settings."""

import re
from collections.abc import Iterable
from typing import Annotated

from any_llm import LLMProvider
from pydantic import BaseModel, Field, field_validator

from gateway.core.country_codes import COUNTRY_CODES
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown

# An RFC 9110 field name (a token).
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


def country_codes(values: Iterable[object]) -> list[str]:
    """``values`` as upper-case ISO 3166-1 alpha-2 codes, in order and without repeats.

    Raises:
        ValueError: a value is no country code.
    """
    codes: list[str] = []
    for value in values:
        code = str(value).strip().upper()
        if code not in COUNTRY_CODES:
            msg = f"{value!r} is not an ISO 3166-1 alpha-2 country code"
            raise ValueError(msg)
        if code not in codes:
            codes.append(code)
    return codes


# The zones a data location may name beside a country: the European Union, and
# anywhere at all (an upstream that may process a request in any region).
DATA_LOCATION_ZONES: frozenset[str] = frozenset({"EU", "GLOBAL"})


def data_location(value: object) -> str:
    """``value`` as a declared data location: an ISO 3166-1 alpha-2 code, ``EU`` or ``GLOBAL``.

    Raises:
        ValueError: ``value`` is neither a country code nor a zone.
    """
    code = str(value).strip().upper()
    if code in DATA_LOCATION_ZONES or code in COUNTRY_CODES:
        return code
    # The value is left out: it may be anything pasted into the field, a credential included.
    msg = "not a data location: give an ISO 3166-1 alpha-2 country code, EU or GLOBAL"
    raise ValueError(msg)


# The member states of the European Union, which the ``EU`` zone stands for.
EU_COUNTRIES: frozenset[str] = frozenset(
    "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
)


def data_location_admitted(location: str | None, allowed: Iterable[str]) -> bool:
    """Whether data kept at ``location`` is somewhere ``allowed`` names.

    An undeclared location is admitted nowhere. ``EU`` in ``allowed`` admits
    each member state as well as the zone itself; ``GLOBAL`` admits only an
    upstream declared ``GLOBAL``, never a country.
    """
    if location is None:
        return False
    allowed = set(allowed)
    return location in allowed or ("EU" in allowed and location in EU_COUNTRIES)


def data_locations(values: Iterable[object]) -> list[str]:
    """``values`` as data locations (see :func:`data_location`), in order and without repeats.

    Raises:
        ValueError: a value is no data location.
    """
    locations: list[str] = []
    for value in values:
        location = data_location(value)
        if location not in locations:
            locations.append(location)
    return locations


# Which models no open-weight plan covers; see ``is_closed_model`` in the inference domain.
DEFAULT_CLOSED_MODEL_PROVIDERS: tuple[str, ...] = (
    "anthropic",
    "azureanthropic",
    "vertexaianthropic",
    "gemini",
    "vertexai",
    "xai",
    "openai",
    "azureopenai",
)
DEFAULT_CLOSED_MODEL_FAMILIES: tuple[str, ...] = (
    "claude",
    "gemini",
    "grok",
    "gpt-",
    "chatgpt",
    *(f"o{n}" for n in range(1, 10)),
)
DEFAULT_OPEN_MODEL_FAMILIES: tuple[str, ...] = ("gpt-oss", "gemma")


class InferenceSettings(BaseModel):
    """How a completion request is sent and retried upstream, deduplicated, streamed and attributed to an end user.

    Also which providers the country a request comes from may reach.
    """

    provider_max_retries: Annotated[int | None, Shown(SettingsGroup.MODELS)] = Field(
        default=None,
        ge=0,
        description=(
            "How many times a provider client retries a failed call (a 429, a 5xx or a dropped connection) "
            "before Otari sees the failure. Unset leaves each provider SDK's own default. A provider "
            "instance's max_retries overrides it. Applies to the OpenAI-compatible, Anthropic, Groq, "
            "Cerebras, Together, Gemini and Vertex AI clients; other providers keep their SDK's behavior."
        ),
    )

    provider_request_timeout_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=600.0,
        gt=0,
        description=(
            "How long a non-streaming provider call may take, in seconds, for providers that take a "
            "per-request timeout. Connecting stays capped at 5 seconds where the provider's SDK allows "
            "it. Without one the Anthropic SDK refuses a non-streaming request with a large max_tokens "
            "before sending it. It also bounds each embedding call made to ingest a file into a vector store, "
            "whichever the provider."
        ),
    )

    inference_max_request_bytes: Annotated[int, Shown(SettingsGroup.MODELS)] = Field(
        default=32 * 1024 * 1024,
        ge=1024,
        description=(
            "The largest request body the Messages, Chat Completions, Responses and Playground chat routes "
            "accept, in bytes. A larger one is refused with 413 before it is parsed or sent to a provider. "
            "Defaults to 32 MiB, the largest body Anthropic accepts. File uploads are bounded by "
            "files_max_bytes instead."
        ),
    )

    tinfoil_max_output_tokens: Annotated[int, Shown(SettingsGroup.MODELS)] = Field(
        default=16_384,
        ge=1,
        le=1_000_000,
        description=(
            "The most a private inference request through the Tinfoil relay may generate, which the enclave "
            "enforces and Otari holds budget for. A client may ask for less with X-Tinfoil-Max-Output-Tokens."
        ),
    )

    tinfoil_max_request_bytes: Annotated[int, Shown(SettingsGroup.MODELS)] = Field(
        default=8 * 1024 * 1024,
        ge=1024,
        le=64 * 1024 * 1024,
        description=(
            "The largest encrypted request body the Tinfoil relay accepts, in bytes. Otari holds a token of "
            "budget for each byte, so this also bounds what one request may hold."
        ),
    )

    tinfoil_connect_timeout_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=30.0,
        gt=0,
        le=120,
        description="How long the Tinfoil relay waits to connect to an enclave, in seconds.",
    )

    tinfoil_read_timeout_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=600.0,
        gt=0,
        description=(
            "How long the Tinfoil relay waits for an enclave's next bytes before treating its answer as cut "
            "off, in seconds. A model that thinks before answering sends nothing for a while."
        ),
    )

    tinfoil_usage_grace_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=2.0,
        ge=0,
        le=30,
        description=(
            "How long the Tinfoil relay keeps reading an answer its client stopped reading, so a usage report "
            "about to arrive still settles the request on what it used rather than on its whole hold."
        ),
    )

    provider_user_identifier_key: Annotated[str | None, SECRET] = Field(
        default=None,
        min_length=32,
        description=(
            "Key for the digest behind the opaque end-user identifier each provider call carries. Unset, "
            "the digest is unkeyed. Must differ from OTARI_SECRET_KEY and the master key. See "
            "docs/configuration.md#end-user-identifiers."
        ),
    )

    provider_supported_countries: Annotated[dict[str, list[str]], OMITTED] = Field(
        default_factory=dict,
        description=(
            "The ISO country codes each provider type serves, such as openai: [US, DE]. A request from "
            "another country, or from one no source knows, skips that provider's candidates. A provider "
            "type with no entry serves every country. Needs client_country_header, "
            "client_country_database or a country file stored from the Settings page."
        ),
    )

    ip_consent_providers: Annotated[list[str], Shown(SettingsGroup.MODELS)] = Field(
        default_factory=list,
        description=(
            "Provider types, such as openai, that serve a person only once they agreed that the "
            "deployment stores their IP address, through an optional checkbox at signup or on the "
            "account page. Keys and sessions of other members are not affected, nor the master key, "
            "nor a key that bills to no person. Empty, no checkbox is offered and nothing is refused."
        ),
    )

    client_country_header: Annotated[str | None, Shown(SettingsGroup.SERVER)] = Field(
        default=None,
        description=(
            "A header a trusted proxy sets to the client's ISO country code, such as Cloudflare's "
            "CF-IPCountry. Read before client_country_database. Set it only when every request reaches "
            "Otari through that proxy, which replaces any value a client sends: otherwise a client "
            "picks its own country."
        ),
    )

    client_country_database: Annotated[str | None, Shown(SettingsGroup.SERVER)] = Field(
        default=None,
        description=(
            "Path to a MaxMind DB country file (GeoLite2 Country, DB-IP Lite Country) in which the "
            "client address is looked up. A replaced file is read again without a restart. When set, "
            "a country file stored from the Settings page is not read."
        ),
    )

    closed_model_providers: Annotated[list[str], Shown(SettingsGroup.METERING)] = Field(
        default_factory=lambda: list(DEFAULT_CLOSED_MODEL_PROVIDERS),
        description=(
            "Providers whose models are all closed, so no plan for open-weight models covers them, "
            "unless the model is in closed_model_open_families. Every other model counts as open-weight."
        ),
    )
    closed_model_families: Annotated[list[str], Shown(SettingsGroup.METERING)] = Field(
        default_factory=lambda: list(DEFAULT_CLOSED_MODEL_FAMILIES),
        description=(
            "Model name prefixes that are closed on any provider, matched on the name after its last '/' "
            "(so OpenRouter's anthropic/claude-sonnet-4 is a 'claude'). A prefix ending in '-' matches any "
            "name it starts; any other matches a whole word ('o3' matches o3-mini, not o3x)."
        ),
    )
    closed_model_open_families: Annotated[list[str], Shown(SettingsGroup.METERING)] = Field(
        default_factory=lambda: list(DEFAULT_OPEN_MODEL_FAMILIES),
        description=(
            "Model name prefixes that are open-weight even on a closed provider or in a closed family, "
            "such as OpenAI's gpt-oss and Google's Gemma."
        ),
    )

    streaming_first_chunk_hold_ms: Annotated[int, Shown(SettingsGroup.GENERAL)] = Field(
        default=15000,
        ge=0,
        description=(
            "How long in milliseconds the gateway holds a streaming response's status line "
            "for the provider's first chunk, so a provider failure before any output is answered with "
            "its own HTTP status (and falls over in a routing policy) rather than as an error event "
            "after a 200. A tool loop's hold ends with its first round instead, which can run the "
            "gateway's tools before anything is sent, so a failure past that point cannot fall over "
            "either, even though nothing has reached the client yet. A provider slower than this still "
            "streams: the response is committed and keeps waiting. Opening a tool loop's backends, such as "
            "connecting to its MCP servers, counts toward the hold. 0 commits the response as soon as the "
            "stream opens."
        ),
    )

    idempotency_retention_sec: Annotated[int, OMITTED] = Field(
        default=86400,
        ge=0,
        description=(
            "How long a non-streaming completion sent with an Idempotency-Key is kept, so that a "
            "retry with the same key returns the stored response instead of calling the provider "
            "and billing again. The stored response includes the generated content. 0 ignores the "
            "header."
        ),
    )
    idempotency_lease_sec: Annotated[int, OMITTED] = Field(
        default=60,
        ge=3,
        description=(
            "How long a claim on an Idempotency-Key stays valid without being renewed. The request "
            "holding it renews it every third of this while it runs, so this bounds how long a key "
            "stays blocked after the worker running its request dies, not how long a request may take."
        ),
    )
    idempotency_sweep_interval_sec: Annotated[int, OMITTED] = Field(
        default=3600,
        ge=1,
        description="How often expired idempotency records are deleted.",
    )
    job_settlement_sweep_interval_sec: Annotated[int, OMITTED] = Field(
        default=60,
        ge=1,
        description=(
            "How often video jobs and batches nobody has read back are asked about and billed. The provider "
            "charges for them whether or not anyone fetches the result, so this cannot be off."
        ),
    )

    @field_validator("client_country_header", "client_country_database")
    @classmethod
    def _blank_is_off(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.strip()

    @field_validator("client_country_header")
    @classmethod
    def _validate_client_country_header(cls, value: str | None) -> str | None:
        if value is not None and not _HEADER_NAME.fullmatch(value):
            msg = f"client_country_header must be an HTTP header name, got {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("provider_supported_countries", mode="before")
    @classmethod
    def _normalize_provider_supported_countries(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        known = {member.value for member in LLMProvider}
        normalized: dict[str, list[str]] = {}
        for raw_type, raw_codes in value.items():
            provider_type = str(raw_type).strip().lower()
            if provider_type not in known:
                msg = f"provider_supported_countries: {raw_type!r} is not a provider type"
                raise ValueError(msg)
            if not isinstance(raw_codes, list):
                msg = f"provider_supported_countries.{provider_type} must be a list of country codes"
                raise ValueError(msg)
            try:
                normalized[provider_type] = country_codes(raw_codes)
            except ValueError as exc:
                msg = f"provider_supported_countries.{provider_type}: {exc}"
                raise ValueError(msg) from None
        return normalized

    @field_validator("ip_consent_providers", mode="before")
    @classmethod
    def _normalize_ip_consent_providers(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        known = {member.value for member in LLMProvider}
        normalized: list[str] = []
        for raw_type in value:
            provider_type = str(raw_type).strip().lower()
            if provider_type not in known:
                msg = f"ip_consent_providers: {raw_type!r} is not a provider type"
                raise ValueError(msg)
            if provider_type not in normalized:
                normalized.append(provider_type)
        return normalized

    def country_gate_needs_stored_database(self) -> bool:
        """Whether ``provider_supported_countries`` has no country source but a stored country file.

        Checked at startup and when the stored file is removed, since config
        validation cannot see the database.
        """
        return (
            bool(self.provider_supported_countries)
            and self.client_country_header is None
            and self.client_country_database is None
        )
