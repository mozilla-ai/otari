import base64
import binascii
import json
import os
import re
import secrets
import types
import typing
from collections.abc import Callable, Container, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self
from urllib.parse import urlsplit

import yaml
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError
from botocore.config import Config as BotocoreConfig
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gateway.core.addresses import normalized_address
from gateway.core.env import otari_env
from gateway.core.link_urls import normalize_base_url, normalize_link_url, strip_path_slashes
from gateway.core.settings.api_keys import ApiKeySettings
from gateway.core.settings.audit import AuditSettings
from gateway.core.settings.budgets import BudgetSettings
from gateway.core.settings.feedback import FeedbackSettings
from gateway.core.settings.health_checks import HealthCheckFeatureSettings
from gateway.core.settings.identity import IdentitySettings
from gateway.core.settings.inference import InferenceSettings
from gateway.core.settings.mcp_catalog import McpCatalogSettings
from gateway.core.settings.organizations import OrganizationSettings
from gateway.core.settings.pricing import PricingSettings
from gateway.core.settings.providers import ProviderSettings
from gateway.core.settings.routing import RoutingSettings
from gateway.core.settings.tools import ToolSettings
from gateway.core.settings.traces import TraceSettings
from gateway.core.settings.update_check import UpdateCheckSettings
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown
from gateway.log_config import logger
from gateway.models.routing import RoutingConfig
from gateway.models.tools import CodeExecutor, SandboxProvider
from gateway.types.end_user_field import EndUserField
from gateway.types.models_dev import MODELS_DEV_BASE_URL, normalize_models_dev_base_url

API_KEY_HEADER = "Otari-Key"
# The "openai-compatible" spelling mirrors the naming opencode and pi use for self-hosted OpenAI-
# compatible backends.
PROVIDER_TYPE_ALIASES = {
    "openai-compatible": "openai",
    "openai_compatible": "openai",
    "anthropic-compatible": "anthropic",
    "anthropic_compatible": "anthropic",
}
X_API_KEY_HEADER = "x-api-key"  # Anthropic-native clients send credentials here (no Bearer prefix).

# Not an enum: the column stores a plain string so an overlay's own IdentityProviderPort can record
# a provider this tuple never named.
OAUTH_PROVIDERS: tuple[str, ...] = ("github", "google")
# "off" skips the router and serves the policy's default target; there is no "force on", the policy
# enables the router.
ROUTER_HEADER = "Otari-Router"
CONVERSATION_HEADER = "Otari-Conversation-Id"
# ``keep`` retains request content on the session trace where the deployment and workspace keep
# content; the client answers for consent.
TRACE_CONTENT_HEADER = "Otari-Trace-Content"
TRACE_CONTENT_KEEP = "keep"
REQUEST_ID_HEADER = "Otari-Request-ID"
REPORT_UNAVAILABLE_FILES_HEADER = "Otari-Report-Unavailable-Files"
UNAVAILABLE_FILES_HEADER = "Otari-Unavailable-Files"
PROVIDER_HEADER = "Otari-Provider"
MODEL_HEADER = "Otari-Model"
ATTEMPT_COUNT_HEADER = "Otari-Attempt-Count"
FALLBACK_HEADER = "Otari-Fallback"
DEPLOYMENT_PAID_HEADER = "Otari-Deployment-Paid"
SPONSORED_HEADER = "Otari-Sponsored"
RESPONSE_DURATION_HEADER = "Otari-Response-Duration-Ms"
SERVER_TIMING_HEADER = "Server-Timing"
COST_USD_HEADER = "Otari-Cost-USD"
PRICING_SOURCE_HEADER = "Otari-Pricing-Source"
USAGE_UNIT_HEADER = "Otari-Usage-Unit"
USAGE_UNITS_HEADER = "Otari-Usage-Units"
END_USER_BUDGET_HEADER = "Otari-End-User-Budget"
# For clients that can add a header but not a body field (Claude Code's ANTHROPIC_CUSTOM_HEADERS).
TAGS_HEADER = "Otari-Tags"
API_VERSION = "v1"
API_ROOT = f"/api/{API_VERSION}"
# Base only: OTel exporters append /otlp/v1/traces and the other signal paths.
OTLP_ROOT = "/otlp"
OTARI_ENV_PREFIX = "OTARI_"
# Instance names a providers entry may not take: ``otari`` prefixes gateway-run tools and ``hosted``
# is a hosted edition's catalog namespace.
HOSTED_OFFERING_INSTANCE = "hosted"
RESERVED_PROVIDER_INSTANCE_NAMES: frozenset[str] = frozenset({"otari", HOSTED_OFFERING_INSTANCE})

MESSAGES_API_VALUES = ("completions", "responses")

OTARI_CONFIG_YAML_ENV = "OTARI_CONFIG_YAML"
OTARI_CONFIG_B64_ENV = "OTARI_CONFIG_B64"
# The variable replaces the file's block whole rather than merging per entry.
JSON_ENV_FIELDS = ("hosted_providers", "provider_supported_countries", "automatic_routing")
# Read sites still consult otari_env(), so load_config bridges YAML-set values into the environment
# or they would be silently ignored.
ENV_BRIDGED_FIELDS = (
    "sandbox_url",
    "guardrails_url",
    "guardrail_thread_pool_size",
    "tools_header",
    "sandbox_purpose_hint",
    "sandbox_session_image",
    "sandbox_allowed_session_images",
    "sandbox_provider",
    "code_execution_executor",
    "web_search_url",
    "web_search_purpose_hint",
    "web_search_engines",
    "web_search_max_results",
    "web_search_extract",
    "web_search_allow_private_hosts",
    "mcp_private_hosts",
    "web_search_default_tool",
    "web_fetch_default_tool",
    "web_search_max_calls",
    "provider_allow_private_hosts",
)


VISION_STRATEGIES = ("describe", "ocr", "off")
MAIL_TRANSPORT_SETTINGS = ("auto", "smtp", "none")

# None of these is an any-llm provider, so they are declared under ``decision_providers`` rather
# than ``providers``.
DECISION_PROVIDERS = ("typesafe", "openrouter", "gemini", "llamacpp")
DECISION_PROVIDERS_SELF_HOSTED = ("llamacpp",)


DEFAULT_AGENT_MODEL_CANDIDATES: dict[str, str | None] = {
    "haiku": (
        "Simple, well-specified, mechanical work: find files or symbols, search, list, read and "
        "report, summarize short material. Little judgment needed."
    ),
    "sonnet": (
        "Moderate reasoning: explore several files and connect what they do, make a contained code "
        "change, follow a plan with clear constraints, write tests for known behavior."
    ),
    "opus": (
        "Hard reasoning: architecture or design choices, subtle or cross-cutting bugs, ambiguous or "
        "underspecified goals, large refactors, security-sensitive changes."
    ),
}
"""The models a subagent may be sent to unless ``agent_recommender_candidates`` says otherwise.

Claude Code's own aliases, so each follows the current generation without an edit.
"""

MAX_AGENT_MODEL_CANDIDATES = 255
"""The most options a choice question takes, so a longer list fails at startup, not per request."""


def validate_agent_recommender_candidates(candidates: dict[str, str | None]) -> None:
    if len(candidates) < 2:
        msg = "agent_recommender_candidates needs at least two models to choose between."
        raise ValueError(msg)
    if len(candidates) > MAX_AGENT_MODEL_CANDIDATES:
        msg = f"agent_recommender_candidates may name at most {MAX_AGENT_MODEL_CANDIDATES} models."
        raise ValueError(msg)
    if any(not name.strip() for name in candidates):
        msg = "agent_recommender_candidates must not have an empty model name."
        raise ValueError(msg)


def validate_decision_provider_entry(name: str, entry: Any) -> None:
    if not name or ":" in name or "/" in name:
        msg = f"decision provider name '{name}' must be non-empty and must not contain ':' or '/'."
        raise ValueError(msg)
    if name in RESERVED_PROVIDER_INSTANCE_NAMES:
        msg = f"decision provider name '{name}' is reserved."
        raise ValueError(msg)
    if not isinstance(entry, dict):
        msg = f"decision_providers.{name} must be a mapping."
        raise ValueError(msg)
    provider = entry.get("provider") or name
    if provider not in DECISION_PROVIDERS:
        msg = (
            f"decision_providers.{name}.provider '{provider}' is not a supported decision provider "
            f"(one of: {', '.join(DECISION_PROVIDERS)})."
        )
        raise ValueError(msg)
    self_hosted = provider in DECISION_PROVIDERS_SELF_HOSTED
    api_key, api_base = entry.get("api_key"), entry.get("api_base")
    if not api_key and not self_hosted:
        msg = f"decision_providers.{name}.api_key is required for provider '{provider}'."
        raise ValueError(msg)
    if not api_base and self_hosted:
        msg = f"decision_providers.{name}.api_base is required for provider '{provider}'."
        raise ValueError(msg)
    if api_base is not None:
        try:
            scheme = urlsplit(str(api_base).strip()).scheme.lower()
        except ValueError:
            scheme = ""
        # Plain http only for a keyless self-hosted server, such as a llama-server on the same host.
        if scheme != "https" and not (scheme == "http" and self_hosted and not api_key):
            msg = f"decision_providers.{name}.api_base must use https when it carries an api_key."
            raise ValueError(msg)
    timeout = entry.get("timeout")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
        msg = f"decision_providers.{name}.timeout must be a number of seconds greater than 0."
        raise ValueError(msg)


class _NonScalarField(Exception): ...


# Listed by hand because any-llm declares a credential variable for each although they run without a
# key.
KEYLESS_SELF_HOSTED_PROVIDERS = frozenset({"cascadia", "llamacpp", "lmstudio", "otari", "vllm"})


def _is_keyless(provider_type: str) -> bool:
    return provider_type in KEYLESS_SELF_HOSTED_PROVIDERS or provider_credential_env_names(provider_type) == ()


def hosted_provider_name_problem(name: str, provider: str) -> str | None:
    """A reserved name never may; another implementation's name is refused so a request for
    ``anthropic:...`` never reaches an OpenAI endpoint.
    """
    if name in RESERVED_PROVIDER_INSTANCE_NAMES:
        return "is reserved; give the provider a name of its own"
    if name == provider:
        return None
    if not name or name != name.strip():
        return "must not be blank or carry surrounding spaces"
    if len(name) > 64:
        return "must be at most 64 characters"
    if ":" in name or "/" in name:
        return "must not contain ':' or '/'"
    if name in {member.value for member in LLMProvider} or name in PROVIDER_TYPE_ALIASES:
        return "names another provider"
    return None


REGION_SEPARATOR = "@"
_REGION_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")


def region_slug_problem(slug: str) -> str | None:
    if _REGION_SLUG.fullmatch(slug) is None:
        return "must be 1 to 32 lower-case letters, digits or hyphens, starting with a letter or digit"
    return None


def region_instance(name: str, region: str | None) -> str:
    return name if region is None else f"{name}{REGION_SEPARATOR}{region}"


def hosted_key_optional(provider_type: str, api_base: str | None) -> bool:
    return _is_keyless(provider_type) or bool(api_base and api_base.strip())


def provider_credential_env_names(provider_type: str) -> tuple[str, ...] | None:
    """Keyless ollama and llamafile declare the literal "None" and Vertex AI an empty name; None
    means the provider cannot be inspected.
    """
    try:
        declared = AnyLLM.get_provider_class(provider_type).ENV_API_KEY_NAME
    except (AnyLLMError, ImportError, AttributeError) as exc:
        logger.debug("no credential env var known for provider type %r: %s", provider_type, exc)
        return None
    if not declared or declared == "None":
        return ()
    candidates = (part.strip() for chunk in declared.split("/") for part in chunk.split(" and "))
    return tuple(candidate for candidate in candidates if candidate)


class RateLimitRule(BaseModel):
    """One limit from ``rate_limits``, counted separately for each deployment, API key, user or model.

    ``per: key`` counts each API key on its own; a request with no key (the
    master key, a dashboard session) is not limited by it. ``per: user`` counts
    the user a request is billed to, so a service key's end users each get their
    own count. ``per: deployment`` is one count shared by every request.

    ``per: model`` counts each model in ``models`` on its own, whichever policy,
    alias or direct call reaches it. It is checked when an attempt is about to
    call the model rather than at admission, so a routing policy skips a full
    model and tries its next candidate; a request with no candidate left is
    refused.

    ``per: budget`` is one count for every user on the same budget, such as all
    of a service key's end users on one feature's budget; ``budgets`` narrows it
    to those budgets.

    ``mode: report`` counts the same way and never refuses: a request over the
    limit is served, and the response names the rule in
    ``Otari-Rate-Limit-Exceeded``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="Names the rule in a 429's detail and in the counter's key. Unique across rate_limits.",
    )
    per: Literal["deployment", "key", "user", "model", "budget"] = Field(description="What one count is shared by.")
    models: list[str] | None = Field(
        default=None,
        description=(
            "The models a `per: model` rule limits, each as instance:model (the provider instance the "
            "model is called through, then the model), each counted on its own. Required there and "
            "refused on any other rule."
        ),
    )
    budgets: list[str] | None = Field(
        default=None,
        description=(
            "The budget IDs a `per: budget` rule counts, each on its own; unset counts every budget. "
            "Refused on any other rule."
        ),
    )
    mode: Literal["enforce", "report"] = Field(
        default="enforce",
        description=(
            "'enforce' (the default) refuses a request over the limit with 429. 'report' counts the same way "
            "but serves the request, naming the rule in the Otari-Rate-Limit-Exceeded response header, so a "
            "limit can be watched before it is enforced."
        ),
    )
    rpm: int | None = Field(default=None, ge=1, description="Requests per minute.")
    tpm: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Tokens per minute, counted on what each request used; see tpm_admission for how a request is admitted."
        ),
    )
    tpm_admission: Literal["used", "estimate"] = Field(
        default="used",
        description=(
            "How a tpm limit admits a request. 'used' (the default) admits a request while the "
            "minute's tokens are under the limit and counts what it used once it completes, as "
            "LiteLLM does. 'estimate' holds the request's estimate (prompt plus max output, or "
            "budget_estimate_default_output_tokens) while it runs and refuses it when that does not "
            "fit, which is how providers count their own quotas: use it for a limit meant to stay "
            "under one."
        ),
    )
    max_concurrent: int | None = Field(default=None, ge=1, description="Requests in flight at once.")
    lease_sec: float = Field(
        default=900.0,
        gt=0,
        description=(
            "How long a max_concurrent slot is held at most. A slot is given back when its response "
            "ends; this bounds what a process that dies mid-request keeps."
        ),
    )

    @model_validator(mode="after")
    def _requires_a_limit(self) -> "RateLimitRule":
        if self.rpm is None and self.tpm is None and self.max_concurrent is None:
            msg = f"rate limit rule '{self.name}' sets none of rpm, tpm or max_concurrent"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _budgets_belong_to_per_budget(self) -> "RateLimitRule":
        if self.budgets is not None and self.per != "budget":
            msg = f"rate limit rule '{self.name}' sets budgets, which only a per: budget rule reads"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _models_belong_to_per_model(self) -> "RateLimitRule":
        if self.per != "model":
            if self.models is not None:
                msg = f"rate limit rule '{self.name}' sets models, which only a per: model rule reads"
                raise ValueError(msg)
            return self
        if not self.models:
            msg = f"rate limit rule '{self.name}' is per: model and names no models"
            raise ValueError(msg)
        self.models = [_canonical_model(self.name, entry) for entry in self.models]
        return self


def _canonical_model(rule_name: str, entry: str) -> str:
    """Split at whichever delimiter comes first, since a model id may contain the other
    (together:meta-llama/Llama-3.3-70B).
    """
    text = entry.strip()
    positions = [index for index in (text.find(":"), text.find("/")) if index != -1]
    split_at = min(positions) if positions else -1
    instance, model = (text[:split_at], text[split_at + 1 :]) if split_at != -1 else ("", "")
    if not instance or not model:
        msg = f"rate limit rule '{rule_name}' names '{entry}'; write a model as instance:model"
        raise ValueError(msg)
    return f"{instance}:{model}"


class SandboxEnvironmentConfig(BaseModel):
    """How the environment listing describes one sandbox image: what it contains and how big it is."""

    model_config = ConfigDict(extra="forbid")

    label: str | None = Field(default=None, max_length=100, description="Display name, such as 'Python data'.")
    description: str | None = Field(
        default=None, max_length=500, description="What the image contains and its size, in a sentence."
    )


class ModelCapabilityConfig(BaseModel):
    """Per-model multimodal capability override.

    any-llm exposes provider-class-level ``SUPPORTS_COMPLETION_IMAGE`` /
    ``SUPPORTS_COMPLETION_PDF`` flags, but those are set on the OpenAI-compatible
    base class and so over-report for text-only local models served behind an
    OpenAI-compatible endpoint (vLLM, llama.cpp, LM Studio). This map lets an
    operator state the truth per ``provider/model`` key so the content
    normalizer extracts files to text instead of forwarding blocks the model
    silently drops. See gateway.services.model_capabilities.
    """

    supports_image: bool = Field(
        default=False,
        description="Model can natively understand image content blocks (vision).",
    )
    supports_pdf: bool = Field(
        default=False,
        description="Model can natively understand PDF/document content blocks.",
    )


def _host_of(url: str | None) -> str:
    """``urlsplit().hostname`` lowercases and strips IPv6 brackets, the comparison form a browser
    uses.
    """
    if not url:
        return ""
    return urlsplit(url.strip()).hostname or ""


def _origin_of(url: str | None) -> str:
    """Strip any path, query or fragment so a URL with a UI path becomes a valid browser origin."""
    if not url:
        return ""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}"
    return cleaned


def _covers_host(parent: str, host: str) -> bool:
    """The boundary check keeps 'notexample.com' from passing as a subdomain of 'example.com'."""
    return host == parent or host.endswith(f".{parent}")


def _derive_webauthn_rp_id(public_host: str, ui_host: str) -> str:
    """Derive a relying-party ID from public_base_url and ui_base_url only when it is unambiguous.

    Same host or a direct parent/child pair (example.com and app.example.com) yields the shorter
    host; sibling or unrelated hosts return an empty string so startup refuses until the operator
    chooses webauthn_rp_id explicitly.
    """
    if not public_host:
        return ui_host
    if not ui_host or _covers_host(public_host, ui_host):
        return public_host
    if _covers_host(ui_host, public_host):
        return ui_host
    return ""


def _shared_parent_domain(first: str, second: str) -> str | None:
    """Narrowest multi-label domain shared by two hosts, used only as a hint in startup errors."""
    shared: list[str] = []
    for a, b in zip(reversed(first.split(".")), reversed(second.split(".")), strict=False):
        if a != b:
            break
        shared.append(a)
    if len(shared) < 2:
        return None
    return ".".join(reversed(shared))


class RelyingParty(NamedTuple):
    """Resolved once from configuration so every ceremony agrees on the ID a passkey is bound to."""

    rp_id: str
    name: str
    origins: tuple[str, ...]

    def covers(self, origin: str) -> bool:
        """The boundary check keeps 'notexample.com' from passing as a subdomain of 'example.com'."""
        host = _host_of(origin)
        return _covers_host(self.rp_id, host)


# Gotcha: fields are ordered last base first, then this class's own.
# The settings view keeps that order, so moving a base reorders it.
def _validate_bedrock_client_config(instance: str, client_args: Any, *, block: str = "providers") -> None:
    """The gateway merges it into every Bedrock client, so a misspelled option would fail each
    request with a TypeError.
    """
    config = client_args.get("config") if isinstance(client_args, dict) else None
    if config is None or isinstance(config, BotocoreConfig):
        return
    if not isinstance(config, dict):
        msg = f"{block}.{instance}.client_args.config must be a mapping of botocore Config options."
        raise ValueError(msg)
    try:
        BotocoreConfig(**config)
    except TypeError as exc:
        msg = f"{block}.{instance}.client_args.config is not a valid botocore Config: {exc}"
        raise ValueError(msg) from exc


def _default_database_url() -> str:
    """OTARI_DEFAULT_DATABASE_URL ranks below the config file, unlike OTARI_DATABASE_URL, so it
    never overrides a mounted database_url.
    """
    return otari_env("DEFAULT_DATABASE_URL") or "sqlite:///./otari.db"


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _is_origin(value: str) -> bool:
    """A browser sends only a scheme, a lowercase ASCII host and a non-default port, so an entry
    spelled any other way never matches.
    """
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return False
    host = parts.hostname
    if not host or parts.scheme not in _DEFAULT_PORTS:
        return False
    if ":" in host:
        host = f"[{host}]"
    return (
        value.isascii()
        and "*" not in host
        and port != _DEFAULT_PORTS[parts.scheme]
        # urlsplit lowercases the host and drops userinfo and an empty port, so any of those leaves a difference.
        and parts.netloc == (host if port is None else f"{host}:{port}")
        and value == f"{parts.scheme}://{parts.netloc}"
    )


class GatewayConfig(
    AuditSettings,
    RoutingSettings,
    InferenceSettings,
    BudgetSettings,
    ApiKeySettings,
    PricingSettings,
    ProviderSettings,
    FeedbackSettings,
    HealthCheckFeatureSettings,
    McpCatalogSettings,
    IdentitySettings,
    OrganizationSettings,
    ToolSettings,
    TraceSettings,
    UpdateCheckSettings,
    VectorStoreSettings,
    BaseSettings,
):
    """Gateway configuration with support for YAML files and environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="OTARI_",
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
        # An empty OTARI_<FIELD> is unset; otherwise a blank OTARI_MASTER_KEY would let an empty
        # bearer token satisfy is_valid_master_key.
        env_ignore_empty=True,
    )
    host: Annotated[str, Shown(SettingsGroup.SERVER)] = Field(
        default="0.0.0.0", description="Host to bind the server to"
    )  # noqa: S104
    port: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(default=8000, description="Port to bind the server to")
    forwarded_allow_ips: Annotated[str | None, Shown(SettingsGroup.SERVER)] = Field(
        default=None,
        description=(
            "Comma-separated addresses or networks of the proxies whose X-Forwarded-For and "
            "X-Forwarded-Proto headers `otari serve` trusts, or '*' for any peer. The per-IP sign-in "
            "and public-catalog limits key on the address these headers resolve to, so behind a "
            "proxy that is not listed every visitor shares the proxy's address. Use '*' only where "
            "the proxy is the sole path to the server. Unset leaves it to uvicorn: "
            "FORWARDED_ALLOW_IPS if set, otherwise 127.0.0.1."
        ),
    )

    database_url: Annotated[str, Shown(SettingsGroup.SERVER)] = Field(
        default_factory=_default_database_url,
        description="Database connection URL (SQLite default for local use; PostgreSQL recommended for production)",
    )
    auto_migrate: Annotated[bool, Shown(SettingsGroup.SERVER)] = Field(
        default=True,
        description="Automatically run database migrations on startup",
    )
    db_pool_size: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(
        default=10,
        ge=1,
        description="Number of persistent connections in the DB pool per worker.",
    )
    db_max_overflow: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(
        default=20,
        ge=0,
        description="Extra connections the pool can open above db_pool_size during bursts.",
    )
    db_pool_timeout: Annotated[float, Shown(SettingsGroup.SERVER)] = Field(
        default=30.0,
        ge=0,
        description="Seconds to wait for an available connection before raising TimeoutError.",
    )
    db_pool_recycle: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(
        default=1800,
        description=(
            "Recycle connections older than this many seconds, so one is never old enough to "
            "have been dropped by a managed database or the NAT in front of it without a FIN. "
            "-1 disables."
        ),
    )
    db_connect_timeout: Annotated[float, Shown(SettingsGroup.SERVER)] = Field(
        default=10.0,
        gt=0,
        description="Seconds to wait for a new database connection to be established.",
    )
    db_command_timeout: Annotated[float, Shown(SettingsGroup.SERVER)] = Field(
        default=60.0,
        ge=0,
        description=(
            "Seconds a single database statement may take, enforced client-side. Also bounds the "
            "pool's pre-ping, which is the statement that hangs when a pooled socket has gone "
            "away silently. 0 disables."
        ),
    )
    db_statement_timeout_ms: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(
        default=65000,
        ge=0,
        description=(
            "Server-side statement timeout in milliseconds, applied per connection. Backstop for "
            "db_command_timeout, which cannot fire when the client is the stuck half. Must be "
            "above db_command_timeout so the client-side timeout is the one callers normally see; "
            "0 disables."
        ),
    )
    db_log_pool_size: Annotated[int, Shown(SettingsGroup.SERVER)] = Field(
        default=5,
        ge=1,
        description=(
            "Connections reserved for the usage-log writer, separate from the request pool so "
            "metering is not starved by traffic. No overflow above this."
        ),
    )
    master_key: Annotated[str | None, SECRET] = Field(
        default=None, description="Master key for protecting management endpoints"
    )
    dashboard_session_ttl_hours: Annotated[int, OMITTED] = Field(
        default=168,
        ge=1,
        description=(
            "How long a dashboard sign-in stays valid, in hours. Signing in to the admin "
            "dashboard exchanges the master key for an HttpOnly session cookie with this "
            "lifetime; the master key itself never expires."
        ),
    )
    activation_guide: Annotated[bool, OMITTED] = Field(
        default=True,
        description=(
            "Offer the dashboard's first-request setup guide in a workspace that has not served "
            "a successful request yet. False turns the flow off for the whole deployment: the "
            "endpoints stay mounted and report every workspace ineligible, so a dashboard that "
            "is already open stops offering it too."
        ),
    )
    rate_limit_rpm: Annotated[int | None, Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default=None, ge=1, description="Maximum requests per minute per user (None disables rate limiting)"
    )
    rate_limit_store: Annotated[Literal["memory", "redis"], Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default="memory",
        description=(
            "Where rate_limit_rpm is counted: 'memory' (each process counts on its own, so N "
            "replicas admit N times the limit) or 'redis' (every replica shares one count, at "
            "rate_limit_redis_url). Needs the redis extra for 'redis'."
        ),
    )
    rate_limit_redis_url: Annotated[str | None, SECRET] = Field(
        default=None,
        description=(
            "Redis URL for the 'redis' rate-limit store, e.g. 'redis://redis:6379/0' or "
            "'rediss://user:password@host:6380/0'. Required when rate_limit_store is 'redis'."
        ),
    )
    rate_limits: Annotated[list[RateLimitRule], OMITTED] = Field(
        default_factory=list,
        description=(
            "Limits on requests per minute, tokens per minute and requests in flight, each counted "
            "per deployment, per API key, per user or per model, in rate_limit_store. Applies to chat "
            "completions, messages and responses."
        ),
    )
    dashboard_login_rate_limit_per_minute: Annotated[int | None, Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default=10,
        ge=1,
        description=(
            "Maximum calls per client IP per minute to the app's unauthenticated "
            "surfaces (None disables this limit), counted in three separate budgets of "
            "this size: failed POST /api/v1/auth/session attempts (a correct master "
            "key is never throttled there); every call to the signup, resend "
            "verification, password-reset request, OAuth and public invitation routes, "
            "counted whether they succeed or fail; and failed email verifications, "
            "whose password check would otherwise be open to guessing. Reset-confirm "
            "is not counted, since its token is the whole proof. Separate from "
            "rate_limit_rpm, which is keyed to authenticated users and does not cover "
            "any of these pre-auth paths."
        ),
    )
    public_catalog_rate_limit_per_minute: Annotated[int | None, Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default=60,
        ge=1,
        description=(
            "Maximum anonymous reads per client IP per minute of GET /api/v1/catalog/models and its "
            "detail while public_catalog is on (None disables this limit). A signed-in caller "
            "or an API key is never counted here. Its own budget rather than "
            "dashboard_login_rate_limit_per_minute's, because a visitor browsing a catalog "
            "reads it faster than anyone should be trying a password."
        ),
    )
    cors_allow_origins: Annotated[list[str], Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default_factory=list, description="Allowed CORS origins (empty list disables CORS)"
    )
    cors_inference_origins: Annotated[list[str], Shown(SettingsGroup.RATE_LIMITING)] = Field(
        default_factory=list,
        description=(
            "Origins whose pages may call the model and web tool endpoints from a browser with an API key, "
            "and exchange or revoke an OAuth app token, or '*' for any. "
            "Never with credentials, and no other route: the dashboard's origin belongs in cors_allow_origins."
        ),
    )
    enable_metrics: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=False,
        description="Enable Prometheus metrics endpoint at /metrics",
    )
    metrics_require_api_key: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=False,
        description=(
            "Serve /metrics only to the master key or an API key holding the metrics:read scope, "
            "sent as a bearer token. Off by default, which answers anyone who can reach the port."
        ),
    )
    accept_incoming_trace_context: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=False,
        description=(
            "Honor incoming OpenTelemetry context propagation headers. The default "
            "propagator uses W3C Trace Context (traceparent/tracestate); the "
            "OTEL_PROPAGATORS environment variable controls the configured set. "
            "Disabled by default: the headers are unauthenticated (the middleware "
            "runs before route auth) and, once enabled, let any caller pick the "
            "trace id, parent span id, and sampling flag that reach the operator's "
            "collector. Enable only for backend/service-to-service deployments "
            "where callers are trusted, ideally behind a proxy that strips these "
            "headers from untrusted edges."
        ),
    )
    enable_docs: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=True,
        description="Enable FastAPI docs endpoints (/docs, /redoc, /openapi.json). Enabled by default.",
    )
    docs_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Where this deployment's documentation lives, as an absolute http(s) URL "
            "(e.g. 'https://docs.example.com/'). Unset, the dashboard's Documentation links "
            "open https://docs.otari.ai/. Set it to retarget those links at a documentation "
            "site of the deployment's own."
        ),
    )
    terms_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Where this deployment's terms of service live, as an absolute http(s) URL "
            "(e.g. 'https://otari.ai/terms'). Unset, the account menu shows no terms row: a "
            "deployment nobody wrote terms for has none to point at, which is the ordinary "
            "case for a self-hosted gateway. Set it and the row appears. A link target an "
            "operator configured, held to the same bar as docs_url."
        ),
    )
    privacy_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Where this deployment's privacy notice lives, as an absolute http(s) URL "
            "(e.g. 'https://otari.ai/privacy'). Unset, the account menu's Data & Privacy row "
            "stays disabled with the reason it carries today, which is honest for a gateway "
            "that stores its data locally and reports nothing outward. Set it and the row "
            "becomes a link to the notice. A link target an operator configured, held to the "
            "same bar as docs_url."
        ),
    )
    site_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Where this deployment's public website lives, as an absolute http(s) URL "
            "(e.g. 'https://otari.ai/'). Set, the logo on the pages a visitor reaches "
            "without an account (the sign-in pages and the public model catalog) links to it; "
            "unset, it links to the catalog where one is published, and is not a link "
            "otherwise. A link target an operator configured, held to the same bar as docs_url."
        ),
    )
    ui_base_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Where a browser reaches this deployment's user interface: an absolute http(s) URL "
            "with no trailing slash (e.g. 'https://otari.example.com/ui'). Unset, public_base_url "
            "answers for it. Set it when an edge serves the interface from an origin or path this "
            "process does not answer on."
        ),
    )
    webauthn_rp_id: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "The WebAuthn relying-party ID passkeys registered here are bound to: a bare "
            "domain with no scheme, port or path (e.g. 'otari.example.com'). Defaults to "
            "the host of public_base_url. Set it explicitly to bind passkeys to a parent "
            "domain of the one serving the dashboard (an 'example.com' passkey works on "
            "'otari.example.com', but not the reverse). Changing it invalidates every "
            "passkey already registered, because an authenticator scopes what it stored "
            "to the ID it stored it under."
        ),
    )
    webauthn_rp_name: Annotated[str, OMITTED] = Field(
        default="otari",
        description=(
            "The human-readable relying-party name an authenticator shows while a passkey "
            "is being created, and files it under afterwards. Cosmetic: nothing verifies it."
        ),
    )
    passkeys_enabled: Annotated[bool, OMITTED] = Field(
        default=True,
        description=(
            "Whether this deployment offers passkeys at all. False takes every passkey route out of "
            "the API (they answer 404, not 503), publishes no 'passkey' sign-in method, reports "
            "passkeys_ready and passkeys_enabled as false so the dashboard hides its passkey page, "
            "and skips the relying-party checks at startup, so leftover webauthn_* settings are "
            "inert. Passkeys already registered stay in the database untouched and work again if "
            "this is turned back on."
        ),
    )
    webauthn_allowed_origins: Annotated[list[str], OMITTED] = Field(
        default_factory=list,
        description=(
            "Origins a passkey ceremony may be performed from, each with a scheme and no "
            "trailing slash (e.g. 'https://otari.example.com'). Defaults to public_base_url "
            "alone. Set this only when more than one origin serves the dashboard under one "
            "relying-party ID; every entry must be the relying-party ID or a subdomain of it, "
            "which is checked at startup."
        ),
    )
    oauth_google_client_id: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "The Google OAuth client ID dashboard sign-in uses. Set this and "
            "oauth_google_client_secret to offer 'Sign in with Google'; with either missing, the "
            "provider is absent from the sign-in screen rather than offered and then refused. "
            "public_base_url has to be set too, because the redirect URI is derived from it."
        ),
    )
    oauth_google_client_secret: Annotated[str | None, SECRET] = Field(
        default=None,
        description="The Google OAuth client secret paired with oauth_google_client_id.",
    )
    oauth_github_client_id: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "The GitHub OAuth client ID dashboard sign-in uses. Set this and "
            "oauth_github_client_secret to offer 'Sign in with GitHub'; with either missing, the "
            "provider is absent from the sign-in screen rather than offered and then refused. "
            "public_base_url has to be set too, because the redirect URI is derived from it."
        ),
    )
    oauth_github_client_secret: Annotated[str | None, SECRET] = Field(
        default=None,
        description="The GitHub OAuth client secret paired with oauth_github_client_id.",
    )
    mail_transport: Annotated[str, Shown(SettingsGroup.MAIL)] = Field(
        default="auto",
        description=(
            "Which transport delivers outgoing mail: 'auto' (default) uses SMTP when "
            "smtp_host and mail_from_email are both set and sends nothing otherwise, "
            "'smtp' requires them and refuses to start without them, and 'none' turns "
            "mail off even where SMTP is configured."
        ),
    )
    public_base_url: Annotated[str | None, Shown(SettingsGroup.MAIL)] = Field(
        default=None,
        description=(
            "This deployment's own externally-reachable URL, for example "
            "'https://otari.example.com'. It has to be absolute and carry no query string, "
            "fragment or whitespace, and it is refused at startup otherwise. Write it with no "
            "trailing slash. Every absolute URL naming this deployment is built from it, which "
            "covers the links in outgoing email, the redirect URI a provider returns a browser "
            "to, and the WebAuthn relying-party ID a passkey is bound to."
        ),
    )
    smtp_host: Annotated[str | None, Shown(SettingsGroup.MAIL)] = Field(
        default=None,
        description=(
            "SMTP server host for outgoing mail. Unset disables mail entirely under the default 'auto' transport."
        ),
    )
    smtp_port: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=587, ge=1, le=65535, description="SMTP server port."
    )
    smtp_user: Annotated[str | None, SECRET] = Field(
        default=None, description="SMTP username, if the server requires auth."
    )
    smtp_password: Annotated[str | None, SECRET] = Field(
        default=None, description="SMTP password, if the server requires auth."
    )
    smtp_tls: Annotated[bool, Shown(SettingsGroup.MAIL)] = Field(
        default=True, description="Use STARTTLS when connecting to the SMTP server."
    )
    mail_from_email: Annotated[str | None, Shown(SettingsGroup.MAIL)] = Field(
        default=None,
        description=(
            "The 'From' address on outgoing mail. Required, alongside smtp_host, before the "
            "default 'auto' transport sends anything over SMTP."
        ),
    )
    mail_from_name: Annotated[str, Shown(SettingsGroup.MAIL)] = Field(
        default="Otari", description="The 'From' display name on outgoing mail."
    )
    invitation_expiry_hours: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=168,
        ge=1,
        description="How long an organization invitation stays acceptable, in hours (default 7 days).",
    )
    open_signup: Annotated[bool, OMITTED] = Field(
        default=False,
        description=(
            "Whether an unknown address may create an account with its own organization and "
            "workspace. It applies to POST /api/v1/auth/signup and to a first OAuth sign-in. "
            "False (the default) limits both to an address an organization still wants: an active member, "
            "or an invitee with a pending invitation. A single-tenant "
            "deployment needs this, because otherwise anyone who can reach the dashboard can "
            "register. True suits a deployment that serves many tenants. The signup form also "
            "requires mail, because a new account cannot sign in until its address is verified. "
            "An OAuth sign-in does not require mail, because the provider has already verified "
            "the address. Enabling it puts tenant creation on an unauthenticated route: the per-IP throttle "
            "that guards the public auth routes is the only bound on it, and nothing yet expires "
            "the organization an unverified signup leaves behind, so run it behind whatever edge "
            "controls the deployment has."
        ),
    )
    email_verification_expiry_hours: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=48,
        ge=1,
        description="How long an email-verification link stays acceptable, in hours.",
    )
    password_reset_expiry_hours: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=2,
        ge=1,
        description="How long a password-reset link stays acceptable, in hours.",
    )
    providers: Annotated[dict[str, dict[str, Any]], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Pre-configured provider credentials, keyed by instance name. The key is "
            "normally the any-llm implementation (e.g. 'openai'); to run multiple "
            "instances of one implementation (e.g. real OpenAI plus a self-hosted "
            "OpenAI-compatible backend), give each a distinct instance name and set "
            "'provider_type' to the underlying implementation. An optional 'models' "
            "list declares model ids for instances whose backend has no /api/v1/models."
        ),
    )
    aliases: Annotated[dict[str, str], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Model name aliases (display name -> target selector). A request naming an alias "
            "is routed to its target ('instance:model' or 'provider:model'), and the alias is "
            "what users see in GET /api/v1/models and in response 'model' fields, so the underlying "
            "provider/model can stay hidden. Pricing, budgets, and usage logs key on the resolved "
            "target."
        ),
    )
    routing: Annotated[RoutingConfig, OMITTED] = Field(
        default_factory=RoutingConfig,
        description=(
            "Named routing policies. A policy is a model name callers use like any other, which "
            "decides which real model serves the request ('select'), what is tried after a retryable "
            "failure ('on_failure'), and which guardrails always run. A one-target policy is an alias, "
            "so 'aliases:' remains its shorthand."
        ),
    )
    decision_providers: Annotated[dict[str, dict[str, Any]], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Upstreams served by POST /api/v1/decisions, keyed by the selector prefix callers "
            "write ('typesafe:jev-latest'). Each entry may declare a 'provider' (one of: typesafe, "
            "openrouter, gemini, llamacpp; defaults to the key), an 'api_key' (required except for llamacpp), "
            "an 'api_base' (required for llamacpp; https whenever a key is set), and a 'timeout' "
            "in seconds."
        ),
    )
    agent_recommender_candidates: Annotated[dict[str, str | None], OMITTED] = Field(
        default_factory=lambda: dict(DEFAULT_AGENT_MODEL_CANDIDATES),
        description=(
            "The models POST /api/v1/routing/recommend may send a Claude Code subagent to, as Claude Code "
            "names them, each with what it is for (or null when the name says enough). Two to 255. Defaults to "
            "Claude Code's haiku, sonnet and opus aliases."
        ),
    )
    bootstrap_api_key: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=True,
        description=(
            "Create a first-use API key on startup when no API keys exist. Left unset, a deployment that "
            "generated its own master key creates none, since its operator starts from the setup link."
        ),
    )
    bootstrap: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "Composition-root bootstrap, as a 'module:callable' selector (OTARI_BOOTSTRAP). "
            "Imported once at startup after the core adapters are bound, and called with the "
            "container so an overlay can rebind ports and contribute routers. Unset means "
            "nothing is imported. Unrelated to bootstrap_api_key."
        ),
    )
    log_writer_strategy: Annotated[str, Shown(SettingsGroup.GENERAL)] = Field(
        default="single",
        description="How usage log rows are written: 'single' (inline) or 'batch' (background).",
    )
    capture_agent_telemetry: Annotated[bool, OMITTED] = Field(
        default=True,
        description=(
            "When True (default), content-free coding-agent telemetry is stored as agent_telemetry "
            "rows: behavioral log events (tool_result, tool_decision, user_prompt, api_error) "
            "received at POST /otlp/v1/logs, and outcome-metric data points (lines of code, commits, "
            "pull requests, active time) received at POST /otlp/v1/metrics. When False, both are "
            "discarded before storage; usage capture and billing are unaffected either way. This "
            "is the deployment-wide default: an individual key can override it in either direction "
            "with its own capture_agent_telemetry (null inherits this setting)."
        ),
    )
    streaming_keepalive_interval_ms: Annotated[int, Shown(SettingsGroup.GENERAL)] = Field(
        default=15000,
        ge=0,
        description=(
            "Idle interval in milliseconds after which a streaming response emits a transport "
            "keepalive while it waits on the provider: a 'ping' event on /api/v1/messages, an SSE "
            "comment line on /api/v1/chat/completions and /api/v1/responses. Keeps an intermediary with a "
            "read timeout (Cloudflare's default Proxy Read Timeout is 125s) from severing a connection "
            "during a long time-to-first-token. Does not extend any first-chunk or failover deadline. "
            "0 disables."
        ),
    )
    model_discovery: Annotated[bool, Shown(SettingsGroup.MODELS)] = Field(
        default=True,
        description="Enable auto-discovery of models from configured providers via GET /api/v1/models",
    )
    model_cache_ttl_seconds: Annotated[int, Shown(SettingsGroup.MODELS)] = Field(
        default=300,
        ge=0,
        description="TTL in seconds for the in-memory model discovery cache (0 disables caching)",
    )
    model_discovery_timeout_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=10.0,
        gt=0,
        description=(
            "Per-provider timeout in seconds for a live model-discovery (list_models) "
            "call. Bounds how long an unreachable or slow provider can stall discovery "
            "before it is treated as failed and the declared models: fallback is used."
        ),
    )
    model_discovery_negative_ttl_seconds: Annotated[float, Shown(SettingsGroup.MODELS)] = Field(
        default=30.0,
        ge=0,
        description=(
            "How long a failed model-discovery result is remembered before that provider "
            "is dialed again, in seconds. Stops an unreachable provider from being re-tried "
            "on every request (0 disables negative caching, restoring retry-every-time). "
            "Applies to a read that dials: a provider never dialed before, or any read "
            "while model_cache_ttl_seconds is 0. Otherwise the background refresher owns "
            "the dialing and model_cache_ttl_seconds bounds how soon a recovered provider "
            "is seen again."
        ),
    )
    models_dev_metadata: Annotated[bool, Shown(SettingsGroup.MODELS)] = Field(
        default=True,
        description=(
            "Fetch the public models.dev catalog for the metadata the model listing and the "
            "dashboard's model detail show (token limits, modalities, capabilities, knowledge "
            "cutoff). Set false to disable the outbound call; the gateway then shows the "
            "metadata of the models.dev catalog bundled with it. Pricing does not depend on it."
        ),
    )
    models_dev_base_url: Annotated[str, Shown(SettingsGroup.MODELS)] = Field(
        default=MODELS_DEV_BASE_URL,
        description=(
            "Where the models.dev catalog is fetched from. The default is Mozilla AI's fork, which "
            "publishes models.dev's catalog plus the models it does not list yet. Set "
            "https://models.dev to read models.dev itself, or a mirror that serves the same paths."
        ),
    )
    models_dev_cache_ttl_seconds: Annotated[int, Shown(SettingsGroup.MODELS)] = Field(
        default=86400,
        ge=0,
        description=(
            "How often, in seconds, one worker downloads the models.dev catalog and stores it for "
            "every worker to serve (floored at 5 minutes). Above 0, the model listing, the catalog "
            "and GET /api/v1/models/metadata answer from the stored catalog instead of waiting on "
            "the download; a failed download is tried again after one minute. 0 disables caching, "
            "so every read fetches."
        ),
    )
    public_catalog: Annotated[bool, Shown(SettingsGroup.MODELS)] = Field(
        default=False,
        description=(
            "Serve GET /api/v1/catalog/models and the dashboard's Models pages to a visitor with no session or "
            "key. An anonymous read sees the configured provider instances and the hosted models, priced "
            "from the deployment list and the defaults, and nothing tenant-specific. Off by default."
        ),
    )
    files_api_enabled: Annotated[bool, Shown(SettingsGroup.FILES)] = Field(
        default=True,
        description=(
            "Serve the /api/v1/files upload and storage endpoints. This gates the API only: with it off, "
            "the file sweep still reclaims expired and deleted files, which only files_sweep_interval_sec: 0 "
            "stops. Formerly files_enabled, which is still read as a deprecated name."
        ),
    )
    files_backend: Annotated[str, Shown(SettingsGroup.FILES)] = Field(
        default="local",
        description=(
            "Blob backend for uploaded file bytes: 'local' (a directory), 's3' (boto3), or 'fsspec' "
            "(any filesystem fsspec has an implementation for, named by files_url)."
        ),
    )
    files_local_dir: Annotated[str, Shown(SettingsGroup.FILES)] = Field(
        default="./otari-files",
        description="Directory for the 'local' files backend to store uploaded bytes.",
    )
    files_s3_bucket: Annotated[str | None, OMITTED] = Field(
        default=None,
        description="Bucket name for the 's3' files backend. Required when files_backend is 's3'.",
    )
    files_s3_endpoint_url: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "S3-compatible endpoint URL for the 's3' files backend, e.g. a self-hosted MinIO "
            "instance. None uses AWS S3's default endpoint resolution (region-based)."
        ),
    )
    files_s3_region: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "AWS region for the 's3' files backend. Most self-hosted S3-compatible stores "
            "(e.g. MinIO) ignore this; it still must resolve to some value, so it defaults to "
            "'us-east-1' when unset."
        ),
    )
    files_url: Annotated[str | None, Shown(SettingsGroup.FILES)] = Field(
        default=None,
        description=(
            "Root URL for the 'fsspec' files backend, e.g. 'gcs://bucket/otari-files', "
            "'abfs://container/prefix', 's3://bucket/prefix', 'sftp://host/path' or "
            "'file:///var/lib/otari/files'. Needs the fsspec extra and the protocol's own "
            "implementation package (gcsfs, adlfs, s3fs, paramiko, ...). Required when files_backend "
            "is 'fsspec'."
        ),
    )
    files_storage_options: Annotated[dict[str, Any], SECRET] = Field(
        default_factory=dict,
        description=(
            "Keyword arguments for the fsspec implementation behind files_url: credentials, "
            "endpoint URLs, regions, project ids. Passed through untouched and never logged; "
            "most implementations also read their standard environment variables, so this "
            "can usually stay empty."
        ),
    )
    files_max_bytes: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=512 * 1024 * 1024,
        ge=1,
        description="Maximum size in bytes for a single uploaded file.",
    )
    files_workspace_max_bytes: Annotated[int | None, Shown(SettingsGroup.FILES)] = Field(
        default=1024 * 1024 * 1024,
        ge=1,
        description=(
            "Most bytes of uploads one workspace may hold at once (1 GB by default), counting files not yet "
            "deleted or expired. An upload that would go past it is refused with 413, and nothing stored is "
            "deleted. Null in the config file sets no limit."
        ),
    )
    files_workspace_max_files: Annotated[int | None, Shown(SettingsGroup.FILES)] = Field(
        default=500,
        ge=1,
        description=(
            "Most uploads one workspace may hold at once (500 by default), counting files not yet deleted or "
            "expired. An upload past it is refused with 413, and nothing stored is deleted. "
            "Null in the config file sets no limit."
        ),
    )
    files_gemini_inline_max_bytes: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=16 * 1024 * 1024,
        ge=1,
        description=(
            "Most attachment bytes, counted as sent (base64), one request to a Gemini model carries inline. "
            "Gemini caps a whole request at 20 MB, so the default leaves room for the rest of it. Past it, each "
            "further attachment is uploaded to Gemini's file storage with the key the request is served with and "
            "referenced by URI, and where Gemini refuses that upload the request is refused up front rather than "
            "by Gemini. A request that may fall back to another provider is sent as it is."
        ),
    )
    files_output_max_files: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=20,
        ge=0,
        description=(
            "Most files one code-execution call may have stored from its sandbox workspace. "
            "The same count separately bounds how many files one request may copy from a "
            "provider's own sandbox, so a request that uses both has one allowance of each. "
            "Files past a count are not stored."
        ),
    )
    files_output_max_bytes: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=64 * 1024 * 1024,
        ge=1,
        description=(
            "Total bytes one code-execution call may have stored from its sandbox workspace, across "
            "all the files it produced. The same total separately bounds what one request may copy "
            "from a provider's own sandbox. A file that would go past an allowance is not stored."
        ),
    )
    files_provider_copy_max_sec: Annotated[float, Shown(SettingsGroup.FILES)] = Field(
        default=60.0,
        gt=0,
        description=(
            "How long one request may spend copying the files a provider's own sandbox produced, "
            "across every call it makes. The copy runs before the caller sees a file id, so this "
            "is time the reply or the stream waits; a stream emits its usual keepalive meanwhile "
            "(streaming_keepalive_interval_ms). A file the limit cuts short is not stored."
        ),
    )
    files_retention_hours: Annotated[int | None, Shown(SettingsGroup.FILES)] = Field(
        default=None,
        ge=1,
        description=(
            "Stop serving files older than this many hours: expired files become inaccessible "
            "(404) and can no longer be referenced, and the file sweep then reclaims their bytes "
            "and rows. None keeps files indefinitely."
        ),
    )
    files_sweep_interval_sec: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=3600,
        ge=0,
        description=(
            "How often the background file sweep reclaims the bytes and rows of expired and "
            "deleted files. 0 disables the sweep, leaving cleanup to the operator."
        ),
    )
    files_provider_upload_enabled: Annotated[bool, Shown(SettingsGroup.FILES)] = Field(
        default=True,
        description=(
            "Upload a copy of an attached file to the provider when the provider's own code "
            "execution needs one to name it. This does not decide whether a file's contents "
            "reach the provider, which they do either way; it decides whether a copy is stored "
            "in the provider's account until it expires. When False, a request that asks the "
            "provider to run code over an attached file is refused."
        ),
    )
    provider_account_pepper: Annotated[str | None, SECRET] = Field(
        default=None,
        min_length=32,
        description=(
            "Key for the keyed digest that names the provider account a copy of an attached file "
            "is in. Without it, provider copies are off whatever files_provider_upload_enabled "
            "says. It must differ from OTARI_SECRET_KEY and the master key. Rotating it only "
            "makes the next request copy each file again."
        ),
    )
    files_provider_upload_ttl_hours: Annotated[int, Shown(SettingsGroup.FILES)] = Field(
        default=1,
        ge=1,
        le=2160,
        description=(
            "Ceiling on how long a copy uploaded to a provider may live before the provider "
            "expires it. The ceiling is the 90 days Anthropic's Files API accepts, and a copy "
            "never outlives the file it was made from. Otari reuses a copy that still has time "
            "left rather than uploading the same file again."
        ),
    )
    vision_strategy: Annotated[str, Shown(SettingsGroup.VISION)] = Field(
        default="describe",
        description=(
            "How image blocks are handled for text-only models: 'describe' (side-call a vision "
            "model, falling back to a logged drop if none is configured), 'ocr' (extract text only), "
            "or 'off' (drop with a log line)."
        ),
    )
    vision_describe_model: Annotated[str | None, Shown(SettingsGroup.VISION)] = Field(
        default=None,
        description=(
            "provider/model used to caption images for text-only target models when "
            "vision_strategy='describe'. May point at a local vision model (e.g. ollama/qwen2-vl) "
            "to keep captioning free. When unset, 'describe' falls back to a logged drop."
        ),
    )
    vision_describe_max_tokens: Annotated[int, Shown(SettingsGroup.VISION)] = Field(
        default=1024,
        gt=0,
        description=(
            "Cap on the describe model's output tokens per image. Bounds the cost and latency "
            "of the vision side-call, which is billed to the user and runs once per image (and "
            "once per page for scanned PDFs)."
        ),
    )
    model_capabilities: Annotated[dict[str, ModelCapabilityConfig], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Per-model multimodal capability overrides (provider/model -> {supports_image, "
            "supports_pdf}). Authoritative over any-llm's provider-level flags; needed for text-only "
            "local models behind OpenAI-compatible servers."
        ),
    )
    model_end_user_fields: Annotated[dict[str, EndUserField], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Per-model end-user field overrides (provider:model -> default, none, safety_identifier "
            "or user). Use when a deployment accepts a different field than its provider's default."
        ),
    )
    sandbox_url: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Base URL of the code-execution sandbox backend for otari_code_execution tools. "
            "When unset, otari_code_execution requests are rejected with 400."
        ),
    )
    guardrails_url: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Default URL of the input-guardrails service used when a request does not pass its own guardrail `url`."
        ),
    )
    guardrail_thread_pool_size: Annotated[int | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        ge=1,
        description=(
            "Threads reserved for the guardrails this gateway builds and runs itself. "
            "any-guardrail calls its vendor synchronously, so a check holds one thread for "
            "its whole deadline and the bound is what stops a hung vendor from taking the "
            "threads the rest of the process needs. Sized once, so config or environment "
            "only. Does not apply to the remote guardrails service."
        ),
    )
    organization_guardrails_need_own_credentials: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Refuse an organization's guardrail definition that leaves a credential to this deployment's "
            "environment (LAKERA_API_KEY, OPENAI_API_KEY, WATSONX_APIKEY and the like), so no organization's "
            "checks run on the operator's vendor accounts. Off, a definition may leave a credential to the "
            "environment unless it names its own endpoint. A definition stored before it was turned on stops "
            "running until it is given its credentials."
        ),
    )
    tools_header: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Per-deployment override for the purpose-hint preamble header injected ahead of "
            "gateway-managed tool hints. When unset, a built-in default header is used."
        ),
    )
    sandbox_purpose_hint: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Default purpose hint forwarded to the sandbox backend when an otari_code_execution "
            "tool entry does not supply its own."
        ),
    )
    # Not ``image``: OTARI_SANDBOX_IMAGE already names the sandbox container tag, and one variable
    # must not mean two things.
    sandbox_session_image: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        max_length=255,
        description=(
            "Sandbox image this deployment asks the code-execution backend to run "
            "(e.g. 'mzdotai/otari-sandbox-container:latest'), with sandbox_provider 'e2b' the E2B "
            "template's name or id, or with sandbox_provider 'boxd' a boxd snapshot's name. When unset, "
            "nothing is asked for and the backend runs whatever it runs by default. A workspace policy or a "
            "direct run may name a different image only if sandbox_allowed_session_images lists it."
        ),
    )
    sandbox_allowed_session_images: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Comma-separated sandbox images a workspace's code-execution policy may pin and a direct run "
            "may name as its environment (e.g. 'mzdotai/otari-sandbox-container:latest,ghcr.io/acme/sandbox:2', "
            "E2B template names with sandbox_provider 'e2b', or boxd snapshot names with sandbox_provider "
            "'boxd'). Deliberately not editable from the dashboard: it is the operator's supply-chain "
            "allow-list, and sandbox_session_image is always pinnable whether or not it appears here. "
            "When unset, a workspace may not pin an image at all."
        ),
    )
    sandbox_environments: Annotated[dict[str, SandboxEnvironmentConfig], OMITTED] = Field(
        default_factory=dict,
        description=(
            "How GET /api/v1/code/environments describes each image sandbox_session_image and "
            "sandbox_allowed_session_images offer (image -> {label, description}). An image with no entry "
            "is listed under its own name; an entry for an image neither setting offers lists nothing."
        ),
    )
    sandbox_provider: Annotated[SandboxProvider, Shown(SettingsGroup.TOOLS)] = Field(
        default=SandboxProvider.PROTOCOL,
        description=(
            "What runs the code a code-execution tool call asks for: 'protocol' (the default) speaks the "
            "published code-execution protocol to the backend at sandbox_url, which is a container the "
            "operator runs; 'e2b' drives E2B's hosted sandboxes from this process and needs no sandbox_url, "
            "only the e2b extra and E2B_API_KEY; 'boxd' does the same with boxd's isolated cloud machines, "
            "and needs the boxd extra and BOXD_API_KEY."
        ),
    )
    sandbox_container_idle_ttl_sec: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=600,
        ge=0,
        description=(
            "How long a code-execution sandbox is held after its request ends, for a request that asked to "
            "hold one by sending container: auto; the clock restarts on every use. A request that asks for "
            "nothing is never held, whatever this says, so this is the lifetime rather than the switch. 0 "
            "refuses to hold a sandbox at all, which is how a deployment behaved before container reuse existed."
        ),
    )
    sandbox_container_max_lifetime_sec: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=3600,
        ge=60,
        description=(
            "The longest a resumed sandbox may live from its first lease, whatever the idle clock says, so "
            "one conversation cannot hold a sandbox open on the provider indefinitely."
        ),
    )
    code_execution_executor: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Who runs the code a provider-native code-execution declaration asks for "
            "(Anthropic's code_execution_<date>, OpenAI's code_interpreter, the bare code_execution). "
            "'auto' (the default when unset) decides each attempt: it forwards it to the provider when that "
            "attempt's model runs the tool natively, and runs it on this gateway's sandbox otherwise, so a "
            "request written for a frontier model keeps working when the model is swapped or falls back. "
            "'otari' always runs it "
            "on the sandbox; 'provider' always forwards it. A workspace policy may pin a value and the "
            "Otari-Code-Execution header may choose one per request where the workspace has not. "
            "The explicit otari_code_execution type is always run by the gateway."
        ),
    )
    code_execution_workspace_default: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=True,
        description=(
            "Whether a workspace with no code-execution policy of its own may run code on the sandbox. "
            "False makes code execution something a workspace admin turns on."
        ),
    )
    provider_allow_private_hosts: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=True,
        description=(
            "SSRF gate: allow a provider api_base that resolves to private/loopback/reserved hosts. "
            "On by default (the opposite of the other SSRF gates) because operator-supplied api_base "
            "values are master-key gated and the home-lab / self-hosted use case depends on private "
            "endpoints. Set to false to make provider connection tests, model discovery, and the "
            f"credential write path (POST {API_ROOT}/hosted-providers and PATCH "
            f"{API_ROOT}/hosted-providers/{{provider}}) refuse an internal api_base. "
            "Chat dispatch (which dials the endpoint on every request) is not gated, so this is not a "
            "general egress control. It governs operator-supplied endpoints only: an organization's "
            "provider key, an owned provider endpoint and an organization's search key are always held "
            "to public addresses. Also settable via OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS."
        ),
    )
    provider_endpoints_enabled: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Serve provider endpoints owned by a workspace or a user, reached as '<name>:<model>' and "
            f"managed through {API_ROOT}/provider-endpoints. Off by default. Their api_base is always "
            "refused when it resolves to a private, loopback, link-local or reserved address, whatever "
            "provider_allow_private_hosts says. Also settable via OTARI_PROVIDER_ENDPOINTS_ENABLED."
        ),
    )
    # Kept per config, not as a module global, so a dropped entry's name stays reserved without
    # leaking between processes or tests.
    _provider_baseline: dict[str, dict[str, Any]] | None = PrivateAttr(default=None)

    _rate_limit_baseline: list["RateLimitRule"] | None = PrivateAttr(default=None)

    # SHA-256 hash of the master key generated on first run, so the plaintext never lives in config.
    _master_key_hash: str | None = PrivateAttr(default=None)

    def is_master_key(self, token: str) -> bool:
        """Compared as UTF-8 bytes because ``compare_digest`` raises on a non-ASCII str and a pasted
        key can hold one.
        """
        return self.master_key is not None and secrets.compare_digest(token.encode(), self.master_key.encode())

    @property
    def effective_ui_base_url(self) -> str:
        return strip_path_slashes((self.ui_base_url or "").strip()) or strip_path_slashes(
            (self.public_base_url or "").strip()
        )

    def ui_link(self, path: str) -> str:
        """A query on ``ui_base_url`` is kept on every link, joined to the page's own query and
        placed before its fragment.
        """
        base = self.effective_ui_base_url
        if not base:
            return path
        location, _, query = base.partition("?")
        location = location.rstrip("/")
        if not query:
            return f"{location}{path}"
        before, hash_mark, route = path.partition("#")
        joiner = "&" if "?" in before else "?"
        return f"{location}{before}{joiner}{query}{hash_mark}{route}"

    @property
    def effective_mail_transport(self) -> str:
        """Reports what a send would use, not what was asked: an explicit smtp missing its settings
        reports none.
        """
        configured = self.mail_transport.strip().lower()
        if configured == "none":
            return configured
        return "smtp" if self.smtp_host and self.mail_from_email else "none"

    @property
    def mail_enabled(self) -> bool:
        return self.effective_mail_transport != "none"

    @property
    def federation_enabled(self) -> bool:
        return bool(self.federation_issuers) or self.federation_member_rules

    @property
    def mail_ready(self) -> bool:
        """Every message links back to this deployment, so public_base_url must be set too."""
        return self.mail_enabled and bool(self.public_base_url)

    @property
    def missing_mail_settings(self) -> tuple[str, ...]:
        configured = self.mail_transport.strip().lower()
        if configured == "none":
            return ("mail_transport",)

        missing: list[str] = []
        if configured in {"auto", "smtp"}:
            if not self.smtp_host:
                missing.append("smtp_host")
            if not self.mail_from_email:
                missing.append("mail_from_email")
        if not self.public_base_url:
            missing.append("public_base_url")
        return tuple(missing)

    def oauth_client_credentials(self, provider: str) -> tuple[str, str] | None:
        """Half a pair, or no public_base_url, reads as unconfigured: the redirect URI derives from
        it and the provider exchange would fail.
        """
        if not self.public_base_url:
            return None
        client_id = getattr(self, f"oauth_{provider}_client_id", None)
        client_secret = getattr(self, f"oauth_{provider}_client_secret", None)
        if not client_id or not client_secret:
            return None
        return client_id, client_secret

    @property
    def oauth_providers(self) -> tuple[str, ...]:
        return tuple(sorted(name for name in OAUTH_PROVIDERS if self.oauth_client_credentials(name) is not None))

    @property
    def webauthn_relying_party(self) -> RelyingParty | None:
        """Never derive the ID from the attacker-controlled ``Host`` header; it is webauthn_rp_id
        or, once, derived from public_base_url and ui_base_url.
        """
        if not self.passkeys_enabled:
            return None
        # Lowercased to match ``_host_of``; domains are case-insensitive and a mixed-case rp_id
        # would fail ``covers`` against the origin host.
        rp_id = (self.webauthn_rp_id or "").strip().lower() or _derive_webauthn_rp_id(
            _host_of(self.public_base_url), _host_of(self.ui_base_url)
        )
        if not rp_id:
            return None
        origins = tuple(origin.strip().rstrip("/") for origin in self.webauthn_allowed_origins if origin.strip())
        if not origins:
            default_origins: list[str] = []
            for raw_url in (self.public_base_url, self.ui_base_url):
                origin = _origin_of(raw_url)
                if origin and origin not in default_origins:
                    default_origins.append(origin)
            if not default_origins:
                # An explicit rp_id with no address has no safe expected_origin, since defaulting to
                # https://{rp_id} would guess the scheme and port.
                return None
            origins = tuple(default_origins)
        return RelyingParty(rp_id=rp_id, name=self.webauthn_rp_name, origins=origins)

    @property
    def webauthn_enabled(self) -> bool:
        return self.webauthn_relying_party is not None

    def provider_instance_type(self, instance: str) -> str:
        """Unknown instance names are returned unchanged so the caller's own resolution surfaces the
        error.
        """
        entry = self.providers.get(instance)
        if isinstance(entry, dict):
            declared = entry.get("provider_type")
            if isinstance(declared, str) and declared:
                return PROVIDER_TYPE_ALIASES.get(declared, declared)
        return instance

    def provider_pricing_implementation(self, instance: str) -> str | None:
        """``*-compatible`` yields None because it names a wire protocol; pricing a self-hosted
        endpoint as OpenAI would charge OpenAI's list rate.
        """
        entry = self.providers.get(instance)
        if not isinstance(entry, dict):
            return None
        declared = entry.get("provider_type")
        if not isinstance(declared, str) or not declared or declared in PROVIDER_TYPE_ALIASES:
            return None
        return declared

    def resolve_alias(self, name: str) -> str | None:
        target = self.aliases.get(name)
        return target if isinstance(target, str) and target else None

    def validate_alias(
        self,
        name: str,
        target: str,
        *,
        alias_names: Container[str] | None = None,
        hosted_implementation: Callable[[str], str | None] | None = None,
        own_prefixes: Container[str] = frozenset(),
    ) -> None:
        """Alias lookup runs before selector resolution, so a name with ``:`` or ``/`` would
        silently reroute requests for a real provider:model.
        """
        known_aliases: Container[str] = self.aliases if alias_names is None else alias_names

        if not name:
            msg = "alias name must not be empty."
            raise ValueError(msg)
        if ":" in name or "/" in name:
            msg = f"alias name '{name}' must not contain ':' or '/' (it would shadow a real model selector)."
            raise ValueError(msg)
        if name in self.providers:
            msg = f"alias '{name}' collides with a configured provider instance name."
            raise ValueError(msg)
        if not isinstance(target, str) or not target:
            msg = f"aliases.{name} must be a non-empty target selector string."
            raise ValueError(msg)
        colon, slash = target.find(":"), target.find("/")
        cut = colon if colon != -1 and (slash == -1 or colon < slash) else slash
        if cut <= 0 or cut == len(target) - 1:
            msg = f"aliases.{name} target '{target}' must be of the form 'instance:model' or 'provider:model'."
            raise ValueError(msg)
        prefix = target[:cut]
        if prefix in self.providers or prefix in own_prefixes:
            return
        # The caller passes in a hosted provider's name because configuration is validated before
        # the database is read.
        if hosted_implementation is not None and hosted_implementation(prefix) is not None:
            return
        # No PROVIDER_TYPE_ALIASES here: request-time routing splits the selector through any-llm,
        # which knows no alias mapping.
        try:
            LLMProvider(prefix)
        except ValueError as exc:
            # An alias resolves by its whole name, so one named like a provider never captures that
            # provider's selectors, whichever workspace it is in.
            if prefix in known_aliases:
                msg = f"aliases.{name} target '{target}' points at another alias; alias chaining is not supported."
                raise ValueError(msg) from exc
            msg = (
                f"aliases.{name} target '{target}' prefix '{prefix}' is neither a configured "
                "provider instance nor a known provider implementation."
            )
            raise ValueError(msg) from exc

    def validate_declared_access(self) -> None:
        if not self.federation_enabled:
            return
        setting = "federation_issuers" if self.federation_issuers else "federation_member_rules"
        if not (otari_env("SECRET_KEY") or "").replace(",", " ").strip():
            msg = (
                f"{setting} is set, but OTARI_SECRET_KEY is not; it signs the access tokens "
                "POST /api/v1/oauth/token issues. Set OTARI_SECRET_KEY (generate one with "
                f"`otari gen-secret-key`) or clear {setting}"
            )
            raise ValueError(msg)
        if not self.federation_audiences:
            msg = (
                f"{setting} is set, but federation_audiences names no audience; an identity token must name "
                "an audience this deployment answers to, or a token minted for another service at the same "
                f"issuer would authenticate here. Set federation_audiences or clear {setting}"
            )
            raise ValueError(msg)

    def _hosted_implementations(self) -> dict[str, str]:
        return {name: entry.provider for name, entry in self.hosted_provider_entries().items()}

    def validate_aliases(self) -> None:
        hosted = self._hosted_implementations()
        for name, target in self.aliases.items():
            self.validate_alias(name, target, hosted_implementation=hosted.get)

    def validate_routing_policies(self) -> None:
        """Validation runs even when routing.enabled is false, since a disabled block is config
        someone will re-enable.
        """
        alias_names = set(self.aliases)
        policy_names = set(self.routing.policies)
        hosted = self._hosted_implementations()

        for name, spec in self.routing.policies.items():
            where = f"routing.policies.{name}"
            if not name:
                msg = "routing policy name must not be empty."
                raise ValueError(msg)
            if ":" in name or "/" in name:
                msg = (
                    f"routing policy name '{name}' must not contain ':' or '/' (it would shadow a real model selector)."
                )
                raise ValueError(msg)
            if name in self.providers:
                msg = f"routing policy '{name}' collides with a configured provider instance name."
                raise ValueError(msg)
            if name in alias_names:
                msg = (
                    f"routing policy '{name}' collides with the alias of the same name "
                    f"(aliases.{name} -> '{self.aliases[name]}'). Both claim the same model name for "
                    "callers, so one would be dead config. Rename the policy, or delete the alias and "
                    "express it as the policy's default target."
                )
                raise ValueError(msg)

            chainable = alias_names | policy_names
            for selector in spec.static_selectors():
                try:
                    self.validate_alias(
                        name,
                        selector,
                        alias_names=chainable,
                        hosted_implementation=hosted.get,
                    )
                except ValueError as exc:
                    detail = str(exc).replace(f"aliases.{name}", f"{where}", 1)
                    raise ValueError(detail) from exc

            if spec.default_target in spec.on_failure:
                msg = (
                    f"{where}: '{spec.default_target}' is both the default target and an on_failure "
                    "entry. Retrying the candidate that just failed cannot help; remove it from on_failure."
                )
                raise ValueError(msg)

            self._warn_on_policy_name_shadowing_a_model(name, where)

    def _warn_on_policy_name_shadowing_a_model(self, name: str, where: str) -> None:
        """Only declared ``models`` lists are checked, since the full set a provider serves is
        discovered asynchronously.
        """
        for instance, entry in self.providers.items():
            declared = entry.get("models") if isinstance(entry, dict) else None
            if isinstance(declared, list) and name in declared:
                logger.warning(
                    "%s shadows model '%s' declared by provider instance '%s'. Requests naming '%s' will "
                    "route through the policy, not the model, including for pricing and budget "
                    "attribution. This will be refused in a future release; rename the policy now.",
                    where,
                    name,
                    instance,
                    name,
                )
                return

    def validate_provider_instances(self) -> None:
        for instance, entry in self.providers.items():
            # The selector splits on the first ``:`` or ``/``, so an instance name containing either
            # would be unreachable.
            if ":" in instance or "/" in instance:
                msg = f"provider instance name '{instance}' must not contain ':' or '/'."
                raise ValueError(msg)
            if instance in RESERVED_PROVIDER_INSTANCE_NAMES:
                msg = (
                    f"provider instance name '{instance}' is reserved: 'otari' prices the gateway's own tools "
                    "and 'hosted' names a deployment-owned offering."
                )
                raise ValueError(msg)
            if not isinstance(entry, dict):
                continue
            declared = entry.get("provider_type")
            impl = instance
            if isinstance(declared, str) and declared:
                impl = PROVIDER_TYPE_ALIASES.get(declared, declared)
                try:
                    LLMProvider(impl)
                except ValueError as exc:
                    msg = f"providers.{instance}.provider_type '{declared}' is not a known provider implementation."
                    raise ValueError(msg) from exc
            if impl == LLMProvider.BEDROCK.value:
                _validate_bedrock_client_config(instance, entry.get("client_args"))
            models = entry.get("models")
            if models is not None and not (isinstance(models, list) and all(isinstance(m, str) for m in models)):
                msg = f"providers.{instance}.models must be a list of model id strings."
                raise ValueError(msg)
            max_retries = entry.get("max_retries")
            if max_retries is not None and (
                isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0
            ):
                msg = f"providers.{instance}.max_retries must be a non-negative integer."
                raise ValueError(msg)
            messages_api = entry.get("messages_api")
            if messages_api is not None and messages_api not in MESSAGES_API_VALUES:
                msg = f"providers.{instance}.messages_api must be one of: {', '.join(MESSAGES_API_VALUES)}."
                raise ValueError(msg)
            if not entry:
                self._warn_on_uncredentialed_bare_entry(instance)

    def validate_hosted_providers(self) -> None:
        """A hosted provider is served on its own credential, never on the provider's environment
        variable.
        """
        entries = self.hosted_provider_entries()
        for name, entry in entries.items():
            if (problem := hosted_provider_name_problem(name, entry.provider)) is not None:
                msg = f"hosted_providers.{name}: the name {problem}."
                raise ValueError(msg)
            if entry.api_key is None and not hosted_key_optional(entry.provider, entry.api_base):
                msg = (
                    f"hosted_providers.{name}.api_key is required: {entry.provider} needs a key. "
                    "Reference it as ${VAR} rather than writing it into the file."
                )
                raise ValueError(msg)
            if entry.provider == LLMProvider.BEDROCK.value:
                _validate_bedrock_client_config(name, entry.client_args, block="hosted_providers")

    def _warn_on_uncredentialed_bare_entry(self, instance: str) -> None:
        """A bare ``openai:`` is likely a truncated YAML edit but only warns, since the credential
        may reach any-llm another way.
        """
        env_names = provider_credential_env_names(instance)
        if not env_names or instance in KEYLESS_SELF_HOSTED_PROVIDERS:
            return
        if any(os.getenv(name) for name in env_names):
            return
        logger.warning(
            "providers.%s has no settings and no credential: that provider needs an API key and none of %s is set. "
            "A keyless local backend (ollama, llamacpp, llamafile) is configured this way on purpose; otherwise "
            "this looks like a truncated config entry, and requests to it will fail.",
            instance,
            # codeql[py/clear-text-logging-sensitive-data]
            ", ".join(env_names),
        )

    @field_validator("providers", mode="before")
    @classmethod
    def _coerce_valueless_provider_entries(cls, providers: Any) -> Any:
        """YAML parses a bare ``ollama:`` as None; it is normalized to {} so the instance is
        routable and discoverable in GET /api/v1/models.
        """
        if providers is None:
            return {}
        if not isinstance(providers, dict):
            return providers
        return {instance: ({} if entry is None else entry) for instance, entry in providers.items()}

    @field_validator("providers", mode="after")
    @classmethod
    def _check_request_fields(cls, providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """A name the gateway sets itself, or one the request already declares, would override the
        gateway's value or never reach the extras.
        """
        from any_llm.types.completion import CompletionParams

        from gateway.core.provider_params import CHAT_GATEWAY_FIELDS, FORBIDDEN_ENDPOINT_DEFAULTS

        reserved = FORBIDDEN_ENDPOINT_DEFAULTS | CHAT_GATEWAY_FIELDS | set(CompletionParams.model_fields)
        for instance, entry in providers.items():
            fields = entry.get("request_fields")
            if fields is None:
                continue
            if not isinstance(fields, list) or not all(isinstance(name, str) and name for name in fields):
                msg = f"providers.{instance}.request_fields must be a list of field names"
                raise ValueError(msg)
            clashing = sorted(set(fields) & reserved)
            if clashing:
                msg = (
                    f"providers.{instance}.request_fields names {', '.join(clashing)}, which the gateway "
                    "sets itself or a request already carries"
                )
                raise ValueError(msg)
        return providers

    def effective_code_executor(self) -> CodeExecutor:
        configured = (self.code_execution_executor or "").strip() or otari_env("CODE_EXECUTION_EXECUTOR")
        return CodeExecutor.parse(configured) or CodeExecutor.AUTO

    def effective_sandbox_provider(self) -> SandboxProvider:
        return SandboxProvider.parse(self.sandbox_provider) or SandboxProvider.PROTOCOL

    def sandbox_configured(self) -> bool:
        """A cleared dashboard override leaves ``sandbox_url`` as ``None``, so the environment value
        still counts.
        """
        if self.effective_sandbox_provider() is not SandboxProvider.PROTOCOL:
            return True
        return bool(self.sandbox_url or otari_env("SANDBOX_URL"))

    def effective_sandbox_image(self) -> str | None:
        """Falls back to the env var because clearing a dashboard override sets the attribute to
        ``None``.
        """
        return (self.sandbox_session_image or "").strip() or otari_env("SANDBOX_SESSION_IMAGE") or None

    def pinnable_sandbox_images(self) -> tuple[str, ...]:
        """Empty by default: a workspace-pinnable image is a supply-chain surface, so none is
        offered until the operator names one.
        """
        curated = self.sandbox_allowed_session_images or otari_env("SANDBOX_ALLOWED_SESSION_IMAGES") or ""
        images: list[str] = []
        for candidate in (self.effective_sandbox_image(), *curated.split(",")):
            image = (candidate or "").strip()
            if image and image not in images:
                images.append(image)
        return tuple(images)

    def validate_decision_providers(self) -> None:
        for name, entry in self.decision_providers.items():
            validate_decision_provider_entry(name, entry)
        validate_agent_recommender_candidates(self.agent_recommender_candidates)

    @model_validator(mode="after")
    def _validate_database_timeout_ordering(self) -> "GatewayConfig":
        """Equal timeouts race and report differently, so the server-side one stays behind the
        client-side one as a backstop.
        """
        if self.db_command_timeout <= 0 or self.db_statement_timeout_ms <= 0:
            return self
        if self.db_statement_timeout_ms <= self.db_command_timeout * 1000:
            msg = (
                f"db_statement_timeout_ms ({self.db_statement_timeout_ms}) must be greater than "
                f"db_command_timeout ({self.db_command_timeout}s = "
                f"{int(self.db_command_timeout * 1000)}ms), so the server-side backstop fires "
                "after the client-side timeout rather than racing it"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="before")
    @classmethod
    def _read_old_setting_names(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            _read_old_names(data, read_env=True)
        return data

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """pydantic does not validate ``update``, so a renamed setting's old name is read there."""
        if update:
            update = dict(update)
            _read_old_names(update, read_env=False)
        return super().model_copy(update=update, deep=deep)

    @field_validator("master_key")
    @classmethod
    def _blank_master_key_is_unset(cls, value: str | None) -> str | None:
        """``${OTARI_MASTER_KEY}`` resolves to "" when Compose forwards an unset variable, and an
        empty key would accept an empty token.
        """
        if value is not None and not value.strip():
            return None
        return value

    @field_validator("cors_inference_origins")
    @classmethod
    def _validate_inference_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            if origin != "*" and not _is_origin(origin):
                msg = (
                    f"cors_inference_origins entry {origin!r} is not an origin: give scheme and host, "
                    "in lowercase, with a port only when it is not the scheme's default and nothing after it, "
                    "such as https://app.example.com, or '*' alone, since an origin is matched whole"
                )
                raise ValueError(msg)
        return origins

    @field_validator("rate_limits")
    @classmethod
    def _validate_rate_limit_names(cls, rules: list[RateLimitRule]) -> list[RateLimitRule]:
        names = [rule.name for rule in rules]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            msg = f"rate_limits names must be unique, repeated: {', '.join(duplicates)}"
            raise ValueError(msg)
        return rules

    @field_validator("docs_url", "terms_url", "privacy_url", "site_url")
    @classmethod
    def _validate_link_url(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Userinfo is refused because GET /api/v1/bootstrap is unauthenticated, so a credential in
        a link would reach every browser.
        """
        return normalize_link_url(value, info.field_name or "link")

    @field_validator("models_dev_base_url")
    @classmethod
    def _validate_models_dev_base_url(cls, value: str) -> str:
        try:
            return normalize_models_dev_base_url(value)
        except ValueError as exc:
            msg = f"models_dev_base_url {exc}"
            raise ValueError(msg) from None

    @field_validator("public_base_url")
    @classmethod
    def _validate_public_base_url(cls, value: str | None) -> str | None:
        """A query is refused because the value is joined by plain concatenation; a trailing slash
        is kept, so a caller strips it.
        """
        return normalize_base_url(value, "public_base_url", allow_query=False, strip_slashes=False)

    @field_validator("ui_base_url")
    @classmethod
    def _validate_ui_base_url(cls, value: str | None) -> str | None:
        """A query is kept because an edge serving several deployments needs it; trailing slashes
        come off since joining does not remove them.
        """
        return normalize_base_url(value, "ui_base_url", allow_query=True, strip_slashes=True)

    @field_validator("mail_transport")
    @classmethod
    def _validate_mail_transport(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in MAIL_TRANSPORT_SETTINGS:
            msg = f"mail_transport must be one of {sorted(MAIL_TRANSPORT_SETTINGS)}, got '{value}'"
            raise ValueError(msg)
        return normalized

    @field_validator("sandbox_provider", mode="before")
    @classmethod
    def _validate_sandbox_provider(cls, value: object) -> SandboxProvider:
        provider = SandboxProvider.parse(value)
        if provider is None:
            allowed = sorted(member.value for member in SandboxProvider)
            msg = f"sandbox_provider must be one of {allowed}, got '{value}'"
            raise ValueError(msg)
        return provider

    @field_validator("code_execution_workspace_default", mode="before")
    @classmethod
    def _null_code_execution_workspace_default_is_on(cls, value: object) -> object:
        # An earlier release accepted null here, so a config still carrying it keeps the default.
        return True if value is None else value

    @field_validator("code_execution_executor")
    @classmethod
    def _validate_code_execution_executor(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        executor = CodeExecutor.parse(value)
        if executor is None:
            msg = f"code_execution_executor must be one of {[e.value for e in CodeExecutor]}, got '{value}'"
            raise ValueError(msg)
        return executor.value

    @field_validator("model_end_user_fields", mode="before")
    @classmethod
    def _normalize_end_user_fields(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        return {key: field.strip().lower() if isinstance(field, str) else field for key, field in value.items()}

    @field_validator("vision_strategy")
    @classmethod
    def _validate_vision_strategy(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in VISION_STRATEGIES:
            msg = f"vision_strategy must be one of {sorted(VISION_STRATEGIES)}, got '{value}'"
            raise ValueError(msg)
        return normalized

    def validate_mail_transport(self) -> None:
        configured = self.mail_transport.strip().lower()
        # Checks the configured value, not the effective one, since an unbuildable explicit 'smtp'
        # resolves to 'none'.
        if configured != "smtp":
            return
        required = (("smtp_host", self.smtp_host), ("mail_from_email", self.mail_from_email))
        missing = [name for name, value in required if not value]
        if missing:
            msg = (
                f"mail_transport 'smtp' requires {' and '.join(missing)} to be set. "
                "Set them, or leave mail_transport at its 'auto' default to run without mail."
            )
            raise ValueError(msg)
        # NOTE: Checked only under an explicit 'smtp'. Under 'auto', a from-address that is not plain still starts.
        if self.mail_from_email and normalized_address(self.mail_from_email) is None:
            msg = (
                f"mail_from_email is not a plain email address: {self.mail_from_email!r}. "
                "Set the address alone, such as otari@example.com, and put the display name in mail_from_name."
            )
            raise ValueError(msg)

    def warn_about_half_configured_oauth(self) -> None:
        for provider in OAUTH_PROVIDERS:
            client_id = getattr(self, f"oauth_{provider}_client_id", None)
            client_secret = getattr(self, f"oauth_{provider}_client_secret", None)
            if not client_id and not client_secret:
                continue
            missing = [
                name
                for name, value in (
                    (f"oauth_{provider}_client_id", client_id),
                    (f"oauth_{provider}_client_secret", client_secret),
                    ("public_base_url", self.public_base_url),
                )
                if not value
            ]
            if missing:
                logger.warning(
                    "%s sign-in is configured but will not be offered: %s %s not set. "
                    "The sign-in screen shows no %s button until it is.",
                    # codeql[py/clear-text-logging-sensitive-data]
                    provider,
                    # codeql[py/clear-text-logging-sensitive-data]
                    ", ".join(missing),
                    "is" if len(missing) == 1 else "are",
                    # codeql[py/clear-text-logging-sensitive-data]
                    provider,
                )

    def validate_webauthn_relying_party(self) -> None:
        """A bad relying-party ID or origin fails in the browser as an opaque SecurityError with
        nothing on the server to correlate.
        """
        if not self.passkeys_enabled:
            return

        configured_id = (self.webauthn_rp_id or "").strip()
        if configured_id and _host_of(f"//{configured_id}") != configured_id.lower():
            # Tries the value as a URL, then with '//' prepended for a bare host:port, since neither
            # spelling parses under both forms.
            suggestion = _host_of(configured_id) or _host_of(f"//{configured_id}") or "otari.example.com"
            msg = (
                f"webauthn_rp_id must be a bare domain with no scheme, port or path, got {configured_id!r}. "
                f"Use {suggestion!r}."
            )
            raise ValueError(msg)
        relying_party = self.webauthn_relying_party
        if relying_party is None:
            public_host = _host_of(self.public_base_url)
            ui_host = _host_of(self.ui_base_url)
            if not configured_id and public_host and ui_host and not _derive_webauthn_rp_id(public_host, ui_host):
                suggested_parent = _shared_parent_domain(public_host, ui_host)
                if suggested_parent:
                    msg = (
                        f"public_base_url ({public_host!r}) and ui_base_url ({ui_host!r}) are on different hosts "
                        "and neither is a parent of the other, so no passkey relying-party ID can be derived safely. "
                        f"Set webauthn_rp_id (for example {suggested_parent!r}) or serve both from a shared host."
                    )
                else:
                    msg = (
                        f"public_base_url ({public_host!r}) and ui_base_url ({ui_host!r}) share no parent domain, "
                        "so no passkey relying-party ID can be derived. Set webauthn_rp_id or serve both under a "
                        "common domain."
                    )
                raise ValueError(msg)
            if (
                self.webauthn_allowed_origins
                and not self.public_base_url
                and not self.ui_base_url
                and not configured_id
            ):
                msg = (
                    "webauthn_allowed_origins is set but no relying-party ID can be derived. "
                    "Set public_base_url, or webauthn_rp_id."
                )
                raise ValueError(msg)
            return
        # Checked before coverage: a scheme-less origin also fails coverage and that message would
        # blame the wrong setting.
        schemeless = [origin for origin in relying_party.origins if "://" not in origin]
        if schemeless:
            msg = (
                f"webauthn_allowed_origins entries {schemeless} are missing a scheme. "
                "An origin is a scheme and a host, so write 'https://otari.example.com' rather "
                "than 'otari.example.com'."
            )
            raise ValueError(msg)
        stray = [origin for origin in relying_party.origins if not relying_party.covers(origin)]
        if stray:
            msg = (
                f"webauthn_allowed_origins entries {stray} are not the relying-party ID "
                f"{relying_party.rp_id!r} or a subdomain of it, so a passkey ceremony from them "
                "would be refused by the browser. Set webauthn_rp_id to a domain that covers them."
            )
            raise ValueError(msg)


def _load_structured_env_config() -> dict[str, Any] | None:
    """Raw YAML wins when both OTARI_CONFIG_YAML and OTARI_CONFIG_B64 are set."""
    raw = os.getenv(OTARI_CONFIG_YAML_ENV)
    source = OTARI_CONFIG_YAML_ENV
    if not (raw and raw.strip()):
        encoded = os.getenv(OTARI_CONFIG_B64_ENV)
        if not (encoded and encoded.strip()):
            return None
        source = OTARI_CONFIG_B64_ENV
        # Strip whitespace first: the base64 CLI wraps output at 76 columns and validate=True would
        # reject the newlines.
        try:
            raw = base64.b64decode("".join(encoded.split()), validate=True).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
            msg = f"{OTARI_CONFIG_B64_ENV} is not valid base64-encoded UTF-8: {exc}"
            raise ValueError(msg) from exc

    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        msg = f"{source} is not valid YAML: {exc}"
        raise ValueError(msg) from exc

    if parsed is None:
        return None
    if not isinstance(parsed, dict):
        msg = f"{source} must contain a YAML mapping at the top level, got {type(parsed).__name__}."
        raise ValueError(msg)

    return _resolve_env_vars(parsed)


def load_config(config_path: str | None = None) -> GatewayConfig:
    _load_dotenv(config_path)

    config_dict: dict[str, Any] = {}

    if config_path and Path(config_path).exists():
        with open(config_path, encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f)
            if yaml_config:
                config_dict = _resolve_env_vars(yaml_config)

    renamed_keys = _rename_old_keys(config_dict)
    structured_env_config = _load_structured_env_config()
    if structured_env_config:
        # Within each source before they merge, so the environment's old name still beats the file's new one.
        renamed_keys += _rename_old_keys(structured_env_config)
        config_dict.update(structured_env_config)
    _apply_json_env_overrides(config_dict)
    _apply_renamed_settings(config_dict, renamed_keys)
    _warn_about_unknown_keys(config_dict)
    _warn_about_retired_mcp_settings(config_dict)

    # Snapshot before env overrides inject OTARI_ values into the dict; only YAML-set values need
    # bridging into the environment.
    yaml_bridged_fields = {name for name in ENV_BRIDGED_FIELDS if config_dict.get(name) is not None}

    _apply_otari_env_overrides(config_dict)

    config = GatewayConfig(**config_dict)
    config.validate_provider_instances()
    config.validate_hosted_providers()
    config.validate_aliases()
    config.validate_declared_access()
    config.validate_routing_policies()
    config.validate_search_tools()
    config.validate_fetch_tools()
    config.validate_decision_providers()
    config.validate_mail_transport()
    config.validate_webauthn_relying_party()
    config.warn_about_half_configured_oauth()
    config.warn_about_half_configured_web_search()
    _bridge_yaml_fields_to_env(config, yaml_bridged_fields)
    return config


_RETIRED_MCP_SETTINGS = ("mcp_allow_loopback", "mcp_allow_private_hosts")


def _warn_about_retired_mcp_settings(config: dict[str, Any]) -> None:
    found = [name for name in _RETIRED_MCP_SETTINGS if name in config]
    found += [
        f"{OTARI_ENV_PREFIX}{name.upper()}"
        for name in _RETIRED_MCP_SETTINGS
        if os.getenv(f"{OTARI_ENV_PREFIX}{name.upper()}") is not None
    ]
    if found:
        logger.warning(
            "Ignoring %s: MCP server URLs must reach public addresses, and no setting relaxes that for every "
            "tenant any more. List exact private hosts in mcp_private_hosts (OTARI_MCP_PRIVATE_HOSTS) on a "
            "single-tenant or trusted deployment.",
            ", ".join(found),
        )


_RENAMED_SETTINGS = (("files_enabled", "files_api_enabled"),)


def _rename_old_keys(source: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for old, new in _RENAMED_SETTINGS:
        if old in source:
            found.append(old)
            source.setdefault(new, source.pop(old))
    return found


def _apply_renamed_settings(config: dict[str, Any], renamed_keys: list[str]) -> None:
    for old, new in _RENAMED_SETTINGS:
        used = [old] if old in renamed_keys else []
        old_env = f"{OTARI_ENV_PREFIX}{old.upper()}"
        raw = os.getenv(old_env)
        if raw:
            used.append(old_env)
            # The new variable overrides it, so the old value is only parsed without one.
            if not os.getenv(f"{OTARI_ENV_PREFIX}{new.upper()}"):
                config[new] = _coerce_scalar_env(raw, GatewayConfig.model_fields[new].annotation)
        if used:
            _warn_about_old_name(" and ".join(used), new)


def _read_old_names(data: dict[str, Any], *, read_env: bool) -> None:
    """With ``read_env``, an old OTARI_ variable is read where the input does not set the new name,
    as pydantic's env source would.
    """
    for old, new in _RENAMED_SETTINGS:
        old_env = f"{OTARI_ENV_PREFIX}{old.upper()}"
        if old in data:
            data.setdefault(new, data.pop(old))
            _warn_about_old_name(old, new)
        elif read_env and new not in data and (raw := os.getenv(old_env)):
            data[new] = raw
            _warn_about_old_name(old_env, new)


def _warn_about_old_name(used: str, new: str) -> None:
    logger.warning(
        "%s is a deprecated name for %s (%s%s); set the new name instead.", used, new, OTARI_ENV_PREFIX, new.upper()
    )


def _warn_about_unknown_keys(config: dict[str, Any]) -> None:
    """Extra input is ignored so an unrelated OTARI_* variable cannot fail startup; unknown keys
    only warn so an older version survives a newer key.
    """
    unknown = sorted(str(key) for key in config if key not in GatewayConfig.model_fields)
    if unknown:
        logger.warning("Ignoring unknown config keys (no setting reads them): %s", ", ".join(unknown))


def parse_bool_env(value: str) -> bool:
    """Shared with the url_safety SSRF gates so both parse on/off alike; a mismatch could make a
    gate fall open.
    """
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    msg = f"Invalid boolean value for environment variable: {value!r}"
    raise ValueError(msg)


def _coerce_scalar_env(value: str, annotation: Any) -> Any:
    origin = typing.get_origin(annotation)
    if origin in (types.UnionType, typing.Union):
        non_none = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        if len(non_none) != 1:
            raise _NonScalarField
        annotation = non_none[0]
        origin = typing.get_origin(annotation)
    if origin is typing.Literal and all(isinstance(arg, str) for arg in typing.get_args(annotation)):
        return value
    if origin is not None:
        raise _NonScalarField
    if isinstance(annotation, type) and issubclass(annotation, StrEnum):
        return value
    if annotation is bool:
        return parse_bool_env(value)
    if annotation is int:
        return int(value)
    if annotation is float:
        return float(value)
    if annotation is str:
        return value
    raise _NonScalarField


def _bridge_yaml_fields_to_env(config: GatewayConfig, yaml_set_fields: set[str]) -> None:
    """os.environ.setdefault keeps an already-set OTARI_<FIELD> winning; booleans are lowercased to
    the spellings every otari_env() consumer parses.
    """
    for field_name in yaml_set_fields:
        value = getattr(config, field_name)
        if value is None:
            continue
        serialized = ("true" if value else "false") if isinstance(value, bool) else str(value)
        os.environ.setdefault(f"{OTARI_ENV_PREFIX}{field_name.upper()}", serialized)


# Fields an empty ``OTARI_<FIELD>`` switches off, where every other field reads an empty variable as unset.
_EMPTY_ENV_SWITCHES_OFF = frozenset({"platform_url"})


def _apply_otari_env_overrides(config: dict[str, Any]) -> None:
    """Written into the init dict because pydantic's native OTARI_ env source is applied after init
    and cannot override YAML.
    """
    for field_name in GatewayConfig.model_fields:
        value = os.getenv(f"{OTARI_ENV_PREFIX}{field_name.upper()}")
        if value == "" and field_name in _EMPTY_ENV_SWITCHES_OFF:
            config[field_name] = ""
            continue
        if value is None or value == "":
            continue
        try:
            config[field_name] = _coerce_scalar_env(value, GatewayConfig.model_fields[field_name].annotation)
        except _NonScalarField:
            continue


def _apply_json_env_overrides(config: dict[str, Any]) -> None:
    """Errors name the variable and the position, never the content, which may hold a key."""
    for field_name in JSON_ENV_FIELDS:
        env_name = f"{OTARI_ENV_PREFIX}{field_name.upper()}"
        raw = os.getenv(env_name)
        if raw is None or not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            msg = f"{env_name} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}."
            raise ValueError(msg) from None
        if not isinstance(value, dict):
            msg = f"{env_name} must be a JSON object, got {type(value).__name__}."
            raise ValueError(msg)
        config[field_name] = _resolve_env_vars(value)


def _load_dotenv(config_path: str | None = None) -> None:
    candidate_paths: list[Path] = [Path.cwd() / ".env"]
    if config_path:
        candidate_paths.insert(0, Path(config_path).resolve().parent / ".env")

    seen: set[Path] = set()
    for dotenv_path in candidate_paths:
        if dotenv_path in seen or not dotenv_path.exists():
            continue
        seen.add(dotenv_path)
        load_dotenv(dotenv_path=dotenv_path, override=False)


def _resolve_env_vars(config: dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, dict):
        return {key: _resolve_env_vars(value) for key, value in config.items()}
    if isinstance(config, list):
        return [_resolve_env_vars(item) for item in config]
    if isinstance(config, str) and "${" in config:

        def _replace(match: re.Match[str]) -> str:
            env_var = match.group(1)
            value = os.getenv(env_var)
            if value is None:
                msg = f"Environment variable '{env_var}' is not set (referenced in config as '${{{env_var}}}')"
                raise ValueError(msg)
            return value

        return re.sub(r"\$\{([^}]+)}", _replace, config)
    return config
