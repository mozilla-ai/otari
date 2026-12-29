"""An instance:model selector draws credentials from config.providers only; organization-scoped keys
serve bare provider:model selectors alone.
"""

import hashlib
import hmac
import json
import os
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError, MissingApiKeyError
from botocore.config import Config as BotocoreConfig

from gateway.auth.vertex_auth import setup_vertex_environment
from gateway.core.config import (
    API_ROOT,
    KEYLESS_SELF_HOSTED_PROVIDERS,
    PROVIDER_TYPE_ALIASES,
    RESERVED_PROVIDER_INSTANCE_NAMES,
    GatewayConfig,
    provider_credential_env_names,
)
from gateway.core.error_codes import PROVIDER_NOT_CONFIGURED
from gateway.core.provider_params import FORBIDDEN_ENDPOINT_DEFAULTS
from gateway.log_config import logger
from gateway.services.alias_service import resolve_effective_alias
from gateway.services.catalog import (
    EndpointCapability,
    provider_supports,
    resolve_catalog_offerings,
    resolve_catalog_selector,
    resolve_undated_selector,
)
from gateway.services.policy_store import resolve_effective_policy
from gateway.services.tenancy.org_provider_key_service import cached_org_provider_kwargs, cached_org_slug_provider
from gateway.types.endpoint_auth import ENDPOINT_AUTH_HEADERS_KEY
from gateway.types.provider_account import ProviderAccount, ResolvedCredential

if TYPE_CHECKING:
    from gateway.services.providers import OwnedEndpoint

# Keys that describe an instance to otari but are not credentials any-llm
# understands, so they must be stripped before the provider call.
_INSTANCE_META_KEYS = (
    "provider_type",
    "models",
    "max_retries",
    "messages_api",
    "request_fields",
    "routing_locality",
    ENDPOINT_AUTH_HEADERS_KEY,
)

# botocore's 60s default fails a stream whose model goes quiet for a minute; callers run their own
# inactivity deadlines, which this only has to outlast.
BEDROCK_READ_TIMEOUT_SECONDS = 600


def with_bedrock_read_timeout(client_args: Mapping[str, Any] | None) -> dict[str, Any]:
    """An operator config merges over the default so its read timeout wins; the mapping is copied
    because it can be the deployment's own.
    """
    args = dict(client_args or {})
    if "client" in args:
        return args
    default = BotocoreConfig(read_timeout=BEDROCK_READ_TIMEOUT_SECONDS)
    config = args.get("config")
    if config is None:
        args["config"] = default
    elif isinstance(config, BotocoreConfig):
        args["config"] = default.merge(config)
    elif isinstance(config, Mapping):
        args["config"] = default.merge(BotocoreConfig(**config))
    else:
        msg = f"Bedrock client_args.config must be a botocore Config or a mapping, not {type(config).__name__}."
        raise ValueError(msg)
    return args


# Providers whose SDK constructor takes max_retries; other SDKs reject or ignore it, and
# test_provider_retries.py keeps this list true.
_MAX_RETRIES_CLIENT_PROVIDERS: frozenset[LLMProvider] = frozenset(
    {
        LLMProvider.ANTHROPIC,
        LLMProvider.AZUREANTHROPIC,
        LLMProvider.VERTEXAIANTHROPIC,
        LLMProvider.OPENAI,
        LLMProvider.AZUREOPENAI,
        LLMProvider.ATLASCLOUD,
        LLMProvider.CASCADIA,
        LLMProvider.CEREBRAS,
        LLMProvider.DASHSCOPE,
        LLMProvider.DATABRICKS,
        LLMProvider.DEEPINFRA,
        LLMProvider.DEEPSEEK,
        LLMProvider.EDENAI,
        LLMProvider.FIREWORKS,
        LLMProvider.GITHUB,
        LLMProvider.GMI,
        LLMProvider.GROQ,
        LLMProvider.INCEPTION,
        LLMProvider.KENARI,
        LLMProvider.LLAMA,
        LLMProvider.LLAMACPP,
        LLMProvider.LLAMAFILE,
        LLMProvider.META,
        LLMProvider.MINIMAX,
        LLMProvider.MOONSHOT,
        LLMProvider.MZAI,
        LLMProvider.NEBIUS,
        LLMProvider.NEOSANTARA,
        LLMProvider.OPENROUTER,
        LLMProvider.PERPLEXITY,
        LLMProvider.PORTKEY,
        LLMProvider.QINIU,
        LLMProvider.REQUESTY,
        LLMProvider.SAMBANOVA,
        LLMProvider.TELNYX,
        LLMProvider.TOGETHER,
        LLMProvider.VERDA,
        LLMProvider.VLLM,
        LLMProvider.ZAI,
    }
)

# google-genai counts attempts, not retries, through http_options.retry_options, and by default
# makes one attempt.
_GOOGLE_RETRY_PROVIDERS: frozenset[LLMProvider] = frozenset({LLMProvider.GEMINI, LLMProvider.VERTEXAI})

# any-llm rejects a keyless call to most providers, so a custom api_base with no key gets this
# placeholder; a server needing a key rejects it.
_KEYLESS_PLACEHOLDER_API_KEY = "otari-no-key-required"

# Providers any-llm calls without an otari-visible credential though they declare a credential
# variable; drift-guarded in test_provider_instances.py.
_PROVIDER_NAMES: frozenset[str] = frozenset(
    {provider.value for provider in LLMProvider} | set(PROVIDER_TYPE_ALIASES) | RESERVED_PROVIDER_INSTANCE_NAMES
)


# Authenticate from ambient cloud credentials the gateway cannot see; gemini and azure are absent
# because they still need a key or endpoint.
AMBIENT_CREDENTIAL_PROVIDERS = frozenset({"bedrock", "sagemaker"})

# An instance carrying only these is described, not credentialed; api_base is absent since a base
# URL with no key takes the keyless placeholder.
_NON_CREDENTIAL_KWARGS = frozenset({"client_args"})


def _kwargs_carry_a_credential(kwargs: dict[str, Any]) -> bool:
    """Emptiness is not the question: a dict with only client_args, or api_key with no value (None),
    has no credential.
    """
    return any(value for key, value in kwargs.items() if key not in _NON_CREDENTIAL_KWARGS)


def keyless_placeholder_api_key(api_base: Any, api_key: Any) -> str | None:
    """Only a keyless custom endpoint gets one, so a real key is never overridden and the
    deployment's variable never reaches it.
    """
    if api_base and not api_key:
        return _KEYLESS_PLACEHOLDER_API_KEY
    return None


def credential_ladder_exhausted(provider: LLMProvider, kwargs: dict[str, Any], *, declared: bool) -> bool:
    """The provider's SDK environment variable never counts: any-llm reads it whenever no key is
    passed, which says nothing about who is served.
    """
    if _kwargs_carry_a_credential(kwargs):
        return False
    return not (declared and _needs_no_key(provider))


def _needs_no_key(provider: LLMProvider) -> bool:
    if provider.value in KEYLESS_SELF_HOSTED_PROVIDERS or provider.value in AMBIENT_CREDENTIAL_PROVIDERS:
        return True
    return provider_credential_env_names(provider.value) == ()


def missing_declared_credential(
    config: GatewayConfig, instance: str, provider: LLMProvider, kwargs: dict[str, Any]
) -> "MissingCredential | None":
    """Otherwise any-llm would read the provider's environment variable or use the deployment's
    local backend or cloud role on nobody's say-so.
    """
    if not credential_ladder_exhausted(provider, kwargs, declared=instance in config.providers):
        return None
    env_names = provider_credential_env_names(provider.value)
    return MissingCredential(provider=instance, env_var="/".join(env_names) if env_names else None)


def require_declared_credential(
    config: GatewayConfig, instance: str, provider: LLMProvider, kwargs: dict[str, Any]
) -> None:
    """Raised before the call so every caller that handles a missing key handles this one the same
    way.
    """
    missing = missing_declared_credential(config, instance, provider, kwargs)
    if missing is not None:
        raise MissingApiKeyError(missing.provider, missing.env_var or "")


@dataclass(frozen=True, slots=True)
class HostedLookup:
    """own_name_only marks a provider any-llm calls with no key, which only the hosted provider of
    its own name may serve.
    """

    own_name_only: bool

    def accepts(self, response_provider: str, instance: str) -> bool:
        """A region (ollama@eu) answers for the provider's own name; a candidate naming a region
        takes that region alone.
        """
        return not self.own_name_only or response_provider == instance or _region_parent(response_provider) == instance


def hosted_lookup(provider: LLMProvider) -> HostedLookup:
    """Asked only for a candidate require_declared_credential refused, so BYO precedence holds."""
    return HostedLookup(own_name_only=_needs_no_key(provider))


# Logged once per instance per process rather than on every overlay refresh.
_uncredentialed_warned: set[str] = set()


def _no_hosted_names(_name: str) -> str | None:
    return None


# Registered at startup by the composition root because the names live in services/providers, which
# imports this module.
_hosted_names: Callable[[str], str | None] = _no_hosted_names


def _no_region_parent(_name: str) -> str | None:
    return None


_region_parent: Callable[[str], str | None] = _no_region_parent


def configure_region_parents(resolver: Callable[[str], str | None] | None) -> None:
    global _region_parent  # noqa: PLW0603
    _region_parent = resolver or _no_region_parent


def configure_hosted_names(resolver: Callable[[str], str | None] | None) -> None:
    global _hosted_names  # noqa: PLW0603
    _hosted_names = resolver or _no_hosted_names


def uncredentialed_env_names(config: GatewayConfig, instance: str, entry: Mapping[str, Any]) -> tuple[str, ...] | None:
    """None means the entry can be called as it stands; a tuple means it declares nothing a call
    could authenticate with.
    """
    try:
        provider = LLMProvider(config.provider_instance_type(instance))
    except ValueError:
        return None
    env_names = provider_credential_env_names(provider.value)
    if not env_names:
        return None
    if _entry_declares_a_credential(entry):
        return None
    # Asked with no kwargs: the entry authenticates nothing, so whether the provider needs a key
    # decides.
    if not credential_ladder_exhausted(provider, {}, declared=True):
        return None
    return tuple(env_names)


# Other fields are call options (temperature, timeout), which a request would carry upstream without
# ever being let in.
_CREDENTIAL_FIELD = re.compile(r"key|token|secret|credential|password|auth", re.IGNORECASE)


def _entry_declares_a_credential(entry: Mapping[str, Any]) -> bool:
    for key, value in entry.items():
        if key in _INSTANCE_META_KEYS or not value:
            continue
        if key == "api_base" or _CREDENTIAL_FIELD.search(key):
            return True
        if key == "client_args" and isinstance(value, Mapping) and _mapping_declares_a_credential(value):
            return True
    return False


def _mapping_declares_a_credential(mapping: Mapping[str, Any]) -> bool:
    for key, value in mapping.items():
        if not value:
            continue
        if _CREDENTIAL_FIELD.search(str(key)):
            return True
        if isinstance(value, Mapping) and _mapping_declares_a_credential(value):
            return True
    return False


def configured_instances(config: GatewayConfig) -> frozenset[str]:
    baseline = config._provider_baseline
    return frozenset(config.providers if baseline is None else baseline)


def settle_configured_providers(config: GatewayConfig) -> None:
    """The baseline is captured on first start so a later start begins from the declaration again,
    and a dropped entry's name stays reserved.
    """
    if config._provider_baseline is None:
        config._provider_baseline = {name: dict(entry) for name, entry in config.providers.items()}
    config.providers = {name: dict(entry) for name, entry in config._provider_baseline.items()}
    prune_uncredentialed_providers(config)


def prune_uncredentialed_providers(config: GatewayConfig) -> dict[str, tuple[str, ...]]:
    """A hollow entry is worse than none: it shadows an organization's own key and a hosted provider
    of the same name while every request fails upstream.
    """
    pruned = {
        instance: env_names
        for instance, entry in config.providers.items()
        if isinstance(entry, Mapping) and (env_names := uncredentialed_env_names(config, instance, entry)) is not None
    }
    for instance, env_names in pruned.items():
        del config.providers[instance]
        if instance in _uncredentialed_warned:
            continue
        _uncredentialed_warned.add(instance)
        logger.warning(
            "providers.%s declares no credential, so the entry is ignored. Name the key it reads "
            "(api_key: ${%s}), or add the provider on the Hosted providers page.",
            instance,
            # codeql[py/clear-text-logging-sensitive-data]
            env_names[0],
        )
    return pruned


def warn_about_ignored_provider_variables(config: GatewayConfig) -> None:
    """Matched on values because the loader keeps no record of which variable filled an entry; only
    the <PROVIDER>_API_KEY spelling is checked.
    """
    keys_in_use = {
        entry.get("api_key")
        for entries in (config.providers, config.search_tools, config.fetch_tools)
        for entry in entries.values()
        if isinstance(entry, Mapping) and entry.get("api_key")
    }
    ignored: list[tuple[str, str]] = []
    for provider in LLMProvider:
        name = provider.value
        variable = f"{name.upper()}_API_KEY"
        value = os.getenv(variable)
        if value and value not in keys_in_use and variable in (provider_credential_env_names(name) or ()):
            ignored.append((name, variable))
    if not ignored:
        return
    name, variable = ignored[0]
    logger.warning(
        "Ignoring %s: no entry in providers, search_tools or fetch_tools reads it, and a provider's own "
        "environment variable serves nothing on its own. Add %s as a hosted provider with that key (the "
        f"Hosted providers page, or POST {API_ROOT}/hosted-providers), or name it in the search or fetch "
        "tool that should use it (api_key: ${%s}).",
        # codeql[py/clear-text-logging-sensitive-data]
        ", ".join(variable for _, variable in ignored),
        name,
        # codeql[py/clear-text-logging-sensitive-data]
        variable,
    )


def serves_on_organization_key(
    config: GatewayConfig, instance: str, provider: LLMProvider, *, workspace_id: uuid.UUID | None
) -> bool:
    """Resolved in dispatch order: providers: instance, then slug, then hosted provider's own name;
    a slug matching a hosted name is the organization's.
    """
    if instance in config.providers:
        return False
    if workspace_id is not None and org_key_slug_provider(instance, workspace_id) is not None:
        return True
    if _hosted_names(instance) is not None:
        return False
    if workspace_id is None:
        return False
    return cached_org_provider_kwargs(workspace_id, provider.value) is not None


def reaches_organization_key(config: GatewayConfig, instance: str) -> bool:
    """Neither a providers: instance nor an oddly named hosted provider consults an organization
    key, so neither is subject to its model restrictions.
    """
    return instance not in config.providers and _hosted_names(instance) is None


def org_key_slug_provider(name: str, workspace_id: uuid.UUID | None) -> LLMProvider | None:
    if workspace_id is None:
        return None
    implementation = cached_org_slug_provider(workspace_id, name)
    return LLMProvider(implementation) if implementation is not None else None


def get_provider_kwargs(
    config: GatewayConfig,
    provider: LLMProvider,
    instance: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Organization-scoped keys never shadow an instance or config.yml provider; workspace_id is
    only a fallback when no providers entry answers.
    """
    lookup = instance if instance is not None else provider.value
    kwargs: dict[str, Any] = {}
    raw_config = config.providers.get(lookup)
    tenant_endpoint = False
    if raw_config is None and workspace_id is not None:
        # A slug names one key of its own; any other instance reads the provider's.
        named = lookup if cached_org_slug_provider(workspace_id, lookup) is not None else provider.value
        raw_config = cached_org_provider_kwargs(workspace_id, named)
        tenant_endpoint = raw_config is not None and bool(raw_config.get("api_base"))
    if raw_config is not None:
        provider_config = {k: v for k, v in raw_config.items() if k not in _INSTANCE_META_KEYS}

        if provider == LLMProvider.VERTEXAI:
            vertex_creds = provider_config.get("credentials")
            vertex_project = provider_config.get("project")
            vertex_location = provider_config.get("location")

            # They go in client_args because any-llm passes every other kwarg to the completion
            # call, where GenerateContentConfig rejects them.
            kwargs["client_args"] = {
                **setup_vertex_environment(
                    credentials=vertex_creds,
                    project=vertex_project,
                    location=vertex_location,
                ),
                **provider_config.get("client_args", {}),
            }
        else:
            kwargs = {k: v for k, v in provider_config.items() if k != "client_args"}
            if "client_args" in provider_config:
                kwargs["client_args"] = provider_config["client_args"]

    # boto3 reads AWS_DEFAULT_REGION, while some AWS runtimes expose only AWS_REGION.
    if provider == LLMProvider.BEDROCK:
        region = (os.getenv("AWS_REGION") or "").strip()
        default_region = (os.getenv("AWS_DEFAULT_REGION") or "").strip()
        client_args = kwargs.get("client_args")
        if region and not default_region:
            if client_args is None:
                kwargs["client_args"] = {"region_name": region}
            elif isinstance(client_args, dict) and "region_name" not in client_args:
                kwargs["client_args"] = {**client_args, "region_name": region}
        client_args = kwargs.get("client_args")
        if client_args is None or isinstance(client_args, Mapping):
            kwargs["client_args"] = with_bedrock_read_timeout(client_args)

    max_retries = raw_config.get("max_retries") if raw_config is not None else None
    if max_retries is None:
        max_retries = config.provider_max_retries
    if max_retries is not None:
        kwargs = with_provider_retries(provider, kwargs, max_retries)

    placeholder = keyless_placeholder_api_key(kwargs.get("api_base"), kwargs.get("api_key"))
    if placeholder is not None:
        kwargs["api_key"] = placeholder

    if tenant_endpoint:
        # An organization chose this address, so the SDK dials it only through the client that
        # checks it is public on every request.
        from gateway.services.providers import owned_endpoint_sdk_client

        pinned_args: dict[str, Any] = {
            **(kwargs.get("client_args") or {}),
            "http_client": owned_endpoint_sdk_client(provider),
        }
        # Built by the gateway from a validated field, never taken from the tenant's own
        # client_args.
        if endpoint_headers := (raw_config or {}).get(ENDPOINT_AUTH_HEADERS_KEY):
            pinned_args["default_headers"] = {
                **(pinned_args.get("default_headers") or {}),
                **endpoint_headers,
            }
        kwargs["client_args"] = pinned_args

    return kwargs


def _client_retries_set(provider: LLMProvider, client_args: Mapping[str, Any]) -> bool:
    if provider in _GOOGLE_RETRY_PROVIDERS:
        http_options = client_args.get("http_options")
        if isinstance(http_options, Mapping):
            return http_options.get("retry_options") is not None
        return getattr(http_options, "retry_options", None) is not None
    return "max_retries" in client_args


def with_provider_retries(provider: LLMProvider, kwargs: dict[str, Any], max_retries: int) -> dict[str, Any]:
    """An instance's own client_args retries win as the most specific statement; client_args is
    copied because it can be the deployment's config.
    """
    if provider not in _MAX_RETRIES_CLIENT_PROVIDERS and provider not in _GOOGLE_RETRY_PROVIDERS:
        return kwargs
    client_args = kwargs.get("client_args")
    if client_args is None:
        client_args = {}
    elif not isinstance(client_args, Mapping):
        return kwargs
    if _client_retries_set(provider, client_args):
        return kwargs
    if provider in _MAX_RETRIES_CLIENT_PROVIDERS:
        return {**kwargs, "client_args": {**client_args, "max_retries": max_retries}}
    http_options = client_args.get("http_options")
    if http_options is not None and not isinstance(http_options, Mapping):
        # An HttpOptions object came from code rather than config; it is left as built.
        return kwargs
    retry_options = {"attempts": max_retries + 1}
    return {
        **kwargs,
        "client_args": {**client_args, "http_options": {**(http_options or {}), "retry_options": retry_options}},
    }


def with_failover_retries(provider: LLMProvider, kwargs: dict[str, Any]) -> dict[str, Any]:
    """An SDK retrying a 429 with Retry-After spends seconds before the next candidate, so failover
    plans default to no client retries.
    """
    return with_provider_retries(provider, kwargs, 0)


def effective_credential(provider: LLMProvider, kwargs: Mapping[str, Any]) -> ResolvedCredential:
    api_key = kwargs.get("api_key")
    if not api_key:
        raise LookupError(f"no credential configured for provider '{provider.value}'")
    return ResolvedCredential(
        api_key=str(api_key), api_base=kwargs.get("api_base"), client_args=dict(kwargs.get("client_args") or {})
    )


class ProviderAccounts:
    """HMAC-SHA256 under a dedicated pepper so a database copy cannot confirm a guessed credential;
    derived, so a changed credential is a new account.
    """

    def __init__(self, *, pepper: str, workspace_id: uuid.UUID) -> None:
        self._pepper = pepper.encode()
        self._workspace_id = workspace_id

    def name(self, provider: LLMProvider, instance: str, credential: ResolvedCredential) -> ProviderAccount:
        """Renaming an instance does not move its account, so it is left out; a header is in, since
        a proxy can reach a different account per credential.
        """
        fields: dict[str, Any] = {
            "provider": provider.value,
            "api_base": credential.api_base,
            "api_key": credential.api_key,
        }
        # Added only where there are headers, so an account named before this field existed keeps
        # its name.
        if headers := credential.request_headers:
            fields["request_headers"] = headers
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return ProviderAccount(
            provider=provider,
            instance=instance,
            workspace_id=self._workspace_id,
            # codeql[py/weak-sensitive-data-hashing]
            identity=hmac.new(self._pepper, canonical.encode(), hashlib.sha256).hexdigest(),
        )


@dataclass(frozen=True)
class ResolvedProvider:
    instance: str
    """Otari-level routing key: pricing / budget / usage-log key prefix."""
    provider: LLMProvider
    """Underlying any-llm implementation to dispatch against."""
    model: str
    """Bare model name (no instance/provider prefix)."""
    kwargs: dict[str, Any]
    """Credentials / client args for the any-llm call."""
    alias: str | None = None
    """Display name the caller used when the selector was a configured alias.

    ``None`` for an ordinary selector. When set, response ``model`` fields are
    relabeled to this rather than naming the target; pricing, budgets, and usage
    logs still key on the resolved target.
    """
    owned_endpoint: "OwnedEndpoint | None" = None
    """The caller's own endpoint when the selector named one, else ``None``.

    Its owner pays the upstream, so such a request never counts toward a budget.
    """
    deployment_paid: bool = False
    """Whether ``kwargs`` carry a credential ``ModelProviderPort`` served.

    The deployment owes the upstream bill for such a request, so it is gated on
    and charged to its organization's funds through ``BillingPort``. Only the
    hosted rung of the credential ladder sets it.
    """
    on_organization_key: bool = False
    """Whether the credential served is an organization's own.

    An organization's key was chosen by its tenant, so the endpoint it names is
    the tenant's to choose, whatever name it answers to. Only a selector that
    reaches an organization key, and finds one, sets this.
    """

    @property
    def dispatch_model(self) -> str:
        return f"{self.provider.value}:{self.model}"


def provider_key(provider: str | LLMProvider) -> str:
    """AnyLLM.split_model_provider returns a bare name for registry-only gateways (any-llm >= 1.24),
    so use this instead of .value.
    """
    return provider.value if isinstance(provider, LLMProvider) else provider


def split_selector(model_selector: str) -> tuple[str, str] | None:
    colon = model_selector.find(":")
    slash = model_selector.find("/")
    if colon != -1 and (slash == -1 or colon < slash):
        prefix, remainder = model_selector.split(":", 1)
    elif slash != -1:
        prefix, remainder = model_selector.split("/", 1)
    else:
        return None
    if not prefix or not remainder:
        return None
    return prefix, remainder


def owned_endpoint_kwargs(endpoint: "OwnedEndpoint") -> dict[str, Any]:
    """No key means the keyless placeholder, never the provider's environment variable, which is the
    operator's key sent to somebody else's server.
    """
    return {"api_base": endpoint.api_base, "api_key": endpoint.api_key or _KEYLESS_PLACEHOLDER_API_KEY}


def apply_endpoint_defaults(call_kwargs: dict[str, Any], resolved: ResolvedProvider) -> dict[str, Any]:
    """Defaults travel as extra_body, dropped when the call already sets that field because the body
    merge would otherwise override the caller.
    """
    endpoint = resolved.owned_endpoint
    if endpoint is None or not endpoint.default_params:
        return call_kwargs
    defaults = {
        key: value
        for key, value in endpoint.default_params.items()
        if key not in call_kwargs and key not in FORBIDDEN_ENDPOINT_DEFAULTS
    }
    if not defaults:
        return call_kwargs
    return {**call_kwargs, "extra_body": {**defaults, **(call_kwargs.get("extra_body") or {})}}


def _resolve_owned_endpoint(
    config: GatewayConfig,
    split: tuple[str, str] | None,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
) -> tuple[str, "OwnedEndpoint", str] | None:
    """A prefix already naming an instance or provider keeps that meaning, so a later-added instance
    is not taken over by an earlier saved endpoint.
    """
    if split is None or workspace_id is None or not config.provider_endpoints_enabled:
        return None
    name, model = split
    if name in config.providers or name in _PROVIDER_NAMES or _hosted_names(name) is not None:
        return None
    # Imported here because the providers package imports this module through model discovery.
    from gateway.services.providers import cached_owned_endpoint

    endpoint = cached_owned_endpoint(name, workspace_id=workspace_id, user_id=user_id)
    return (name, endpoint, model) if endpoint is not None else None


def resolve_catalog_fallback(
    config: GatewayConfig,
    model_selector: str,
    user_id: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
) -> tuple[str, ...]:
    """Empty when an alias, a static policy or a policy with ``eligibility`` claims the name, since each
    comes before a catalog spelling.
    """
    if _constrained_policy(config, model_selector, user_id, workspace_id):
        return ()
    if claimed_target(config, model_selector, user_id, workspace_id) is not None:
        return ()
    return resolve_catalog_offerings(model_selector, workspace_id=workspace_id)


class _ConstrainedPolicyNeedsPlan(ValueError):
    """The selector can be served only through a request-aware policy plan."""


def _constrained_policy(
    config: GatewayConfig, model_selector: str, user_id: str | None, workspace_id: uuid.UUID | None
) -> bool:
    """Whether the name is a routing policy with ``eligibility``, which only a request plan can serve.

    Looked up ahead of an alias: a stored alias and a stored policy in different scopes can share a name,
    and the completion routes serve the policy, so resolving the alias would serve its target with none of
    the policy's constraints.
    """
    spec = resolve_effective_policy(config, model_selector, user_id, workspace_id=workspace_id)
    return spec is not None and spec.eligibility is not None


def claimed_target(
    config: GatewayConfig,
    model_selector: str,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
    *,
    capability: EndpointCapability | None = None,
    allowlist: list[str] | None = None,
) -> str | None:
    alias = resolve_effective_alias(config, model_selector, user_id, workspace_id=workspace_id)
    if alias is not None:
        return alias
    # A dynamic policy is left unresolved: its candidate depends on request state this path cannot
    # see, and a default would serve the wrong model.
    return resolve_static_policy_target(
        config, model_selector, user_id, workspace_id=workspace_id, capability=capability, allowlist=allowlist
    )


def tinfoil_relay_only_detail(selector: str) -> str:
    return f"'{selector}' is served only through the Tinfoil relay, to a client that encrypts its requests"


def resolve_provider_selector(
    config: GatewayConfig,
    model_selector: str,
    user_id: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
    owned_endpoints: bool = False,
    tinfoil_relay: bool = False,
    capability: EndpointCapability | None = None,
    allowlist: list[str] | None = None,
) -> ResolvedProvider:
    """Tinfoil is served only through its relay: elsewhere the gateway would attest and encrypt for
    the caller and so read the plaintext.

    A catalog id, or a policy's catalog-id target, lands on its first offering whose provider has
    ``capability`` and which ``allowlist`` covers.
    """
    resolved = _resolve_selector(
        config,
        model_selector,
        user_id,
        workspace_id=workspace_id,
        owned_endpoints=owned_endpoints,
        capability=capability,
        allowlist=allowlist,
    )
    if resolved.provider == LLMProvider.TINFOIL and not tinfoil_relay:
        raise ValueError(tinfoil_relay_only_detail(model_selector))
    return resolved


def _filtered_offering(config: GatewayConfig, model_selector: str, best: str, workspace_id: uuid.UUID) -> str:
    """The best offering of a catalog ID the provider filters leave, or ``best`` where they leave
    none, so the refusal names what refused it.
    """
    # Imported here because both import this module.
    from gateway.services.model_access import workspace_serves_target
    from gateway.services.providers import workspace_provider_filters

    if not workspace_provider_filters(workspace_id):
        return best
    offerings = resolve_catalog_offerings(model_selector, workspace_id=workspace_id)
    return next((offering for offering in offerings if workspace_serves_target(config, workspace_id, offering)), best)


def _provider_can(
    config: GatewayConfig,
    offering: str,
    capability: EndpointCapability,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
) -> bool:
    try:
        provider = _resolve_selector(config, offering, user_id, workspace_id=workspace_id).provider
    except (ValueError, AnyLLMError):
        return False
    return provider_supports(provider, capability)


def _capable_offering(
    config: GatewayConfig,
    model_selector: str,
    best: str,
    capability: EndpointCapability,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
    allowlist: list[str] | None,
) -> str:
    """``best`` where no offering the key may use has the capability, so the refusal names what was reached."""
    # Imported here because it imports this module.
    from gateway.services.model_access import is_model_allowed, workspace_serves_target

    offerings = resolve_catalog_offerings(model_selector, workspace_id=workspace_id)
    for offering in dict.fromkeys((best, *offerings)):
        if workspace_id is not None and not workspace_serves_target(config, workspace_id, offering):
            continue
        if not is_model_allowed(allowlist, offering):
            continue
        if _provider_can(config, offering, capability, user_id, workspace_id):
            return offering
    return best


def _resolve_selector(
    config: GatewayConfig,
    model_selector: str,
    user_id: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
    owned_endpoints: bool = False,
    capability: EndpointCapability | None = None,
    allowlist: list[str] | None = None,
) -> ResolvedProvider:
    """user_id and workspace_id are omitted only for operator-configured selectors; omitting them
    for caller input would ignore the caller's own aliases.
    """
    if _constrained_policy(config, model_selector, user_id, workspace_id):
        raise _ConstrainedPolicyNeedsPlan("Routing policy requires an operation-aware request plan")
    alias = claimed_target(config, model_selector, user_id, workspace_id, capability=capability, allowlist=allowlist)
    if alias is None:
        # Consulted last and only for a selector naming no offering, so nothing sent verbatim is
        # rewritten; relabeled like an alias, priced on the target.
        alias = resolve_catalog_selector(model_selector, workspace_id=workspace_id)
        if alias is not None and workspace_id is not None:
            alias = _filtered_offering(config, model_selector, alias, workspace_id)
        if alias is not None and capability is not None:
            alias = _capable_offering(config, model_selector, alias, capability, user_id, workspace_id, allowlist)
        elif alias is None and capability is not None:
            # ``provider/model`` of an offering reads as that offering, though it also spells the catalog id.
            named = resolve_catalog_offerings(model_selector, workspace_id=workspace_id)
            if named and not _provider_can(config, named[0], capability, user_id, workspace_id):
                moved = _capable_offering(
                    config, model_selector, named[0], capability, user_id, workspace_id, allowlist
                )
                alias = moved if moved != named[0] else None
    if (
        alias is None
        and (written := split_selector(model_selector)) is not None
        and written[0] not in config.providers
        and (_hosted_names(written[0]) is None or org_key_slug_provider(written[0], workspace_id) is not None)
    ):
        # An organization key serves only the ids it offers, so an undated name reaches its one
        # dated build; a providers: instance sends any id as written.
        alias = resolve_undated_selector(model_selector, workspace_id=workspace_id)
    selector = alias if alias is not None else model_selector

    split = split_selector(selector)
    owned = _resolve_owned_endpoint(config, split, user_id, workspace_id) if owned_endpoints else None
    if owned is not None:
        name, endpoint, model = owned
        return ResolvedProvider(
            instance=name,
            provider=LLMProvider(endpoint.provider),
            model=model,
            kwargs=owned_endpoint_kwargs(endpoint),
            alias=model_selector if alias is not None else None,
            owned_endpoint=endpoint,
        )
    if split is not None and split[0] in config.providers:
        instance, model = split
        provider = LLMProvider(config.provider_instance_type(instance))
        return ResolvedProvider(
            instance=instance,
            provider=provider,
            model=model,
            kwargs=get_provider_kwargs(config, provider, instance=instance),
            alias=model_selector if alias is not None else None,
        )

    if split is not None and (slug_provider := org_key_slug_provider(split[0], workspace_id)) is not None:
        # An organization key with a custom endpoint, named by its slug: only that key serves it.
        instance, model = split
        return ResolvedProvider(
            instance=instance,
            provider=slug_provider,
            model=model,
            kwargs=get_provider_kwargs(config, slug_provider, instance=instance, workspace_id=workspace_id),
            alias=model_selector if alias is not None else None,
            on_organization_key=True,
        )

    if split is not None and (implementation := _hosted_names(split[0])) is not None:
        # Reached by name alone: an organization key for the implementation would send the request
        # to another endpoint.
        instance, model = split
        provider = LLMProvider(implementation)
        return ResolvedProvider(
            instance=instance,
            provider=provider,
            model=model,
            kwargs=get_provider_kwargs(config, provider, instance=instance),
            alias=model_selector if alias is not None else None,
        )

    # A registry-only gateway with no LLMProvider member cannot be keyed for pricing or budgets, so
    # it is rejected like an unknown provider.
    split_provider, model = AnyLLM.split_model_provider(selector)
    provider = LLMProvider(split_provider)
    return ResolvedProvider(
        instance=provider.value,
        provider=provider,
        model=model,
        kwargs=get_provider_kwargs(config, provider, instance=provider.value, workspace_id=workspace_id),
        alias=model_selector if alias is not None else None,
        on_organization_key=serves_on_organization_key(config, provider.value, provider, workspace_id=workspace_id),
    )


def resolve_static_policy_target(
    config: GatewayConfig,
    model_selector: str,
    user_id: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
    capability: EndpointCapability | None = None,
    allowlist: list[str] | None = None,
) -> str | None:
    """None for a non-policy, a dynamic policy (target depends on the request) or routing disabled;
    scoped like an alias.
    """
    spec = resolve_effective_policy(config, model_selector, user_id, workspace_id=workspace_id)
    if spec is None or spec.is_dynamic:
        return None
    offering = resolve_catalog_selector(spec.default_target, workspace_id=workspace_id)
    if offering is None:
        if capability is not None:
            # A ``provider/model`` target reads as that offering, though it also spells the catalog id.
            named = resolve_catalog_offerings(spec.default_target, workspace_id=workspace_id)
            if named and not _provider_can(config, named[0], capability, user_id, workspace_id):
                moved = _capable_offering(
                    config, spec.default_target, named[0], capability, user_id, workspace_id, allowlist
                )
                if moved != named[0]:
                    return moved
        return spec.default_target
    if workspace_id is not None:
        offering = _filtered_offering(config, spec.default_target, offering, workspace_id)
    if capability is not None:
        offering = _capable_offering(
            config, spec.default_target, offering, capability, user_id, workspace_id, allowlist
        )
    return offering


def normalize_pricing_key(config: GatewayConfig, raw_key: str) -> str:
    """A legacy provider/model key collapses onto provider:model; an unparseable key is returned
    unchanged.
    """
    split = split_selector(raw_key)
    if split is not None and (split[0] in config.providers or _hosted_names(split[0]) is not None):
        return f"{split[0]}:{split[1]}"
    try:
        provider, model = AnyLLM.split_model_provider(raw_key)
    # A pricing row left after its provider was removed raises AnyLLMError; return the key unchanged
    # rather than 500 the listing.
    except (ValueError, AnyLLMError):
        return raw_key
    return f"{provider_key(provider)}:{model}"


def is_deployment_instance_key(config: GatewayConfig, model_key: str) -> bool:
    """An instance:model key in config.providers dispatches on the deployment's credential; a bare
    provider:model key resolves to an organization's BYO key.
    """
    split = split_selector(model_key)
    return split is not None and split[0] in config.providers


_CONFIGURE_A_CREDENTIAL = (
    "An operator can add the provider as a hosted provider, or the organization can add its own provider key."
)


@dataclass(frozen=True)
class MissingCredential:
    """Answered 424, not 502, since clients retry 5xx and no retry supplies a key; an aliased
    request names the alias, not the hidden target.
    """

    provider: str
    env_var: str | None
    alias: str | None = None
    status_code: ClassVar[int] = 424
    code: ClassVar[str] = PROVIDER_NOT_CONFIGURED

    @classmethod
    def from_error(cls, exc: MissingApiKeyError) -> "MissingCredential":
        return cls(provider=exc.provider_name or "unknown", env_var=exc.env_var_name or None)

    def behind_alias(self, alias: str | None) -> "MissingCredential":
        return self if alias is None else replace(self, alias=alias)

    @property
    def detail(self) -> str:
        subject = (
            f"the provider behind model '{self.alias}'" if self.alias is not None else f"provider '{self.provider}'"
        )
        return f"No credential is configured for {subject}. {_CONFIGURE_A_CREDENTIAL}"


def missing_credential(exc: BaseException) -> MissingCredential | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, MissingApiKeyError):
            return MissingCredential.from_error(current)
        current = getattr(current, "original_exception", None)
    return None


def no_candidate_configured_detail(missing: Sequence[MissingCredential]) -> str:
    names = ", ".join(sorted({entry.provider for entry in missing})) or "unknown"
    return (
        f"No credential is configured for any provider this request could use ({len(missing)} attempts: {names}). "
        f"{_CONFIGURE_A_CREDENTIAL}"
    )


def with_request_fields(
    config: GatewayConfig, instance: str, request_fields: dict[str, Any], extras: Mapping[str, Any]
) -> dict[str, Any]:
    """Only the names the operator listed for this instance are forwarded in extra_body; an
    extra_body already on the fields keeps its entries.
    """
    allowed = (config.providers.get(instance) or {}).get("request_fields") or ()
    passed = {name: extras[name] for name in allowed if name in extras}
    if not passed:
        return request_fields
    return {**request_fields, "extra_body": {**passed, **(request_fields.get("extra_body") or {})}}
