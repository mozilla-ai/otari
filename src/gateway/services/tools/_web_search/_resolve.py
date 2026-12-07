"""The resolver: which provider, key and options one web search or fetch runs with.

Search, in order:

1. ``requested``, the instance the direct endpoint picked, which only that
   endpoint sets. The instance runs with its own key, unless
   ``direct_credential``, the workspace's organization key for an unnamed
   call, is given: the key's provider, key and options then serve the call,
   and the instance keeps its name and timeout. On a deployment with no
   instance, ``requested`` may name the legacy settings' search instead.
2. Else the policy's credential: the workspace's organization key.
3. Else the in-loop default.
4. Else nothing, which the caller turns into its refusal.

Fetch, in order: ``requested``, the instance the direct endpoint picked, on
its own key unless ``direct_credential``, the workspace's organization fetch
key for an unnamed call, is given, which then serves the call under the
instance's name and timeout; for enrichment, the search instance's
``fetch_tool``; the policy's fetch credential; the fetch default, which falls
back to ``builtin_fetch``, so fetch always resolves. A search whose instance or
organization key sets ``fetch_tool`` to ``none`` has no enrichment, so no page
of its hits is read.

A credential whose provider this gateway cannot call is ignored with a
warning. A credential never takes what it lacks from the server: the result
carries its own key and base URL, ``""`` where it has none, which the
libraries read as passed rather than fall back to the environment, and a
credential without a key or base URL its provider needs is refused.

Options are layered lowest first: the instance's (the legacy settings' own,
for a search on them), the credential's, the workspace's and the request's. The direct
endpoint leaves out the workspace's, and the instance's when an organization
key serves the call. Fetch takes no workspace layer, which holds search
options, and a request layer on the direct endpoint alone. The count the
layers name is taken out of the options, for the caller to apply as its door
does. The count the instance's or the credential's own options name is the
search's ceiling: a later layer lowers the count and never raises it. Each
option is checked as the instance's are: a
request's option the provider does not take, or takes only from the
deployment, is refused, and the other layers' are dropped with a warning that
names the layer and the key, never the value. On a deployment-paid tool whose
provider reports no cost, a native tenant option must also be on that provider's
allowlist, so an option not reviewed for its cost fails closed.
"""

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import any_fetch
import any_search
from gateway.core.settings.tools import (
    BUILTIN_FETCH,
    BUILTIN_FETCH_INSTANCE,
    BUILTIN_FETCH_PROVIDER,
    NO_FETCH_TOOL,
    SynthesizedSearchInstance,
    ToolInstance,
    ToolKind,
    ToolSettings,
    configured_fetch_default,
    default_api_base,
    effective_fetch_instances,
    effective_search_instances,
    inherits_web_search_engines,
    option_problems,
    shared_parameters,
    validate_search_tool_transport,
)
from gateway.exceptions.tools_exceptions import (
    SearchToolMisconfiguredError,
    SearchToolNotFoundError,
    WebSearchCredentialRefusedError,
    WebSearchOptionRefusedError,
)
from gateway.log_config import logger
from gateway.models.tools import (
    ResolvedWebSearchConfig,
    WebFetchCredential,
    WebSearchCredential,
    WebToolCredential,
)
from gateway.services.tools._web_names import WEB_FETCH_TOOL_NAME, WEB_SEARCH_TOOL_NAME
from gateway.services.tools._web_search._cost_tier import refused_cost_tier, refused_count
from gateway.services.tools._web_search._default import direct_search_fallback, in_loop_default
from gateway.services.tools._web_search._tenant_options import tenant_options
from gateway.services.web_retrieval_network import NETWORK_DEADLINE_SECONDS
from gateway.types.tool_charges import (
    ORGANIZATION_KEY_LABEL_PREFIX,
    RateKey,
    gateway_tool_pricing_key,
    instance_rate_key,
)

# How long a call may take when its instance sets no timeout: 30 seconds on
# the direct endpoint and 15 in the loop. The built-in fetcher keeps its own
# deadline.
DIRECT_TIMEOUT_S = 30.0
IN_LOOP_TIMEOUT_S = 15.0

# The ``otari:<tool>`` row of each kind, which prices a call on an organization key and a search
# on the legacy settings.
_SEARCH_FALLBACK_RATE = gateway_tool_pricing_key(WEB_SEARCH_TOOL_NAME)
_FETCH_FALLBACK_RATE = gateway_tool_pricing_key(WEB_FETCH_TOOL_NAME)
_NO_OPTIONS: Mapping[str, Any] = MappingProxyType({})
# How a warning names the layer a credential's options come from.
_CREDENTIAL_LAYER = "the organization's key"


@dataclass(frozen=True, kw_only=True)
class _Resolved:
    """What both results carry.

    ``name`` is the instance's, ``None`` where a credential serves an in-loop
    call. ``api_key`` and ``api_base`` go to the library as they are, ``""``
    meaning none. ``options`` are the layered options without the count, for
    the caller to apply as its door does. ``label`` and
    ``rate_keys`` are what billing records. ``on_credential`` says
    a credential serves the call rather than an instance, and ``tenant_endpoint``
    that the credential names its own ``api_base``, which a tenant chose.
    """

    name: str | None
    provider: str
    api_key: str = field(repr=False)
    api_base: str = field(repr=False)
    options: Mapping[str, Any] = field(repr=False, hash=False)
    timeout: float
    label: str | None
    rate_keys: tuple[RateKey, ...]
    on_credential: bool = False
    tenant_endpoint: bool = False


@dataclass(frozen=True, kw_only=True)
class ResolvedSearch(_Resolved):
    """What one web search runs on.

    ``max_results`` is the count the layered options name, and ``ceiling`` the
    most results the search returns: the count the options of the instance or
    the credential serving it name. ``max_results`` is never above it.
    ``fetch_tool`` is the instance's enrichment, ``none`` where no page of its
    hits is read.
    """

    max_results: int | None
    ceiling: int | None = None
    fetch_tool: str | None = None


@dataclass(frozen=True, kw_only=True)
class ResolvedFetch(_Resolved):
    """What one web fetch runs on, always through any-fetch: the count is ``max_chars``."""

    max_chars: int | None


@dataclass(frozen=True)
class InLoopSearch:
    """What one request's in-loop searches run on through the libraries, and the fetch that enriches their hits.

    ``enrichment`` is ``None`` where the search reads no page of its hits.
    """

    search: ResolvedSearch
    enrichment: ResolvedFetch | None


def resolve_in_loop_search(
    config: ToolSettings, policy: ResolvedWebSearchConfig | None, *, request_options: Mapping[str, Any] | None = None
) -> InLoopSearch | None:
    """The in-loop search on the libraries, or ``None`` when there is nothing to search with.

    Raises what :func:`resolve_search` raises for a request option the provider
    does not take, and what it and :func:`resolve_fetch` raise for a credential
    they cannot use.
    """
    search = resolve_search(config, policy, requested=None, request_options=request_options)
    return in_loop_search_for(config, policy, search) if search is not None else None


def in_loop_search_for(
    config: ToolSettings, policy: ResolvedWebSearchConfig | None, search: ResolvedSearch
) -> InLoopSearch:
    """``search`` with the fetch that enriches its hits, none for a search whose ``fetch_tool`` is ``none``.

    Raises what :func:`resolve_fetch` raises for a fetch credential it cannot use.
    """
    if search.fetch_tool == NO_FETCH_TOOL:
        # Before the fetch is resolved, so a fetch credential this search never uses cannot refuse it.
        return InLoopSearch(search, None)
    return InLoopSearch(search, resolve_fetch(config, policy, requested=None, for_search=search))


def resolve_search(
    config: ToolSettings,
    policy: ResolvedWebSearchConfig | None,
    *,
    requested: str | None,
    request_options: Mapping[str, Any] | None,
    direct_credential: WebSearchCredential | None = None,
) -> ResolvedSearch | None:
    """The search one call runs on, or ``None`` when there is nothing to search with.

    The direct endpoint passes the instance it picked as ``requested`` and,
    for an unnamed call, the workspace's organization key as
    ``direct_credential``; the in-loop tool passes neither.

    Raises :class:`WebSearchOptionRefusedError` for a request option the
    provider does not take from a request, :class:`WebSearchCredentialRefusedError`
    for a credential its provider cannot be called with,
    :class:`SearchToolNotFoundError` for a ``requested`` name no search instance
    has, which the direct endpoint answers before it calls this, and
    :class:`SearchToolMisconfiguredError` for a ``requested`` instance nothing can run.
    """
    request = request_options or _NO_OPTIONS
    if requested is not None:
        instance = effective_search_instances(config).get(requested)
        if instance is None:
            return _search_on_fallback(config, requested, direct_credential, request)
        timeout = instance.timeout or DIRECT_TIMEOUT_S
        if direct_credential is not None:
            on_key = _search_on_credential(direct_credential, name=instance.name, timeout=timeout, request=request)
            if on_key is not None:
                return on_key
        return _search_on_instance(config, instance, in_loop=False, request=request)
    workspace = (policy.provider_options if policy is not None else None) or _NO_OPTIONS
    if policy is not None and policy.credential is not None:
        on_key = _search_on_credential(
            policy.credential, name=None, timeout=IN_LOOP_TIMEOUT_S, workspace=workspace, request=request
        )
        if on_key is not None:
            return on_key
    default = in_loop_default(config)
    if isinstance(default, SynthesizedSearchInstance):
        return _search_on_synthesized(default, workspace=workspace, request=request)
    if default is not None:
        return _search_on_instance(config, default, in_loop=True, workspace=workspace, request=request)
    return None


def resolve_search_on_key(
    credential: WebSearchCredential, *, name: str, request_options: Mapping[str, Any] | None
) -> ResolvedSearch | None:
    """A direct search no instance stands behind, on the organization's key alone, as ``name``.

    ``None`` for a key whose provider this gateway cannot call. Raises what
    :func:`resolve_search` raises for the request's options and the key.
    """
    return _search_on_credential(
        credential, name=name, timeout=DIRECT_TIMEOUT_S, request=request_options or _NO_OPTIONS
    )


def search_resolves(config: ToolSettings, policy: ResolvedWebSearchConfig | None) -> bool:
    """Whether a declared ``otari_web_search`` under ``policy`` finds something to run on, as admission resolves it.

    That includes the fetch enriching its hits, whose key admission resolves with it.
    """
    try:
        search = resolve_search(config, policy, requested=None, request_options=None)
        if search is None:
            return False
        in_loop_search_for(config, policy, search)
    except WebSearchCredentialRefusedError:
        # Admission refuses the request on a key its provider cannot be called with.
        return False
    return True


def fetch_resolves(config: ToolSettings, policy: ResolvedWebSearchConfig | None) -> bool:
    """Whether a declared ``otari_web_fetch`` under ``policy`` resolves, as admission resolves it."""
    try:
        resolve_fetch(config, policy, requested=None, for_search=None)
    except WebSearchCredentialRefusedError:
        return False
    return True


def resolve_fetch(
    config: ToolSettings,
    policy: ResolvedWebSearchConfig | None,
    *,
    requested: str | None,
    for_search: ResolvedSearch | None,
    request_options: Mapping[str, Any] | None = None,
    direct_credential: WebFetchCredential | None = None,
) -> ResolvedFetch:
    """The fetch one call runs on: the fetch tool's when ``for_search`` is ``None``, else that search's enrichment.

    The direct endpoint passes the instance it picked as ``requested``, the
    request's options and, for an unnamed call, the workspace's organization
    fetch key as ``direct_credential``; the in-loop tool passes none of them.
    Raises :class:`WebSearchOptionRefusedError` for a request option the
    provider does not take from a request, :class:`WebSearchCredentialRefusedError`
    for a fetch credential without what its provider needs, and
    :class:`SearchToolNotFoundError` for a ``requested`` name no fetch instance has.
    """
    request = request_options or _NO_OPTIONS
    instances = served_fetch_instances(config)
    if requested is not None:
        if (named := instances.get(requested)) is None:
            raise SearchToolNotFoundError(requested)
        timeout = named.timeout or DIRECT_TIMEOUT_S
        if direct_credential is not None:
            on_key = _fetch_on_credential(direct_credential, name=named.name, timeout=timeout, request=request)
            if on_key is not None:
                return on_key
        return _fetch_on_instance(named, timeout=timeout, request=request)
    if for_search is not None and for_search.fetch_tool is not None:
        if (chosen := instances.get(for_search.fetch_tool)) is not None:
            return _fetch_on_instance(chosen)
    if policy is not None and policy.fetch_credential is not None:
        if (on_key := _fetch_on_credential(policy.fetch_credential)) is not None:
            return on_key
    return _fetch_on_instance(instances.get(configured_fetch_default(config)) or instances[BUILTIN_FETCH])


def builtin_fetch_resolved() -> ResolvedFetch:
    """``builtin_fetch`` as :func:`resolve_fetch` answers it, for code that holds no config."""
    return _fetch_on_instance(BUILTIN_FETCH_INSTANCE)


def served_fetch_instances(config: ToolSettings) -> dict[str, ToolInstance]:
    """The fetch instances any-fetch can run, each other one left out with a warning, as if it named nothing.

    Any-fetch runs an instance when it serves the provider and the provider takes the value of its cost tier.
    """
    served = set(any_fetch.AnyFetch.get_supported_providers())
    instances: dict[str, ToolInstance] = {}
    for name, instance in effective_fetch_instances(config).items():
        if instance.provider not in served:
            _warn_once(
                "Fetch instance '%s' is left out: any-fetch does not serve its provider %s", name, instance.provider
            )
        elif (tier := refused_cost_tier(instance)) is not None:
            _warn_once(
                "Fetch instance '%s' is left out: %s does not take the value of its option '%s'",
                name,
                instance.provider,
                tier,
            )
        else:
            instances[name] = instance
    return instances


def _search_on_instance(
    config: ToolSettings,
    instance: ToolInstance,
    *,
    in_loop: bool,
    workspace: Mapping[str, Any] = _NO_OPTIONS,
    request: Mapping[str, Any],
) -> ResolvedSearch:
    """A search on ``instance``: its layered options and the rate keys it is billed under."""
    if not instance.library_backed:
        # Before the provider's metadata is looked up, which a provider any-search does not serve has none of.
        raise SearchToolMisconfiguredError(instance.name)
    if refused_cost_tier(instance) is not None or refused_count(instance):
        # Before the options are layered, which would drop the value with a warning for a call that does not run.
        raise SearchToolMisconfiguredError(instance.name)
    own = dict(instance.options)
    # Contract C8: a searxng instance that names no engines searches the deployment's.
    if inherits_web_search_engines(instance.provider, own) and config.web_search_engines:
        own["engines"] = config.web_search_engines
    options = _layered(
        "search",
        instance.provider,
        checked=True,
        deployment_paid=True,
        instance=(f"search instance '{instance.name}'", own, instance.dropped_options),
        workspace=workspace,
        request=request,
    )
    api_base = _base(instance.api_base or default_api_base(config, instance.provider))
    if any_search.AnySearch.get_provider_metadata(instance.provider).requires_api_base and not api_base:
        # A provider needing an address with none of its own or to inherit.
        raise SearchToolMisconfiguredError(instance.name)
    try:
        # Load checks the instance's own base; an inherited one is checked here.
        validate_search_tool_transport(instance.name, api_base, instance.api_key)
    except ValueError as exc:
        raise SearchToolMisconfiguredError(instance.name, str(exc)) from None
    ceiling = _ceiling(own)
    label = f"{instance.provider}:{instance.name}"
    return ResolvedSearch(
        name=instance.name,
        provider=instance.provider,
        api_key=instance.api_key or "",
        api_base=api_base,
        options=MappingProxyType(options),
        max_results=_capped(_count(options, "max_results"), ceiling),
        ceiling=ceiling,
        timeout=instance.timeout or (IN_LOOP_TIMEOUT_S if in_loop else DIRECT_TIMEOUT_S),
        label=label,
        rate_keys=_instance_rate_keys("search", instance),
        fetch_tool=instance.fetch_tool,
    )


def _search_on_fallback(
    config: ToolSettings,
    requested: str,
    direct_credential: WebSearchCredential | None,
    request: Mapping[str, Any],
) -> ResolvedSearch:
    """A direct search on the legacy settings' backend, which a deployment with no instance serves by name."""
    fallback = direct_search_fallback(config)
    if fallback is None or fallback.name != requested:
        raise SearchToolNotFoundError(requested)
    if direct_credential is not None:
        on_key = _search_on_credential(direct_credential, name=fallback.name, timeout=DIRECT_TIMEOUT_S, request=request)
        if on_key is not None:
            return on_key
    return _search_on_synthesized(fallback, workspace=_NO_OPTIONS, request=request, timeout=DIRECT_TIMEOUT_S)


def _search_on_synthesized(
    synthesized: SynthesizedSearchInstance,
    *,
    workspace: Mapping[str, Any],
    request: Mapping[str, Any],
    timeout: float = IN_LOOP_TIMEOUT_S,
) -> ResolvedSearch:
    legacy = {**synthesized.options, **({"engines": ",".join(synthesized.engines)} if synthesized.engines else {})}
    options = _layered(
        "search",
        synthesized.provider,
        checked=True,
        deployment_paid=True,
        instance=("legacy search settings", legacy, frozenset()),
        workspace=workspace,
        request=request,
    )
    max_results = _count(options, "max_results")
    return ResolvedSearch(
        name=synthesized.name,
        provider=synthesized.provider,
        api_key=synthesized.api_key or "",
        api_base=_base(synthesized.api_base),
        options=MappingProxyType(options),
        max_results=max_results,
        timeout=timeout,
        label=_SEARCH_FALLBACK_RATE,
        rate_keys=(_SEARCH_FALLBACK_RATE,),
    )


def _search_on_credential(
    credential: WebSearchCredential,
    *,
    name: str | None,
    timeout: float,
    workspace: Mapping[str, Any] = _NO_OPTIONS,
    request: Mapping[str, Any],
) -> ResolvedSearch | None:
    """The search a credential serves, or ``None`` for one whose provider this gateway cannot call."""
    provider = credential.provider
    if provider not in any_search.AnySearch.get_supported_providers():
        _ignore(credential, "search")
        return None
    metadata = any_search.AnySearch.get_provider_metadata(provider)
    requires_key, default_base = credential_needs_api_key(metadata), metadata.default_api_base
    requires_base = metadata.requires_api_base and not default_base
    _check(credential, requires_key=requires_key, requires_base=requires_base)
    options = _layered(
        "search",
        provider,
        checked=True,
        deployment_paid=False,
        credential=(_CREDENTIAL_LAYER, credential.options),
        workspace=workspace,
        request=request,
    )
    ceiling = _ceiling(credential.options)
    label, rate_keys = _credential_billing(credential, _SEARCH_FALLBACK_RATE)
    return ResolvedSearch(
        name=name,
        provider=provider,
        api_key=credential.api_key or "",
        api_base=_base(credential.api_base or default_base),
        options=MappingProxyType(options),
        max_results=_capped(_count(options, "max_results"), ceiling),
        ceiling=ceiling,
        timeout=timeout,
        label=label,
        rate_keys=rate_keys,
        on_credential=True,
        tenant_endpoint=_base(credential.api_base) != "",
        fetch_tool=None if credential.reads_pages else NO_FETCH_TOOL,
    )


def _instance_rate_keys(kind: Literal["search", "fetch"], instance: ToolInstance) -> tuple[RateKey, ...]:
    """The instance's own rate key, the only row that prices its calls."""
    return (instance_rate_key(kind, instance.name, instance.provider),)


def _fetch_on_instance(
    instance: ToolInstance, *, timeout: float | None = None, request: Mapping[str, Any] = _NO_OPTIONS
) -> ResolvedFetch:
    """A fetch on ``instance``: its checked options, its label and the rate keys it is billed under.

    ``timeout`` is the direct endpoint's, which the built-in fetcher's own
    deadline replaces; in the loop the instance's own timeout, else the loop's.
    """
    options = _layered(
        "fetch",
        instance.provider,
        checked=True,
        deployment_paid=True,
        instance=(f"fetch instance '{instance.name}'", instance.options, instance.dropped_options),
        request=request,
    )
    max_chars = _count(options, "max_chars")
    label = f"{instance.provider}:{instance.name}"
    return ResolvedFetch(
        name=instance.name,
        provider=instance.provider,
        api_key=instance.api_key or "",
        api_base=_base(
            instance.api_base or any_fetch.AnyFetch.get_provider_metadata(instance.provider).default_api_base
        ),
        options=MappingProxyType(options),
        max_chars=max_chars,
        timeout=(
            NETWORK_DEADLINE_SECONDS
            if instance.provider == BUILTIN_FETCH_PROVIDER
            else timeout or instance.timeout or IN_LOOP_TIMEOUT_S
        ),
        label=label,
        rate_keys=_instance_rate_keys("fetch", instance),
    )


def _fetch_on_credential(
    credential: WebFetchCredential,
    *,
    name: str | None = None,
    timeout: float = IN_LOOP_TIMEOUT_S,
    request: Mapping[str, Any] = _NO_OPTIONS,
) -> ResolvedFetch | None:
    """The fetch a credential serves, or ``None`` for one whose provider this gateway cannot call.

    ``name`` and ``timeout`` are the instance's on the direct endpoint, where
    the key serves the call in the instance's place.
    """
    provider = credential.provider
    if provider == BUILTIN_FETCH_PROVIDER or provider not in any_fetch.AnyFetch.get_supported_providers():
        _ignore(credential, "fetch")
        return None
    metadata = any_fetch.AnyFetch.get_provider_metadata(provider)
    _check(
        credential,
        requires_key=credential_needs_api_key(metadata),
        requires_base=metadata.requires_api_base and not metadata.default_api_base,
    )
    options = _layered(
        "fetch",
        provider,
        checked=True,
        deployment_paid=False,
        credential=(_CREDENTIAL_LAYER, credential.options),
        request=request,
    )
    max_chars = _count(options, "max_chars")
    label, rate_keys = _credential_billing(credential, _FETCH_FALLBACK_RATE)
    return ResolvedFetch(
        name=name,
        provider=provider,
        api_key=credential.api_key or "",
        api_base=_base(credential.api_base or metadata.default_api_base),
        options=MappingProxyType(options),
        max_chars=max_chars,
        timeout=timeout,
        label=label,
        rate_keys=rate_keys,
        on_credential=True,
        tenant_endpoint=_base(credential.api_base) != "",
    )


def _ignore(credential: WebToolCredential, kind: ToolKind) -> None:
    _warn_once(
        "Ignoring %s for %s, a provider this gateway cannot %s with",
        _CREDENTIAL_LAYER,
        credential.provider,
        kind,
    )


def credential_needs_api_key(metadata: any_search.ProviderMetadata | any_fetch.ProviderMetadata) -> bool:
    """Whether an organization's key on the provider must carry an API key.

    A key brings the organization's own account or its own server. A provider
    that requires a key, or that has an address of its own, takes the account:
    without one, a call would run keyless from this deployment's address, under
    the allowance the provider gives that address.
    """
    return metadata.requires_api_key or bool(metadata.default_api_base)


def _check(credential: WebToolCredential, *, requires_key: bool, requires_base: bool) -> None:
    """Refuse a credential that would run on the server's own settings or address."""
    if requires_key and not credential.api_key:
        raise WebSearchCredentialRefusedError(
            credential.provider, "carries no API key, which every key on this provider must carry"
        )
    if requires_base and not _base(credential.api_base):
        raise WebSearchCredentialRefusedError(credential.provider, "carries no base URL, which the provider requires")


def _credential_billing(credential: WebToolCredential, rate_key: str) -> tuple[str | None, tuple[RateKey, ...]]:
    """The label and rate keys of a call a credential serves, priced under its tool's ``otari:<tool>`` row."""
    return f"{ORGANIZATION_KEY_LABEL_PREFIX}{credential.provider}", (rate_key,)


def _layered(
    kind: ToolKind,
    provider: str,
    *,
    checked: bool,
    deployment_paid: bool = True,
    instance: tuple[str, Mapping[str, Any], frozenset[str]] | None = None,
    credential: tuple[str, Mapping[str, Any]] | None = None,
    workspace: Mapping[str, Any] = _NO_OPTIONS,
    request: Mapping[str, Any] = _NO_OPTIONS,
) -> dict[str, Any]:
    """The options a call runs with, layered lowest first.

    ``instance`` is the instance's layer with the keys its load recorded as
    breaking the rules; ``credential`` is a credential's. ``deployment_paid``
    applies the native-option allowlist to tenant layers and is false only for
    an organization-owned credential. Unless ``checked``, the layers pass as
    they are. Each dropped option is warned about once, not on every call.
    """
    instance_name, instance_options, broken = instance or ("", _NO_OPTIONS, frozenset())
    credential_name, credential_options = credential or ("", _NO_OPTIONS)
    if not checked:
        return {**instance_options, **credential_options, **workspace, **request}
    metadata = _metadata(kind, provider)
    operator_only = configuration_only_options(metadata)
    allowed = tenant_options(kind, provider, reports_cost=metadata.reports_cost) if deployment_paid else None
    if refused := _tenant_problems(kind, provider, request, operator_only, allowed):
        key, problem = next(iter(refused.items()))
        raise WebSearchOptionRefusedError(key, problem)
    return {
        **_kept(
            instance_options,
            instance_name,
            provider,
            {key: f"option '{key}' broke the rules at load" for key in broken},
        ),
        **_kept(credential_options, credential_name, provider, option_problems(kind, provider, credential_options)),
        **_kept(
            workspace,
            "the workspace's provider_options",
            provider,
            _tenant_problems(kind, provider, workspace, operator_only, allowed),
        ),
        **request,
    }


def _metadata(kind: ToolKind, provider: str) -> any_search.ProviderMetadata | any_fetch.ProviderMetadata:
    return (
        any_search.AnySearch.get_provider_metadata(provider)
        if kind == "search"
        else any_fetch.AnyFetch.get_provider_metadata(provider)
    )


def configuration_only_options(metadata: any_search.ProviderMetadata | any_fetch.ProviderMetadata) -> frozenset[str]:
    """The provider's options that only a tool's configuration sets, never a workspace or a request.

    They are the options its library marks operator-only, and its cost tier
    when the provider does not report what a call cost: the tool is priced for
    the tier its configuration picks, so a request that picked another would
    be billed at the wrong price. A cost tier stays open where the provider
    reports the cost, since that cost is what the call is billed.
    """
    return frozenset(
        option.name
        for option in metadata.options
        if option.operator_only or (option.cost_tier and not metadata.reports_cost)
    )


def _tenant_problems(
    kind: ToolKind,
    provider: str,
    options: Mapping[str, Any],
    operator_only: frozenset[str],
    allowed: frozenset[str] | None,
) -> dict[str, str]:
    """Why each of a workspace's or a request's options cannot reach the provider.

    The provider does not take it or its value, only the deployment sets it, or a deployment-paid
    tool whose provider reports no cost does not allowlist it for tenants.
    """
    problems = option_problems(kind, provider, options)
    shared = shared_parameters(kind)
    for key in options:
        if key in operator_only and key not in problems:
            problems[key] = f"option '{key}' is set only by the deployment"
        elif allowed is not None and key not in shared and key not in allowed and key not in problems:
            problems[key] = f"option '{key}' is not allowed on a deployment-paid tool"
    return problems


def _kept(options: Mapping[str, Any], layer: str, provider: str, problems: Mapping[str, str]) -> dict[str, Any]:
    """The layer's options without those that have a problem, each dropped with a warning that never shows its value."""
    kept: dict[str, Any] = {}
    for key, value in options.items():
        if key in problems:
            _warn_once("Dropping an option of %s for %s: %s.", layer, provider, problems[key])
        else:
            kept[key] = value
    return kept


@functools.lru_cache(maxsize=1024)
def _warn_once(template: str, *args: str) -> None:
    """Log a warning the first time it is due, rather than on every call that meets the same problem."""
    logger.warning(template, *args)


def _base(api_base: str | None) -> str:
    """A base URL as the library takes it: without surrounding blanks or a trailing slash, ``""`` for none."""
    return (api_base or "").strip().rstrip("/")


def _count(options: dict[str, Any], key: str) -> int | None:
    """Take the count out of the options: a positive whole number, else nothing."""
    value = options.pop(key, None)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _ceiling(own: Mapping[str, Any]) -> int | None:
    """The most results a search returns: the count its instance's or its credential's own options name."""
    return _count(dict(own), "max_results")


def _capped(count: int | None, ceiling: int | None) -> int | None:
    """``count`` lowered to ``ceiling``, which is also the count where a later layer unset it."""
    if ceiling is None:
        return count
    return ceiling if count is None else min(count, ceiling)
