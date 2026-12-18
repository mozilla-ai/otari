from dataclasses import dataclass, replace
from decimal import Decimal

import httpx

import any_search
from gateway.core.config import API_ROOT
from gateway.core.settings.tools import (
    BUILTIN_FETCH,
    NO_SEARCH_DEFAULT,
    ToolInstance,
    ToolKind,
    ToolSettings,
    configured_search_default,
    effective_search_instances,
)
from gateway.exceptions.tools_exceptions import (
    DirectSearchFailedError,
    SearchToolMisconfiguredError,
    SearchToolSelectionError,
)
from gateway.models.tools import ResolvedWebSearchConfig, WebSearchCredential
from gateway.schemas.tools import SearchRequest, SearchResponse
from gateway.services.tools._web_names import WEB_SEARCH_TOOL_NAME
from gateway.services.tools._web_provider_client import web_provider_client_for
from gateway.services.tools._web_search._default import direct_search_fallback
from gateway.services.tools._web_search._litellm import (
    SearchQuery,
    direct_count,
    litellm_native_options,
    litellm_results,
)
from gateway.services.tools._web_search._resolve import ResolvedSearch, resolve_search, resolve_search_on_key
from gateway.services.tools._web_tool_failure import WebToolFailure, failed_text
from gateway.types.tool_charges import InstanceRateKey, RateKey, describe_rate_key


@dataclass(frozen=True)
class DirectSearch:
    instance: ToolInstance
    resolved: ResolvedSearch
    query: SearchQuery
    credential: WebSearchCredential | None
    include_raw: bool

    @property
    def served_as(self) -> str:
        """The tool name a served search's response and usage row carry."""
        return WEB_SEARCH_TOOL_NAME if self.resolved.on_credential else self.instance.name


@dataclass(frozen=True)
class DirectSearchResult:
    response: SearchResponse
    cost: Decimal | None


def pick_direct_search_instance(config: ToolSettings, name: str | None) -> ToolInstance:
    instances = effective_search_instances(config)
    if not instances:
        legacy = legacy_search_instance(config)
        if legacy is not None and name is not None:
            if name != legacy.name:
                raise SearchToolSelectionError(f"Unknown search tool '{name}'. Available: {legacy.name}.")
            return legacy
        msg = (
            "No search tools are configured. Add one on the dashboard's Tools & Guardrails page "
            f"(or POST {API_ROOT}/search-tools), or declare one under 'search_tools' in your config file, "
            "supplied directly or through OTARI_CONFIG_YAML / OTARI_CONFIG_B64."
        )
        raise SearchToolSelectionError(msg)
    if name is None:
        name = _default_instance(config, instances)
    instance = instances.get(name)
    if instance is None:
        msg = f"Unknown search tool '{name}'. Available: {', '.join(sorted(instances))}."
        raise SearchToolSelectionError(msg)
    # Resolved here, before any workspace check, so an instance nothing can run
    # is refused whatever the workspace's policy says.
    resolve_search(config, None, requested=instance.name, request_options=None)
    if instance.library_backed and not instance.api_key and _requires_key(instance.provider):
        raise SearchToolMisconfiguredError(instance.name)
    return instance


def _requires_key(provider: str) -> bool:
    return any_search.AnySearch.get_provider_metadata(provider).requires_api_key


def legacy_search_instance(config: ToolSettings) -> ToolInstance | None:
    """Named after its provider, so a search instance of that name can later take its place
    unnoticed.
    """
    fallback = direct_search_fallback(config)
    if fallback is None:
        return None
    library_backed = fallback.provider in any_search.AnySearch.get_supported_providers()
    return ToolInstance(name=fallback.name, kind="search", provider=fallback.provider, library_backed=library_backed)


def unnamed_direct_search_tool(config: ToolSettings) -> str | None:
    try:
        return pick_direct_search_instance(config, None).name
    except SearchToolSelectionError:
        legacy = legacy_search_instance(config)
        return legacy.name if legacy is not None else None
    except SearchToolMisconfiguredError:
        return None


def direct_search_rate_key(config: ToolSettings, name: str) -> RateKey:
    resolved = resolve_search(config, None, requested=name, request_options=None)
    if resolved is None:
        raise SearchToolMisconfiguredError(name)
    return resolved.rate_keys[0]


def servable_direct_search_instances(config: ToolSettings) -> list[ToolInstance]:
    if (legacy := legacy_search_instance(config)) is not None:
        return [legacy]
    servable: list[ToolInstance] = []
    for name in sorted(effective_search_instances(config)):
        try:
            servable.append(pick_direct_search_instance(config, name))
        except (SearchToolSelectionError, SearchToolMisconfiguredError):
            continue
    return servable


def _default_instance(config: ToolSettings, instances: dict[str, ToolInstance]) -> str:
    """``none`` turns off only the in-loop tool's default, so here the only instance still serves."""
    named = configured_search_default(config)
    if named is not None and named != NO_SEARCH_DEFAULT:
        default = instances.get(named)
        if default is not None and default.library_backed:
            return named
    if len(instances) == 1:
        return next(iter(instances))
    msg = (
        "Several search tools are configured; name one in 'search_tool_name' or use "
        f"POST {API_ROOT}/search/{{tool}}. Available: {', '.join(sorted(instances))}."
    )
    raise SearchToolSelectionError(msg)


def resolve_direct_search(
    config: ToolSettings,
    instance: ToolInstance,
    policy: ResolvedWebSearchConfig | None,
    request: SearchRequest,
    *,
    named: bool,
) -> DirectSearch:
    organization_key = policy.credential if policy is not None and not named else None
    resolved = resolve_search(
        config,
        None,
        requested=instance.name,
        request_options=request.provider_options,
        direct_credential=organization_key,
    )
    if resolved is None:
        raise SearchToolMisconfiguredError(instance.name)
    return _direct_search(instance, resolved, policy, request, organization_key)


def organization_key_search_instance(policy: ResolvedWebSearchConfig | None) -> ToolInstance | None:
    """Named ``web_search``, as the in-loop tool is, so the key's tool list, the rate rules and the
    usage row read it as that tool.
    """
    credential = policy.credential if policy is not None else None
    if credential is None:
        return None
    library_backed = credential.provider in any_search.AnySearch.get_supported_providers()
    if not library_backed:
        return None
    return ToolInstance(
        name=WEB_SEARCH_TOOL_NAME, kind="search", provider=credential.provider, library_backed=library_backed
    )


def resolve_organization_key_search(
    instance: ToolInstance, policy: ResolvedWebSearchConfig | None, request: SearchRequest
) -> DirectSearch:
    credential = policy.credential if policy is not None else None
    resolved = (
        resolve_search_on_key(credential, name=instance.name, request_options=request.provider_options)
        if credential is not None
        else None
    )
    if resolved is None:
        raise SearchToolMisconfiguredError(instance.name)
    return _direct_search(instance, resolved, policy, request, credential)


def _direct_search(
    instance: ToolInstance,
    resolved: ResolvedSearch,
    policy: ResolvedWebSearchConfig | None,
    request: SearchRequest,
    organization_key: WebSearchCredential | None,
) -> DirectSearch:
    asked = SearchQuery(
        query=request.query,
        max_results=request.max_results,
        domain_filter=tuple(request.search_domain_filter or ()),
        country=request.country,
        max_tokens_per_page=request.max_tokens_per_page,
    )
    count = direct_count(
        resolved.provider,
        asked,
        layered=resolved.max_results,
        options=resolved.options,
        ceiling=_lowest(resolved.ceiling, policy.max_results if policy is not None else None),
    )
    return DirectSearch(
        instance=instance,
        resolved=resolved,
        query=replace(asked, max_results=count),
        credential=organization_key if resolved.on_credential else None,
        include_raw=request.include_raw,
    )


def _lowest(*ceilings: int | None) -> int | None:
    return min((ceiling for ceiling in ceilings if ceiling is not None), default=None)


def unpriced_direct_search_detail(search: DirectSearch) -> str:
    """Only the operator's price or override counts, since the deployment pays for the call."""
    rate_key = search.resolved.rate_keys[0]
    return direct_unpriced_detail(
        "search",
        search.instance.name,
        rate_key,
        gateway_tool_row=search.resolved.on_credential or not isinstance(rate_key, InstanceRateKey),
    )


def direct_unpriced_detail(kind: ToolKind, tool: str, rate_key: RateKey, *, gateway_tool_row: bool) -> str:
    if gateway_tool_row:
        missing = f"is priced at {describe_rate_key(rate_key)}, which has no pricing"
        how = (
            f"Set a per-request rate for it (POST {API_ROOT}/pricing, the pricing section of config.yml, "
            "or the dashboard's Web search pricing page)"
        )
    else:
        # The deployment pays for the call, so an organization's own override does not count.
        missing = "has no price the deployment's operator set"
        in_config = (
            "" if tool == BUILTIN_FETCH else ", or with price_per_call on its entry if it is declared in config.yml"
        )
        how = (
            f"Set one on the dashboard's Web search pricing page, with POST {API_ROOT}/pricing using kind "
            f"'{kind}' and the tool's name as model_key{in_config}"
        )
    plural = "searches" if kind == "search" else "fetches"
    return (
        f"A {kind} on '{tool}' {missing}, and require_pricing is on, so it is not run. "
        f"{how}; a zero rate is valid. Or set require_pricing to false to serve {plural} unpriced."
    )


async def run_direct_search(search: DirectSearch, client: httpx.AsyncClient) -> DirectSearchResult:
    """Its message, for the usage row and the log, holds only the failure's safe fields."""
    try:
        return await _on_any_search(search, client)
    except any_search.ProviderError as exc:
        failure = WebToolFailure.from_provider_error(exc)
    raise DirectSearchFailedError(
        failed_text(failure.provider, "search", failure.tag, failure.status),
        headers=failure.as_headers(),
        upstream_status=failure.status,
    )


async def _on_any_search(search: DirectSearch, client: httpx.AsyncClient) -> DirectSearchResult:
    # The count is always passed as max_results, so a native count option cannot pass the workspace's ceiling.
    resolved = search.resolved
    options = {**resolved.options, **litellm_native_options(resolved.provider, search.query, resolved.options)}
    async with any_search.AnySearch.create(
        resolved.provider,
        api_key=resolved.api_key,
        api_base=resolved.api_base,
        timeout=resolved.timeout,
        client=web_provider_client_for(client, tenant_endpoint=resolved.tenant_endpoint),
    ) as engine:
        result = await engine.search(search.query.query, max_results=search.query.max_results, **options)
    if result.error is not None:
        raise any_search.ProviderError(result.provider, result.error.status, result.error.tag)
    return DirectSearchResult(
        response=SearchResponse(
            search_tool=search.served_as,
            results=litellm_results(resolved.provider, search.query, result.hits),
            raw=result.raw if search.include_raw else None,
        ),
        cost=result.cost,
    )
