"""Connection tests for search and fetch instances: one search or one fetch, reported without its content.

An instance is tested as the resolver will call it, through any-search or
any-fetch on the app's web provider client; a ``searxng`` instance with what
it inherits from the legacy settings (contract C8). ``builtin_fetch`` fetches as a fetch tool call
does: through any-fetch, on the built-in fetcher's own retrieval client, with
no domain policy and no private hosts. The answer says whether the call worked,
the error's tag when it did not, and how many hits or characters came back.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import httpx

import any_fetch
import any_search
from gateway.core.config import GatewayConfig
from gateway.core.settings.tools import (
    BUILTIN_FETCH_PROVIDER,
    SEARCH_PROVIDERS_REQUIRING_API_BASE,
    ToolInstance,
    ToolKind,
    effective_fetch_instances,
    effective_search_instances,
    instance_from_entry,
)
from gateway.exceptions.tools_exceptions import (
    SearchToolMisconfiguredError,
    SearchToolNotFoundError,
    SearchToolRefusedError,
)
from gateway.log_config import logger
from gateway.schemas.tools import SearchToolTestResponse
from gateway.services.tools._search_tool_writes import check_tool_entry, check_tool_name_is_free, check_tool_write
from gateway.services.tools._web_fetch import retrieval_client
from gateway.services.tools._web_search import refused_cost_tier, refused_count, resolve_search
from gateway.services.web_retrieval_policy import DomainPolicy


def instance_to_test(config: GatewayConfig, name: str) -> tuple[ToolInstance, Mapping[str, Any]]:
    """The configured or stored instance called ``name``, and its entry.

    A search instance wins, as it does in the maps. ``builtin_fetch``, which no
    entry declares, comes with an empty one.
    """
    if (search := effective_search_instances(config).get(name)) is not None:
        return search, config.search_tools[name]
    if (fetch := effective_fetch_instances(config).get(name)) is not None:
        return fetch, config.fetch_tools.get(name, {})
    raise SearchToolNotFoundError(name)


def unsaved_instance_to_test(
    config: GatewayConfig, name: str, entry: Mapping[str, Any], *, kind: ToolKind
) -> ToolInstance:
    """An instance not saved yet, held to the checks its create would meet.

    So a test never passes what cannot be saved. Checked against the instances
    this worker has loaded.
    """
    check_tool_entry(name, entry, kind=kind, inherited_api_base=config.web_search_url)
    check_tool_write(
        config,
        name,
        entry,
        kind=kind,
        sets_name=True,
        sets_options=entry.get("options") is not None,
        sets_fetch_tool=True,
    )
    check_tool_name_is_free(config, name, kind)
    return instance_from_entry(kind, name, entry)


def check_test_input(instance: ToolInstance, *, query: str | None, url: str | None) -> None:
    """A search instance is tested with a query, a fetch instance with a URL."""
    if instance.kind == "search" and not query:
        raise SearchToolRefusedError("A search instance is tested with a 'query'.")
    if instance.kind == "fetch" and not url:
        raise SearchToolRefusedError("A fetch instance is tested with a 'url'.")


def _library_call(instance: ToolInstance) -> tuple[dict[str, Any], dict[str, Any]]:
    """What a library provider is built and called with: the instance's settings and options as the resolver sends them.

    The instance's own key and base URL, never the environment's: the libraries
    read a provider's variable when none is passed, and an empty one counts as
    passed. Options leave out the ones the rules drop.
    """
    default_timeout = any_search.DEFAULT_TIMEOUT if instance.kind == "search" else any_fetch.DEFAULT_TIMEOUT
    settings = {
        "api_key": instance.api_key or "",
        "api_base": instance.api_base or "",
        "timeout": instance.timeout or default_timeout,
    }
    kept = {key: value for key, value in instance.options.items() if key not in instance.dropped_options}
    return settings, kept


async def _test_with_library(
    instance: ToolInstance, *, query: str | None, url: str | None, client: httpx.AsyncClient
) -> SearchToolTestResponse:
    """One search or fetch through any-search or any-fetch, on ``client``."""
    settings, options = _library_call(instance)
    try:
        if instance.kind == "search":
            async with any_search.AnySearch.create(instance.provider, **settings, client=client) as engine:
                result = await engine.search(str(query), **options)
            if result.error is not None:
                return SearchToolTestResponse(ok=False, error=result.error.tag)
            return SearchToolTestResponse(ok=True, hits=len(result.hits))
        async with any_fetch.AnyFetch.create(instance.provider, **settings, client=client) as fetcher:
            page = await fetcher.fetch(str(url), **options)
        if page.error is not None:
            return SearchToolTestResponse(ok=False, error=page.error.tag)
        return SearchToolTestResponse(ok=True, characters=len(page.text))
    except (any_search.ProviderError, any_fetch.ProviderError) as exc:
        return SearchToolTestResponse(ok=False, error=exc.tag)
    except (any_search.AnySearchError, any_fetch.AnyFetchError) as exc:
        # A key or option the provider cannot run with: the instance's to fix.
        raise SearchToolRefusedError(str(exc)) from None


async def _test_builtin_fetch(config: GatewayConfig, url: str) -> SearchToolTestResponse:
    """One fetch through otari's own fetcher, on a retrieval client like a fetch tool call's, opened for it."""
    async with retrieval_client(trust_env_proxy=config.web_retrieval_trust_env_proxy) as client:
        try:
            async with any_fetch.AnyFetch.create(
                BUILTIN_FETCH_PROVIDER, client=client, policy=DomainPolicy()
            ) as fetcher:
                page = await fetcher.fetch(url)
        except any_fetch.ProviderError as exc:
            return SearchToolTestResponse(ok=False, error=exc.tag)
    return SearchToolTestResponse(ok=True, characters=len(page.text))


async def _test_inheriting_search(
    config: GatewayConfig, instance: ToolInstance, entry: Mapping[str, Any], query: str, client: httpx.AsyncClient
) -> SearchToolTestResponse:
    """One search on an instance that can inherit the legacy settings, with what it inherits."""
    name = instance.name
    try:
        # Resolved as the direct endpoint resolves it, against this entry alone,
        # so an unsaved one inherits web_search_url and the engines the same way.
        unsaved = config.model_copy(update={"search_tools": {name: dict(entry)}})
        resolved = resolve_search(unsaved, None, requested=name, request_options=None)
    except SearchToolMisconfiguredError as exc:
        raise SearchToolRefusedError(str(exc)) from None
    if resolved is None:
        # Unreachable: a named instance resolves or raises.
        raise SearchToolRefusedError(f"Search tool '{name}' is not configured correctly.")
    count = {} if resolved.max_results is None else {"max_results": resolved.max_results}
    inherited = replace(instance, api_base=resolved.api_base, options={**resolved.options, **count})
    return await _test_with_library(inherited, query=query, url=None, client=client)


async def run_connection_test(
    config: GatewayConfig,
    instance: ToolInstance,
    entry: Mapping[str, Any],
    *,
    query: str | None,
    url: str | None,
    client: httpx.AsyncClient,
) -> SearchToolTestResponse:
    """Run one search or one fetch on ``instance`` and say how it went, never what came back.

    A provider is called through ``client``, the app's; ``builtin_fetch`` through its own retrieval client.
    An instance whose cost tier, or whose own count, has a refused value is refused, since none of its calls runs.
    """
    if (tier := refused_cost_tier(instance)) is not None:
        raise SearchToolRefusedError(
            f"{instance.kind.capitalize()} tool '{instance.name}' does not run: {instance.provider} does not take "
            f"the value of its option '{tier}', which sets the price of each call."
        )
    if refused_count(instance):
        raise SearchToolRefusedError(
            f"Search tool '{instance.name}' does not run: its option 'max_results', the most results a search on it "
            "returns, is not a whole number of at least 1."
        )
    if instance.kind == "search" and instance.provider in SEARCH_PROVIDERS_REQUIRING_API_BASE:
        response = await _test_inheriting_search(config, instance, entry, str(query), client)
    elif instance.provider == BUILTIN_FETCH_PROVIDER:
        response = await _test_builtin_fetch(config, str(url))
    else:
        response = await _test_with_library(instance, query=query, url=url, client=client)
    logger.info(
        "Connection test of %s instance '%s': %s",
        instance.kind,
        instance.name,
        "ok" if response.ok else f"failed ({response.error})",
    )
    return response
