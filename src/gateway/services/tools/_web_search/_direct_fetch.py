from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass
from decimal import Decimal

import httpx

import any_fetch
from gateway.core.settings.tools import (
    BUILTIN_FETCH,
    BUILTIN_FETCH_PROVIDER,
    ToolInstance,
    ToolSettings,
    configured_fetch_default,
)
from gateway.exceptions.tools_exceptions import (
    DirectFetchDomainRefusedError,
    DirectFetchFailedError,
    DirectFetchNotEnabledError,
    DirectFetchUrlRefusedError,
    SearchToolMisconfiguredError,
    SearchToolSelectionError,
)
from gateway.models.tools import ResolvedWebSearchConfig
from gateway.schemas.tools import FetchRequest, FetchResponse
from gateway.services.tools._web_access import workspace_domain_policy
from gateway.services.tools._web_fetch import FetchFailure, fetch_page, refused_url, retrieval_client
from gateway.services.tools._web_fetch._builtin import DOMAIN_POLICY_TAG, URL_INVALID_TAG
from gateway.services.tools._web_names import WEB_FETCH_TOOL_NAME
from gateway.services.tools._web_search._direct import direct_unpriced_detail
from gateway.services.tools._web_search._resolve import ResolvedFetch, resolve_fetch, served_fetch_instances
from gateway.services.tools._web_tool_failure import (
    INTERNAL_ERROR_TAG,
    MISSING_CREDENTIAL_TAG,
    UNSUPPORTED_OPTION_TAG,
    failed_text,
)
from gateway.services.web_retrieval_policy import DomainPolicy

_REFUSAL_TAGS = frozenset({DOMAIN_POLICY_TAG, URL_INVALID_TAG})
_GATEWAY_SIDE_TAGS = frozenset({INTERNAL_ERROR_TAG, MISSING_CREDENTIAL_TAG, UNSUPPORTED_OPTION_TAG})


@dataclass(frozen=True)
class DirectFetch:
    instance: ToolInstance
    resolved: ResolvedFetch
    url: str
    max_chars: int | None
    policy: DomainPolicy
    include_raw: bool

    @property
    def served_as(self) -> str:
        """The tool name a served fetch's response and usage row carry."""
        return WEB_FETCH_TOOL_NAME if self.resolved.on_credential else self.instance.name


@dataclass(frozen=True)
class DirectFetchResult:
    response: FetchResponse
    cost: Decimal | None


def pick_direct_fetch_instance(config: ToolSettings, name: str | None) -> ToolInstance:
    if not config.web_fetch_enabled:
        raise DirectFetchNotEnabledError()
    instances = served_fetch_instances(config)
    if name is None:
        default = configured_fetch_default(config)
        name = default if default in instances else BUILTIN_FETCH
    instance = instances.get(name)
    if instance is None:
        msg = f"Unknown fetch tool '{name}'. Available: {', '.join(sorted(instances))}."
        raise SearchToolSelectionError(msg)
    if instance.provider != BUILTIN_FETCH_PROVIDER and not instance.api_key and _requires_key(instance.provider):
        raise SearchToolMisconfiguredError(instance.name, f"Fetch tool '{instance.name}' is not configured correctly.")
    return instance


def _requires_key(provider: str) -> bool:
    return any_fetch.AnyFetch.get_provider_metadata(provider).requires_api_key


def resolve_direct_fetch(
    config: ToolSettings,
    instance: ToolInstance,
    policy: ResolvedWebSearchConfig | None,
    request: FetchRequest,
    *,
    named: bool,
) -> DirectFetch:
    organization_key = policy.fetch_credential if policy is not None and not named else None
    resolved = resolve_fetch(
        config,
        None,
        requested=instance.name,
        for_search=None,
        request_options=request.provider_options,
        direct_credential=organization_key,
    )
    domains = workspace_domain_policy(policy)
    tag, checked = refused_url(request.url, domains)
    if tag is not None or checked is None:
        raise _refusal(tag or URL_INVALID_TAG)
    return DirectFetch(
        instance=instance,
        resolved=resolved,
        url=str(checked.url),
        max_chars=request.max_chars if request.max_chars is not None else resolved.max_chars,
        policy=domains,
        include_raw=request.include_raw,
    )


def unpriced_direct_fetch_detail(fetch: DirectFetch) -> str:
    return direct_unpriced_detail(
        "fetch", fetch.instance.name, fetch.resolved.rate_keys[0], gateway_tool_row=fetch.resolved.on_credential
    )


async def run_direct_fetch(
    fetch: DirectFetch, client: httpx.AsyncClient, *, trust_env_proxy: bool
) -> DirectFetchResult:
    """Never reaches a private host, as the fetch tool never does. The message holds only the
    failure's safe fields, never the URL.
    """
    resolved = fetch.resolved
    on: AbstractAsyncContextManager[httpx.AsyncClient] = (
        retrieval_client(trust_env_proxy=trust_env_proxy)
        if resolved.provider == BUILTIN_FETCH_PROVIDER
        else nullcontext(client)
    )
    async with on as fetch_client:
        fetched = await fetch_page(
            resolved,
            fetch.url,
            client=fetch_client,
            policy=fetch.policy,
            allow_private=False,
            max_chars=fetch.max_chars,
        )
    if isinstance(fetched, FetchFailure):
        raise _failed(resolved, fetched)
    return DirectFetchResult(
        response=FetchResponse(
            fetch_tool=fetch.served_as,
            url=fetch.url,
            final_url=fetched.final_url,
            title=fetched.title,
            # One line: a content type can carry its parameters over several.
            content_type=" ".join(fetched.content_type.split()),
            text=fetched.text,
            published=fetched.published,
            truncated=fetched.source_truncated or fetched.text_truncated,
            raw=fetched.raw if fetch.include_raw else None,
        ),
        cost=fetched.cost,
    )


def _failed(resolved: ResolvedFetch, fetched: FetchFailure) -> Exception:
    """Each is the caller's URL, not a failure of the fetch, so it is a 4xx rather than a 502."""
    failure = fetched.failure
    if failure.provider is None or (resolved.provider == BUILTIN_FETCH_PROVIDER and failure.tag in _REFUSAL_TAGS):
        return _refusal(failure.tag)
    return DirectFetchFailedError(
        failed_text(failure.provider, "fetch", failure.tag, fetched.status),
        headers=failure.as_headers(),
        upstream_status=fetched.status,
        internal=failure.tag in _GATEWAY_SIDE_TAGS,
    )


def _refusal(tag: str) -> Exception:
    if tag == DOMAIN_POLICY_TAG:
        return DirectFetchDomainRefusedError()
    return DirectFetchUrlRefusedError()
