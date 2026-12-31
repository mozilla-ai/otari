from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.core.settings.tools import enrichment_enabled
from gateway.exceptions.tools_exceptions import (
    WebSearchInterceptedError,
    WebToolDeclarationError,
    WebToolExecutorPinnedError,
)
from gateway.models.tools import CodeExecutor, WebTool
from gateway.services.tools import _web_fetch_tool, _web_search_tool
from gateway.services.tools._candidate_tools import ProviderToolDeclaration
from gateway.services.tools._web_access import apply_web_access_policy
from gateway.services.tools._web_declarations import (
    WEB_FETCH_HEADER,
    WEB_SEARCH_HEADER,
    extract_web_fetch_tool,
    extract_web_search_tool,
    first_provider_web_fetch_tool,
    first_provider_web_search_tool,
    is_provider_web_fetch_tool_type,
    is_provider_web_search_tool_type,
    parse_web_fetch_header,
    parse_web_search_header,
    web_search_header_conflicts,
    web_search_intercept_enabled,
)
from gateway.services.tools._web_names import WEB_FETCH_TOOL_NAME, WEB_SEARCH_TOOL_NAME
from gateway.services.tools._web_search import in_loop_search_for, resolve_fetch, resolve_search, search_resolves
from gateway.services.traces import RequestClient
from gateway.services.web_retrieval_policy import MAX_WEB_SEARCH_DOMAINS, DomainPolicy, read_domain_list

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from gateway.core.config import GatewayConfig
    from gateway.models.tools import ResolvedWebSearchConfig, WebSearchCredential
    from gateway.services.tools._web_search import InLoopSearch, ResolvedFetch

WorkspaceWebExecutors = tuple[CodeExecutor | None, CodeExecutor | None]

WEB_SEARCH_HEADER_INVALID_DETAIL = f"{WEB_SEARCH_HEADER} must be one of auto, otari, provider"
WEB_FETCH_HEADER_INVALID_DETAIL = f"{WEB_FETCH_HEADER} must be one of auto, otari, provider"
WEB_SEARCH_INTERCEPTED_DETAIL = (
    f"this deployment runs every web search on its own backend; the {WEB_SEARCH_HEADER} "
    "header cannot hand it to the provider"
)
WEB_SEARCH_EXECUTOR_PINNED_DETAIL = (
    f"this workspace's web access policy decides who runs a web search; the {WEB_SEARCH_HEADER} "
    "header cannot choose otherwise"
)
WEB_FETCH_EXECUTOR_PINNED_DETAIL = (
    f"this workspace's web access policy decides who runs a web fetch; the {WEB_FETCH_HEADER} "
    "header cannot choose otherwise"
)
WEB_SEARCH_NOT_CONFIGURED_DETAIL = (
    "otari_web_search tool requested but there is nothing to search with: this gateway has no search tool, "
    "and the workspace has no usable organization search key. "
    "Remove otari_web_search from `tools`, or ask an administrator to add one."
)
WEB_SEARCH_CACHED_ONLY_DETAIL = "Otari cannot run a cached-only web search"
WEB_SEARCH_EXTERNAL_INVALID_DETAIL = "web_search external_web_access must be a boolean"
WEB_SEARCH_FILTERS_INVALID_DETAIL = "Unsupported web_search filters"
WEB_SEARCH_DOMAINS_DUPLICATE_DETAIL = "Specify web_search allowed_domains only once"
WEB_SEARCH_MAX_USES_INVALID_DETAIL = "web_search max_uses must be a non-negative integer"
WEB_FETCH_MAX_USES_INVALID_DETAIL = "web_fetch max_uses must be a non-negative integer"
WEB_FETCH_NOT_ENABLED_DETAIL = (
    "otari_web_fetch tool requested but web fetch is disabled on this gateway. "
    "Set OTARI_WEB_FETCH_ENABLED=true on the gateway, or remove otari_web_fetch from `tools`."
)
WEB_FETCH_DECLARATION_INVALID_DETAIL = "otari_web_fetch declarations contain an unsupported field"
WEB_SEARCH_DECLARATION_INVALID_DETAIL = "otari_web_search declarations contain an unsupported field"
WEB_TOOL_DUPLICATE_DETAIL = "A managed web tool may be declared at most once"
WEB_TOOL_RESERVED_NAME_DETAIL = "A caller-defined function uses a reserved managed web-tool name"
WEB_SEARCH_REQUEST_DOMAIN_INVALID_DETAIL = (
    "Web search allowed_domains and blocked_domains must each contain at most "
    f"{MAX_WEB_SEARCH_DOMAINS} bare valid hostnames"
)
WEB_FETCH_REQUEST_DOMAIN_INVALID_DETAIL = (
    "Web fetch allowed_domains and blocked_domains must each contain at most "
    f"{MAX_WEB_SEARCH_DOMAINS} bare valid hostnames"
)


def _read_max_uses(entry: dict[str, Any] | None, invalid_detail: str) -> int | None:
    if entry is None or entry.get("max_uses") is None:
        return None
    value = entry["max_uses"]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(invalid_detail)
    return value


def read_web_search_max_uses(entry: dict[str, Any] | None) -> int | None:
    return _read_max_uses(entry, WEB_SEARCH_MAX_USES_INVALID_DETAIL)


def read_web_fetch_max_uses(entry: dict[str, Any] | None) -> int | None:
    return _read_max_uses(entry, WEB_FETCH_MAX_USES_INVALID_DETAIL)


def _canonicalize_request_domains(tool_entry: dict[str, Any]) -> None:
    for field in ("allowed_domains", "blocked_domains"):
        values = tool_entry.get(field)
        if values is not None:
            tool_entry[field] = list(read_domain_list(values) or ())


_WEB_SEARCH_DECLARATION_FIELDS = frozenset(
    {
        "type",
        "max_uses",
        "max_results",
        "allowed_domains",
        "blocked_domains",
        "purpose_hint",
        "provider_options",
    }
)

_WEB_FETCH_DECLARATION_FIELDS = frozenset({"type", "max_uses", "allowed_domains", "blocked_domains"})


def _function_tool_name(entry: dict[str, Any]) -> str | None:
    function = entry.get("function")
    if entry.get("type") == "function":
        name = function.get("name") if isinstance(function, dict) else entry.get("name")
    elif isinstance(entry.get("input_schema"), dict):
        # Anthropic function tools are flat and carry no ``type=function``.
        name = entry.get("name")
    else:
        return None
    return name if isinstance(name, str) else None


@dataclass(frozen=True)
class WebClaims:
    search: bool = False
    fetch: bool = False


def validate_web_declarations(tools: list[dict[str, Any]] | None, *, claims: WebClaims) -> None:
    entries = [entry for entry in tools or [] if isinstance(entry, dict)]
    search_count = sum(
        entry.get("type") == "otari_web_search"
        or (claims.search and is_provider_web_search_tool_type(entry.get("type")))
        for entry in entries
    )
    fetch_count = sum(
        entry.get("type") == "otari_web_fetch" or (claims.fetch and is_provider_web_fetch_tool_type(entry.get("type")))
        for entry in entries
    )
    if search_count > 1 or fetch_count > 1:
        raise WebToolDeclarationError(WEB_TOOL_DUPLICATE_DETAIL)
    for entry in entries:
        if entry.get("type") == "otari_web_fetch" and not set(entry) <= _WEB_FETCH_DECLARATION_FIELDS:
            raise WebToolDeclarationError(WEB_FETCH_DECLARATION_INVALID_DETAIL)
        if entry.get("type") == "otari_web_search" and not set(entry) <= _WEB_SEARCH_DECLARATION_FIELDS:
            raise WebToolDeclarationError(WEB_SEARCH_DECLARATION_INVALID_DETAIL)
    managed_names = {
        name for name, count in ((WEB_SEARCH_TOOL_NAME, search_count), (WEB_FETCH_TOOL_NAME, fetch_count)) if count
    }
    if any(_function_tool_name(entry) in managed_names for entry in entries):
        raise WebToolDeclarationError(WEB_TOOL_RESERVED_NAME_DETAIL)


@dataclass(frozen=True)
class WebSearchDefaults:
    auto: bool = False
    omit_if_claimed: bool = False


def responses_search_defaults(
    headers: Mapping[str, str], tools: list[dict[str, Any]] | None, tool_choice: str | dict[str, Any] | None
) -> WebSearchDefaults:
    search = first_provider_web_search_tool(tools)
    if search is None or RequestClient.of(headers).harness != "codex":
        return WebSearchDefaults()
    cached = search.get("external_web_access") is False
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "allowed_tools":
        allowed = tool_choice.get("tools")
        mode = tool_choice.get("mode")
        if not isinstance(allowed, list) or not allowed or mode not in ("auto", "required"):
            return WebSearchDefaults(auto=True)
        excluded = all(_non_search_tool(tool) for tool in allowed)
        optional = mode == "auto" or any(_non_search_tool(tool) for tool in allowed)
        omit = excluded or (cached and optional)
    elif isinstance(tool_choice, dict):
        omit = _non_search_tool(tool_choice)
    elif tool_choice == "required":
        omit = cached and any(_non_search_tool(tool) for tool in tools or ())
    else:
        omit = tool_choice == "none" or (cached and tool_choice in (None, "auto"))
    return WebSearchDefaults(auto=True, omit_if_claimed=omit)


def _non_search_tool(tool: Any) -> bool:
    kind = tool.get("type") if isinstance(tool, dict) else None
    return isinstance(kind, str) and kind != "otari_web_search" and not is_provider_web_search_tool_type(kind)


def adjust_omitted_search_choice(fields: dict[str, Any], *, use_tool_loop: bool) -> None:
    if not fields.get("tools") and not use_tool_loop:
        fields.pop("tool_choice", None)
        fields.pop("parallel_tool_calls", None)
        return
    choice = fields.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        remaining = [tool for tool in choice["tools"] if _non_search_tool(tool)]
        # An empty auto allowlist permits a text answer, never the other declared tools.
        fields["tool_choice"] = {**choice, "tools": remaining} if remaining else "none"


async def read_web_declarations(
    tools: list[dict[str, Any]] | None,
    *,
    web_search_header: str | None,
    default_search_auto: bool = False,
    web_fetch_header: str | None = None,
    config: GatewayConfig,
    uniform: bool,
    resolve_executors: Callable[[], Awaitable[WorkspaceWebExecutors]] | None = None,
) -> list[ProviderToolDeclaration]:
    try:
        requested_web_search = parse_web_search_header(web_search_header)
    except ValueError:
        raise WebToolDeclarationError(WEB_SEARCH_HEADER_INVALID_DETAIL) from None
    try:
        requested_web_fetch = parse_web_fetch_header(web_fetch_header)
    except ValueError:
        raise WebToolDeclarationError(WEB_FETCH_HEADER_INVALID_DETAIL) from None
    provider_search_entry = first_provider_web_search_tool(tools)
    provider_fetch_entry = first_provider_web_fetch_tool(tools)
    intercept_web_search = web_search_intercept_enabled(config)
    backend_configured = _web_search_tool.TOOL.configured(config)
    search_claimable = provider_search_entry is not None and backend_configured
    fetch_claimable = provider_fetch_entry is not None and config.web_fetch_enabled
    workspace_search_executor, workspace_fetch_executor = (
        await resolve_executors()
        if (search_claimable or fetch_claimable) and resolve_executors is not None
        else (None, None)
    )
    search_preference: CodeExecutor | None = None
    if search_claimable:
        if web_search_header_conflicts(requested_web_search, intercept=intercept_web_search):
            raise WebSearchInterceptedError(WEB_SEARCH_INTERCEPTED_DETAIL)
        search_preference = (
            CodeExecutor.OTARI
            if intercept_web_search
            else _pinned(requested_web_search, workspace_search_executor, WEB_SEARCH_EXECUTOR_PINNED_DETAIL)
        )
        if search_preference is None and default_search_auto:
            search_preference = CodeExecutor.AUTO
    fetch_preference: CodeExecutor | None = None
    if fetch_claimable:
        fetch_preference = _pinned(requested_web_fetch, workspace_fetch_executor, WEB_FETCH_EXECUTOR_PINNED_DETAIL)
    declared = (
        (_web_search_tool.TOOL, provider_search_entry, search_preference, backend_configured),
        (_web_fetch_tool.TOOL, provider_fetch_entry, fetch_preference, config.web_fetch_enabled),
    )
    return [
        ProviderToolDeclaration(
            tool=tool, entry=entry, preference=preference, backend_configured=configured, uniform=uniform
        )
        for tool, entry, preference, configured in declared
        if entry is not None
    ]


def _pinned(requested: CodeExecutor | None, workspace: CodeExecutor | None, refusal: str) -> CodeExecutor | None:
    if workspace is None:
        return requested
    if requested is not None and requested is not workspace:
        raise WebToolExecutorPinnedError(refusal)
    return workspace


@dataclass(frozen=True)
class DeclaredWebTools:
    fetch_tool_entry: dict[str, Any] | None
    remaining_user_tools: list[dict[str, Any]] | None
    search_tool_entry: dict[str, Any] | None
    omitted_search: bool = False

    @property
    def declared_any(self) -> bool:
        return self.search_tool_entry is not None or self.fetch_tool_entry is not None

    @property
    def requested_tools(self) -> list[WebTool]:
        return [
            tool
            for tool, entry in ((WebTool.SEARCH, self.search_tool_entry), (WebTool.FETCH, self.fetch_tool_entry))
            if entry is not None
        ]


def extract_web_tools(
    tools: list[dict[str, Any]] | None,
    *,
    config: GatewayConfig,
    claims: WebClaims,
    omit_claimed_search: bool = False,
) -> DeclaredWebTools:
    """Each keyword taken is a copy, since another candidate of the same request may forward the
    caller's own entry.
    """
    validate_web_declarations(tools, claims=claims)
    search_tool_entry, tools_after_search = extract_web_search_tool(tools, intercept=claims.search)
    # Otari search backends issue live queries. A cached-only tool can only run upstream.
    omitted_search = False
    if search_tool_entry is not None:
        search_tool_entry = dict(search_tool_entry)
        external = search_tool_entry.get("external_web_access", True)
        if not isinstance(external, bool):
            raise WebToolDeclarationError(WEB_SEARCH_EXTERNAL_INVALID_DETAIL)
        if claims.search and omit_claimed_search:
            omitted_search = True
            search_tool_entry = None
        elif not external:
            raise WebToolDeclarationError(WEB_SEARCH_CACHED_ONLY_DETAIL)
    try:
        read_web_search_max_uses(search_tool_entry)
    except ValueError as exc:
        raise WebToolDeclarationError(WEB_SEARCH_MAX_USES_INVALID_DETAIL) from exc
    fetch_tool_entry, remaining_user_tools = extract_web_fetch_tool(tools_after_search, claim=claims.fetch)
    if fetch_tool_entry is not None:
        fetch_tool_entry = dict(fetch_tool_entry)
    try:
        read_web_fetch_max_uses(fetch_tool_entry)
    except ValueError as exc:
        raise WebToolDeclarationError(WEB_FETCH_MAX_USES_INVALID_DETAIL) from exc
    if fetch_tool_entry is not None:
        if not config.web_fetch_enabled:
            raise WebToolDeclarationError(WEB_FETCH_NOT_ENABLED_DETAIL)
        try:
            _canonicalize_request_domains(fetch_tool_entry)
        except ValueError as exc:
            raise WebToolDeclarationError(WEB_FETCH_REQUEST_DOMAIN_INVALID_DETAIL) from exc
    if search_tool_entry is not None:
        filters = search_tool_entry.get("filters")
        if is_provider_web_search_tool_type(search_tool_entry.get("type")) and filters is not None:
            if not isinstance(filters, dict) or set(filters) - {"allowed_domains"}:
                raise WebToolDeclarationError(WEB_SEARCH_FILTERS_INVALID_DETAIL)
            if filters.get("allowed_domains") is not None:
                if search_tool_entry.get("allowed_domains") is not None:
                    raise WebToolDeclarationError(WEB_SEARCH_DOMAINS_DUPLICATE_DETAIL)
                search_tool_entry["allowed_domains"] = filters["allowed_domains"]
        try:
            _canonicalize_request_domains(search_tool_entry)
        except ValueError as exc:
            raise WebToolDeclarationError(WEB_SEARCH_REQUEST_DOMAIN_INVALID_DETAIL) from exc
    return DeclaredWebTools(
        fetch_tool_entry=fetch_tool_entry,
        remaining_user_tools=remaining_user_tools,
        omitted_search=omitted_search,
        search_tool_entry=search_tool_entry,
    )


@dataclass(frozen=True)
class AdmittedWebTools:
    search_tool_entry: dict[str, Any] | None
    fetch_tool_entry: dict[str, Any] | None
    fetch_policy: DomainPolicy
    search_credential: WebSearchCredential | None = None
    in_loop_search: InLoopSearch | None = None
    enrichment: ResolvedFetch | None = None
    fetch: ResolvedFetch | None = None


NO_WEB_TOOLS = AdmittedWebTools(search_tool_entry=None, fetch_tool_entry=None, fetch_policy=DomainPolicy())


def enrichment_for(config: GatewayConfig, in_loop: InLoopSearch | None) -> ResolvedFetch | None:
    return in_loop.enrichment if in_loop is not None and enrichment_enabled(config) else None


def admit_web_access(
    web: DeclaredWebTools,
    *,
    policy: ResolvedWebSearchConfig | None,
    config: GatewayConfig,
) -> AdmittedWebTools:
    """A declared search or fetch is resolved here, once, so a credential the resolver cannot use
    refuses it before any attempt runs.
    """
    # A workspace with web access off and nothing to search with is told what the
    # deployment lacks, since turning its switch on would not let the search run.
    if (
        web.search_tool_entry is not None
        and policy is not None
        and not policy.enabled
        and not search_resolves(config, policy)
    ):
        raise WebToolDeclarationError(WEB_SEARCH_NOT_CONFIGURED_DETAIL)
    grant = apply_web_access_policy(
        policy,
        requested_tools=web.requested_tools,
        search_tool_entry=web.search_tool_entry,
        fetch_tool_entry=web.fetch_tool_entry,
        config=config,
    )
    in_loop_search: InLoopSearch | None = None
    if grant.search_tool_entry is not None:
        # The request's own options, apart from the workspace's the narrowing merged into its
        # entry, so the resolver refuses a key the provider does not take from a request.
        request_options = (web.search_tool_entry or {}).get("provider_options")
        search = resolve_search(
            config,
            policy,
            requested=None,
            request_options=request_options if isinstance(request_options, dict) else None,
        )
        if search is None:
            raise WebToolDeclarationError(WEB_SEARCH_NOT_CONFIGURED_DETAIL)
        in_loop_search = in_loop_search_for(config, policy, search)
    fetch = resolve_fetch(config, policy, requested=None, for_search=None) if web.fetch_tool_entry is not None else None
    return AdmittedWebTools(
        search_tool_entry=grant.search_tool_entry,
        fetch_tool_entry=web.fetch_tool_entry,
        fetch_policy=grant.fetch_policy,
        search_credential=grant.search_credential,
        in_loop_search=in_loop_search,
        enrichment=enrichment_for(config, in_loop_search),
        fetch=fetch,
    )
