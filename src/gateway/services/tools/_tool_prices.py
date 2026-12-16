"""A tool call is priced at settlement by its rate keys, and the check at admission looks the same
rows up the same way, so a request it admits settles priced.
"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.settings.tools import BUILTIN_FETCH, effective_fetch_instances, effective_search_instances
from gateway.exceptions import TenancyError
from gateway.exceptions.tools_exceptions import WebAccessRefusedError
from gateway.models.tools import ResolvedWebSearchConfig
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, code_execution_rate_keys
from gateway.services.tools._declarations import Tool
from gateway.services.tools._registry import BUILTIN_TOOLS
from gateway.services.tools._web_admission import AdmittedWebTools, DeclaredWebTools, admit_web_access, enrichment_for
from gateway.services.tools._web_names import WEB_FETCH_TOOL_NAME, WEB_SEARCH_TOOL_NAME
from gateway.services.tools._web_search import InLoopSearch, ResolvedFetch, resolve_fetch, resolve_in_loop_search
from gateway.types.tool_charges import (
    InstanceRateKey,
    RateKey,
    describe_rate_key,
    gateway_tool_pricing_key,
    instance_rate_key,
)


@dataclass(frozen=True)
class PricedTool:
    """``enrichment`` marks the pages a search reads its hits from: fetch calls under the search's
    name, priced as the fetch instance that reads them.
    """

    name: str
    label: str | None
    rate_keys: tuple[RateKey, ...]
    deployment_paid: bool
    enrichment: bool = False

    @property
    def type(self) -> Tool:
        return _TOOL_TYPES[self.name]


_TOOL_TYPES = {
    CODE_EXECUTION_TOOL_NAME: Tool.CODE_EXECUTION,
    WEB_FETCH_TOOL_NAME: Tool.WEB_FETCH,
    WEB_SEARCH_TOOL_NAME: Tool.WEB_SEARCH,
}
_TOOL_NAMES = {tool: name for name, tool in _TOOL_TYPES.items()}


def _on_its_own_row(name: str, *, deployment_paid: bool) -> PricedTool:
    return PricedTool(name, None, (gateway_tool_pricing_key(name),), deployment_paid)


def _priced_code_execution(image: str | None) -> PricedTool:
    return PricedTool(CODE_EXECUTION_TOOL_NAME, None, code_execution_rate_keys(image), True)


def _priced_search(in_loop: InLoopSearch) -> PricedTool:
    search = in_loop.search
    return PricedTool(WEB_SEARCH_TOOL_NAME, search.label, search.rate_keys, not search.on_credential)


def _priced_fetch(fetch: ResolvedFetch) -> PricedTool:
    return PricedTool(WEB_FETCH_TOOL_NAME, fetch.label, fetch.rate_keys, not fetch.on_credential)


def _priced_enrichment(enrichment: ResolvedFetch | None) -> PricedTool | None:
    """Listed whether or not the request's fetch tool runs on the same instance, so an unpriced
    instance is refused as the search's pages whichever tool the request declared.
    """
    if enrichment is None:
        return None
    return PricedTool(
        WEB_SEARCH_TOOL_NAME, enrichment.label, enrichment.rate_keys, not enrichment.on_credential, enrichment=True
    )


def admitted_tools(
    *, code_execution: bool, web: AdmittedWebTools, code_execution_image: str | None = None
) -> list[PricedTool]:
    """MCP tools are not among them: they run on a caller's server, so neither the deployment's
    prices nor its account are involved.
    """
    used: dict[str, list[PricedTool]] = {}
    if code_execution:
        used[CODE_EXECUTION_TOOL_NAME] = [_priced_code_execution(code_execution_image)]
    if web.search_tool_entry is not None:
        assert web.in_loop_search is not None
        search = _priced_search(web.in_loop_search)
        pages = _priced_enrichment(web.enrichment)
        used[WEB_SEARCH_TOOL_NAME] = [search, pages] if pages is not None else [search]
    if web.fetch is not None:
        used[WEB_FETCH_TOOL_NAME] = [_priced_fetch(web.fetch)]
    return [priced for tool in BUILTIN_TOOLS for priced in used.get(tool.name, ())]


def _deployment_paid_web_tools(config: GatewayConfig, policy: ResolvedWebSearchConfig | None) -> frozenset[Tool]:
    declarations = (
        DeclaredWebTools(fetch_tool_entry=None, remaining_user_tools=None, search_tool_entry={"type": Tool.WEB_SEARCH}),
        DeclaredWebTools(fetch_tool_entry={"type": Tool.WEB_FETCH}, remaining_user_tools=None, search_tool_entry=None),
    )
    paid: set[Tool] = set()
    for declared in declarations:
        try:
            web = admit_web_access(declared, policy=policy, config=config)
        except (TenancyError, WebAccessRefusedError):
            continue
        paid.update(tool.type for tool in admitted_tools(code_execution=False, web=web) if tool.deployment_paid)
    return frozenset(paid)


async def unfunded_tools(
    config: GatewayConfig,
    policy: ResolvedWebSearchConfig | None,
    funded: Callable[[frozenset[str]], Awaitable[bool]],
) -> frozenset[Tool]:
    paid = sorted(_deployment_paid_web_tools(config, policy) | {Tool.CODE_EXECUTION})
    return frozenset(
        [tool for tool in paid if not await funded(frozenset({gateway_tool_pricing_key(_TOOL_NAMES[tool])}))]
    )


def tools_to_price(
    *,
    code_execution: bool,
    web: AdmittedWebTools,
    require_pricing: bool,
    budget_exempt: bool,
    code_execution_image: str | None = None,
) -> list[PricedTool]:
    """No work is run that cannot be metered, since a budget cannot restrain an unrecorded charge:
    none on a key exempt from budgets, none with ``require_pricing`` off.
    """
    if not require_pricing or budget_exempt:
        return []
    return [
        tool
        for tool in admitted_tools(code_execution=code_execution, web=web, code_execution_image=code_execution_image)
        if tool.rate_keys
    ]


def configured_tools_to_price(config: GatewayConfig) -> list[PricedTool]:
    priced: list[PricedTool] = []
    for tool in BUILTIN_TOOLS:
        if not tool.configured(config):
            continue
        if tool.name == WEB_SEARCH_TOOL_NAME:
            in_loop = resolve_in_loop_search(config, None)
            assert in_loop is not None, "a configured search tool resolves what runs it"
            priced.append(_priced_search(in_loop))
            if (pages := _priced_enrichment(enrichment_for(config, in_loop))) is not None:
                priced.append(pages)
        elif tool.name == WEB_FETCH_TOOL_NAME:
            priced.append(_priced_fetch(resolve_fetch(config, None, requested=None, for_search=None)))
        elif tool.name == CODE_EXECUTION_TOOL_NAME:
            priced.append(_priced_code_execution(config.effective_sandbox_image()))
        else:
            priced.append(_on_its_own_row(tool.name, deployment_paid=True))
    return priced


def enriching_fetch_tool(config: GatewayConfig) -> str | None:
    enrichment = enrichment_for(config, resolve_in_loop_search(config, None))
    return enrichment.name if enrichment is not None else None


def deployment_tool_rate_keys(config: GatewayConfig) -> list[InstanceRateKey]:
    instances = (*effective_search_instances(config).values(), *effective_fetch_instances(config).values())
    return [instance_rate_key(instance.kind, instance.name, instance.provider) for instance in instances]


def unpriced_tool_detail(name: str, rate_key: RateKey | None = None, *, enrichment: bool = False) -> str:
    """With no ``rate_key``, it names the tool's ``otari:<tool>`` row, as for code execution, whose
    ``otari:code_execution`` row prices every environment.
    """
    if rate_key is None or name == CODE_EXECUTION_TOOL_NAME:
        rate_key = gateway_tool_pricing_key(name)
    row = describe_rate_key(rate_key)
    page = "Code execution pricing" if name == CODE_EXECUTION_TOOL_NAME else "Web search pricing"
    where = (
        f"POST {API_ROOT}/pricing, the dashboard's {page} page, or price_per_call on its entry in config.yml"
        if isinstance(rate_key, InstanceRateKey) and rate_key.name != BUILTIN_FETCH
        else f"POST {API_ROOT}/pricing, or the dashboard's {page} page"
    )
    unpriced = (
        f"The gateway tool '{name}' reads the pages of its results through a fetch tool that has no pricing"
        if enrichment
        else f"The gateway tool '{name}' has no pricing"
    )
    return (
        f"{unpriced}, and this gateway runs with "
        "require_pricing enabled, so it will not run work it cannot bill. Set a "
        f"per-request price for {row} ({where}), or set require_pricing to false to serve it unpriced."
        + (
            " A search reads no page with web_search_extract set to false, or with fetch_tool set to none on "
            "its search tool or organization search key."
            if enrichment
            else ""
        )
    )


def unfunded_tool_detail(names: Sequence[str], funds_detail: str, *, declared: bool) -> str:
    """Naming the tools is what tells this refusal from a model's, which carries the same code."""
    quoted = [f"'{name}'" for name in names]
    one = len(names) == 1
    listed = quoted[0] if one else f"{', '.join(quoted[:-1])} and {quoted[-1]}"
    remedy = f"Add funds, or leave {'it' if one else 'them'} out of tools[]." if declared else "Add funds to run it."
    return (
        f"{funds_detail} The gateway tool{'' if one else 's'} {listed} {'runs' if one else 'run'} on this "
        f"deployment's account, which this organization's funds pay for. {remedy}"
    )
