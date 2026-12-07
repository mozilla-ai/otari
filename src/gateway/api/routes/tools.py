"""Discovery for the tools Otari runs itself.

``GET /api/v1/tools`` answers "what can I put in ``tools[]`` and have the gateway
execute?". Without it the contract is undiscoverable: a client has to read the
docs to learn that ``otari_web_search`` exists, and cannot tell whether this
deployment has a backend wired up for it.

Each entry reports the declaration forms this deployment actually honors right
now, so the answer changes with configuration: interception adds the
provider-named web-search keywords, and a tool with no backend URL is listed as
unavailable rather than hidden, with a ``reason`` saying who can change that.

An API key's answer also takes in its workspace's web search and code execution
switches, read the way the request path reads them, so a tool the workspace has
turned off (or never turned on, where the deployment makes it opt-in) is not
advertised to a key whose requests would be refused. The same goes for a tool
that would run on the deployment's account while the key's organization has no
funds to pay for it. A master key or a dashboard session belongs to no single
workspace and gets the deployment's answer.
"""

from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from gateway.api.deps import (
    CodeExecutionPortDep,
    DirectToolAvailabilityDep,
    WorkspaceCodeExecutionPoliciesDep,
    WorkspaceFundingDep,
    WorkspaceWebSearchPoliciesDep,
    get_config,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope
from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface
from gateway.models.api_keys import APIKey
from gateway.models.tools import ResolvedWebSearchConfig
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, code_execution_tool_definition
from gateway.services.tools import (
    BUILTIN_TOOLS,
    Tool,
    code_execution_declaration_forms,
    fetch_resolves,
    search_resolves,
    unfunded_tools,
    web_fetch_tool_definition,
    web_search_configured,
    web_search_declaration_forms,
    web_search_tool_definition,
)

router = APIRouter(
    tags=["tools"],
    dependencies=[Depends(verify_catalog_reader)],
)

SURFACE = Surface("tools")

ToolUnavailableReason = Literal["not_configured", "workspace_disabled", "insufficient_funds"]


class ManagedTool(BaseModel):
    """One tool the gateway can run itself."""

    id: str = Field(description="The canonical tool type to put in `tools[]`.")
    object: Literal["tool"] = "tool"
    description: str = Field(description="What the tool does, as the model is told.")
    available: bool = Field(
        description=(
            "Whether a request from this caller may declare the tool: the deployment has "
            "enabled and configured it and, for an API key, the key's workspace allows it "
            "and its organization can pay for what the tool runs on the deployment's account. "
            "A master key or a dashboard session gets the deployment's answer alone. A "
            "request declaring an unavailable tool is refused."
        )
    )
    reason: ToolUnavailableReason | None = Field(
        default=None,
        description=(
            "Why the tool is unavailable, `null` when it is available. `not_configured`: "
            "nothing is set up to run it (for web search, neither the deployment nor the API "
            "key's organization has a search provider). `workspace_disabled`: the API key's "
            "workspace does not allow it, which a workspace admin changes under Tools in the "
            "dashboard. `insufficient_funds`: the tool, or for web search the pages it reads, would "
            "run on the deployment's account and the API key's organization has no funds to pay "
            "for it, which adding funds changes."
        ),
    )
    accepted_types: list[str] = Field(
        description=(
            "Every `tools[].type` this deployment currently routes to the tool. Always "
            "includes the canonical `otari_*` type; for web search it also includes the "
            "provider-named keywords when interception is enabled and the deployment has a "
            "search of its own, and for code execution "
            "the provider-named keywords unless the deployment's executor is `provider`."
        )
    )
    direct_available: bool | None = Field(
        default=None,
        description=(
            "For web search and web fetch, whether `POST /api/v1/search` or `POST /api/v1/fetch` "
            "naming no tool would be admitted for this caller: something is set up to run it, the "
            "workspace allows web access, the organization can pay for a call on the deployment's "
            "account, and for an API key, the key holds the `web:search` or `web:fetch` scope and "
            "its tool list allows the instance the call would run on. Pricing and budgets still "
            "apply to the call itself. It can differ from `available`, which is about declaring "
            "the tool in a model request. `null` for the other tools, which have no direct endpoint here."
        ),
    )
    input_schema: dict[str, Any] = Field(
        description="JSON Schema for the arguments the model supplies, as the model sees it."
    )
    example: dict[str, Any] = Field(description="A ready-to-use `tools[]` entry.")


class ToolsResponse(BaseModel):
    """The gateway-run tools this deployment exposes."""

    object: Literal["list"] = "list"
    data: list[ManagedTool]


@dataclass(frozen=True)
class _WorkspaceSwitches:
    """Whether the caller's workspace allows the web tools and code execution."""

    web: bool = True
    code_execution: bool = True
    # What the web tools resolve on, with the workspace's own keys; ``None`` for the deployment's alone.
    search_policy: ResolvedWebSearchConfig | None = None
    # The tools that would run on the deployment's account while the organization cannot pay for them.
    unfunded: frozenset[Tool] = frozenset()


async def _workspace_switches(
    config: GatewayConfig,
    api_key: APIKey | None,
    web_policies: WorkspaceWebSearchPoliciesDep,
    code_execution_policies: WorkspaceCodeExecutionPoliciesDep,
    funding: WorkspaceFundingDep,
) -> _WorkspaceSwitches:
    """The switches the request path applies to ``api_key``'s workspace, all on without a key."""
    if api_key is None:
        return _WorkspaceSwitches()
    web, search_policy = await web_policies.access(api_key.workspace_id)
    return _WorkspaceSwitches(
        web=web,
        code_execution=await code_execution_policies.allows_sandbox(
            api_key.workspace_id, pinnable_images=config.pinnable_sandbox_images()
        ),
        search_policy=search_policy,
        unfunded=await unfunded_tools(
            config, search_policy, partial(funding.funded, api_key.workspace_id, api_key.user_id)
        ),
    )


def _reason(configured: bool, workspace_allows: bool, *, funded: bool = True) -> ToolUnavailableReason | None:
    if not configured:
        return "not_configured"
    if not workspace_allows:
        return "workspace_disabled"
    return None if funded else "insufficient_funds"


@dataclass(frozen=True)
class _DirectAvailability:
    """Whether the direct search and fetch endpoints would run a call naming no tool."""

    search: bool = False
    fetch: bool = False


async def _direct_availability(
    api_key: APIKey | None, switches: _WorkspaceSwitches, availability: DirectToolAvailabilityDep
) -> _DirectAvailability:
    """The direct endpoints' answer: the workspace's web switch, then the service's own checks."""
    if not switches.web:
        return _DirectAvailability()
    unfunded = switches.unfunded
    return _DirectAvailability(
        search=await availability.search(api_key, switches.search_policy, funded=Tool.WEB_SEARCH not in unfunded),
        fetch=await availability.fetch(api_key, funded=Tool.WEB_FETCH not in unfunded),
    )


def _managed_tools(
    config: GatewayConfig, switches: _WorkspaceSwitches, direct: _DirectAvailability, languages: tuple[str, ...]
) -> list[ManagedTool]:
    web_search = web_search_tool_definition()["function"]
    web_fetch = web_fetch_tool_definition()["function"]
    code_execution = code_execution_tool_definition(languages)["function"]
    # Asked through the registry, so this cannot disagree with the Playground's
    # menu: a hosted provider with no key is unavailable in both.
    code_tool = next((candidate for candidate in BUILTIN_TOOLS if candidate.name == CODE_EXECUTION_TOOL_NAME), None)
    sandbox_configured = bool(code_tool is not None and code_tool.configured(config))
    deployment_searches = web_search_configured(config)
    policy = switches.search_policy
    can_web_fetch = config.web_fetch_enabled and (policy is None or fetch_resolves(config, policy))
    can_web_search = deployment_searches if policy is None else search_resolves(config, policy)
    unfunded = switches.unfunded
    fetch_reason = _reason(can_web_fetch, switches.web, funded=Tool.WEB_FETCH not in unfunded)
    search_reason = _reason(can_web_search, switches.web, funded=Tool.WEB_SEARCH not in unfunded)
    code_reason = _reason(sandbox_configured, switches.code_execution, funded=Tool.CODE_EXECUTION not in unfunded)
    return [
        ManagedTool(
            id=Tool.WEB_FETCH,
            description=web_fetch["description"],
            available=fetch_reason is None,
            reason=fetch_reason,
            direct_available=direct.fetch,
            accepted_types=[str(Tool.WEB_FETCH)],
            input_schema=web_fetch["parameters"],
            example={"type": Tool.WEB_FETCH},
        ),
        ManagedTool(
            id=Tool.WEB_SEARCH,
            description=web_search["description"],
            available=search_reason is None,
            reason=search_reason,
            direct_available=direct.search,
            # Admission claims a provider's own search keywords only for a deployment that searches itself.
            accepted_types=web_search_declaration_forms(config) if deployment_searches else [str(Tool.WEB_SEARCH)],
            input_schema=web_search["parameters"],
            example={"type": Tool.WEB_SEARCH},
        ),
        ManagedTool(
            id=Tool.CODE_EXECUTION,
            description=code_execution["description"],
            available=code_reason is None,
            reason=code_reason,
            accepted_types=(
                code_execution_declaration_forms(config) if sandbox_configured else [str(Tool.CODE_EXECUTION)]
            ),
            input_schema=code_execution["parameters"],
            example={"type": Tool.CODE_EXECUTION},
        ),
    ]


@router.get("/tools", openapi_extra=key_scope(None))
async def list_tools(
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    web_policies: WorkspaceWebSearchPoliciesDep,
    code_execution_policies: WorkspaceCodeExecutionPoliciesDep,
    funding: WorkspaceFundingDep,
    availability: DirectToolAvailabilityDep,
    port: CodeExecutionPortDep,
) -> ToolsResponse:
    """List the tools Otari runs itself, with the declaration forms it accepts.

    Called with an API key, a tool its workspace does not allow is listed as
    unavailable, and so is a tool that runs on the deployment's account while
    the key's organization has no funds. Every other `tools[]` entry, including
    provider-native keywords not listed here, is forwarded to the upstream
    provider untouched. Web search and web fetch also say whether their direct
    endpoints would run a call from this caller.
    """
    api_key, _ = auth
    switches = await _workspace_switches(config, api_key, web_policies, code_execution_policies, funding)
    direct = await _direct_availability(api_key, switches, availability)
    # A deployment with no sandbox runs no language.
    languages = port.languages if port is not None else ()
    return ToolsResponse(data=_managed_tools(config, switches, direct, languages))
