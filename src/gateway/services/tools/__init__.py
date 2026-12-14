"""The tools the gateway runs itself when a model calls them.

``BUILTIN_TOOLS`` lists every such tool, and ``BuiltinTool`` is the shape of one entry.
``native_rendering`` answers how one tool's calls are announced in a given wire dialect,
``decide_candidate_tools`` which of a request's built-in tools Otari runs on each candidate it may be sent to,
``provider_tools`` the same for one provider before any request exists, for a caller that leaves the choice
to the deployment,
and ``ToolUseBudget`` is the per-request cap on each tool's gateway-run calls.
``Tool`` names the ``tools[].type`` values the gateway runs itself.
``FileSearchAdmission`` admits a request's file search into ``AdmittedFileSearch``, whose ``FileSearchBackend``
searches through the ``FileSearchPort`` a route's ``FileSearchSource`` gives it (``FileSearchOptions`` in,
``FileSearchResult`` of ``FileSearchHit`` out, ``FileSearchFailedError`` for a search that did not run), and
``ResponsesFileSearchRendering`` announces its calls as ``file_search_call`` items.
``read_web_declarations``, ``extract_web_tools`` and ``admit_web_access`` admit a request's managed web tools,
the last into ``AdmittedWebTools``,
``declare_code_execution`` its code execution, ``admit_mcp_servers`` its MCP servers,
``McpGrantMembershipListener`` removes a member's MCP grants and connections as they leave a workspace,
``WorkspaceMcpServerUrls`` says where a workspace's stored MCP servers are, ``McpWorkspaceServers`` reads the
ones a workspace reaches, its organization's included, as ``McpServerInWorkspace``,
``McpServerFold`` weighs and folds workspaces' copies of a server into their organization's,
``OrganizationMcpServerWorkspaceService`` shows an organization's server across its workspaces and sets the
organization's limit in one,
``McpConnectionService`` runs a user's own sign-in to a per-user MCP server and ends a connection,
``McpServerLogoService`` reads each stored server's logo and sets or removes an admin's own,
``McpServerRequestService`` takes a member's request for a catalog server and records a manager's answer, within
``MAX_PENDING_REQUESTS_PER_MEMBER`` and ``MAX_REQUESTS_PER_MEMBER_PER_DAY``,
``WorkspaceMcpServerHealth`` is what the gateway last learned by talking to a stored server, ``server_health`` reads
one from a check, and ``mcp_server_contacts`` (a ``McpServerContacts``) records one from real request traffic,
``McpToolListings`` keeps each stored server's raw tool listing for a short while so discovery need not reconnect,
``McpUserTokens`` reads the token such a user's calls carry, and ``StoredMcpOAuthClient`` is the client they sign in
through, read off a server with ``stored_oauth_client``; ``require_per_user_support`` refuses the mode on a deployment
that cannot run it, and ``DASHBOARD_CALLBACK_ROUTE`` is where a dashboard finishes a sign-in;
``sign_in_link`` mints the link a conversation shows a user to start their sign-in, which names a
``SignInLinkTarget``, and ``McpSignInBackend`` gives a
request's tool loop one stand-in tool per server ``McpSignInNeeded`` names, whose result carries that link,
``refuse_shadowed_builtin_tools`` refuses connected MCP servers whose tool names shadow a declared built-in,
and ``apply_web_access_policy`` narrows its web access to what its workspace permits, refusing it with
``web_access_disabled_refusal`` where the workspace turned web access off.
``with_typed_code_execution_tool`` reads Gemini's own code-execution declaration as the bare keyword, and
``provider_attempt_kwargs`` gives it back to each attempt that goes to Gemini.
``web_search_max_results_baseline`` is how many search results a request gets when it names none.
``tools_to_price`` and ``configured_tools_to_price`` say which pricing rows ``require_pricing`` checks for a
request's gateway-run tools, and for the deployment's at startup, and ``unpriced_tool_detail`` what its refusal says;
``unfunded_tool_detail`` is the refusal of tools the organization's funds cannot pay for.
``unfunded_tools`` says which of them a workspace's organization cannot pay for when the deployment's account runs them.
``deployment_tool_rate_keys`` names the own price row of each of the deployment's search and fetch tools.
``search_provider_catalog`` lists the providers a search or fetch tool may name.
``check_tool_entry``, ``check_tool_write``, ``check_kind_unchanged``, ``check_tool_name_is_free`` and
``default_to_pin`` hold a write through ``/api/v1/search-tools`` to the instance rules, and
``run_connection_test`` tests an instance with one search or fetch.
``web_search_configured`` answers whether the in-loop default yields a search, and ``warn_about_tool_instances``
logs at startup what the instance rules let load but an operator should fix.
``warn_about_legacy_search_settings`` logs at startup what the breaking release that removes the legacy SearXNG
settings does with each value in effect, from ``LegacySearchValues`` read before and after the stored settings.
``resolve_search`` and ``resolve_fetch`` say which provider, key and options a web search or fetch runs with,
``search_resolves`` and ``fetch_resolves`` whether a declared search or fetch finds anything to run on,
``resolve_in_loop_search`` which ``InLoopSearch`` a request's searches run on through the libraries,
and ``builtin_fetch_resolved`` answers ``builtin_fetch``'s without a config. ``WebFetchBackend`` runs the fetch
tool on the instance ``resolve_fetch`` chose, ``build_web_fetch_backend`` builds one for a request, and
``register_builtin_fetcher`` makes otari's own fetcher
any-fetch's ``builtin`` provider, once, at startup. ``WebSearchBackend`` runs the search tool on an
``InLoopSearch``, ``build_web_search_backends`` builds it and the fetch tool's beside it for a request, and
``WebToolCallCap`` is the search and fetch calls one request may make between them.
``DirectToolService`` runs a direct tool call, from its billed user to its settled cost, over the
interfaces beside it (``DirectToolAccounts``, ``DirectToolLedger``, ``DirectToolGates``,
``WorkspaceWebPolicies``), which the request's builder implements, and ``DirectToolAvailability``
says whether one naming no tool would be admitted, without running it.
``pick_direct_search_instance``, ``resolve_direct_search`` and ``run_direct_search`` hold the direct
search endpoint's rules and run its call, ``unpriced_direct_search_detail`` names the row one
``require_pricing`` cannot bill is missing, their ``_fetch`` twins do the same for the direct fetch
endpoint, and ``SearchQuery`` with the helpers beside it map LiteLLM's
search fields onto a provider. ``build_web_provider_client`` builds the client the web tools' providers
are called through, one per app, and ``WebToolFailure`` is what a failed web tool call may show its caller.
``OTARI_TOOL_CALLS_FIELD`` is where a Chat Completions response reports the gateway's tool calls, ``mcp_entry``
is the report of one MCP call, and ``without_otari_tool_calls`` takes the field back off the messages a client sends.
``sandbox_api_key`` is the key a hosted sandbox provider's sandboxes are leased with, stored or from the
environment, ``store_sandbox_api_key`` and ``clear_sandbox_api_key`` change the stored one, and
``sandbox_credential_status`` says which one is in use.
``WEB_SEARCH_TOOL_NAME``, ``WEB_FETCH_TOOL_NAME`` and the two tool definitions name the web tools to the model,
and ``retargeted_tool_choice`` points a forced ``tool_choice`` at the search tool a declaration was renamed to.
"""

from gateway.services.tools._attached_mcp_servers import AttachedMcpServerIndex
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._candidate_tools import CandidateTools, ProviderToolDeclaration, decide_candidate_tools
from gateway.services.tools._chat_tool_calls import OTARI_TOOL_CALLS_FIELD, mcp_entry, without_otari_tool_calls
from gateway.services.tools._code_execution_admission import (
    CONTAINER_GONE_DETAIL_TEMPLATE,
    AdmittedCodeExecution,
    DeclaredCodeExecution,
    declare_code_execution,
)
from gateway.services.tools._code_execution_declarations import (
    CODE_EXECUTION_HEADER,
    code_execution_declaration_forms,
    decide_code_executor,
    declares_code_execution,
    extract_code_execution_tool,
    first_provider_code_execution_tool,
    native_code_execution_dialect,
    parse_code_execution_header,
    provider_attempt_kwargs,
    provider_runs_code_natively,
    resolve_code_executor_preference,
    with_native_code_execution_tool,
    with_typed_code_execution_tool,
)
from gateway.services.tools._code_execution_environments import (
    CodeExecutionEnvironmentPrices,
    CodeExecutionEnvironmentService,
)
from gateway.services.tools._code_execution_policy import (
    WorkspaceCodeExecutionPolicies,
    WorkspaceCodeExecutionPolicyPublic,
    WorkspaceCodeExecutionPolicyService,
    WorkspaceCodeExecutionPolicyUpdate,
)
from gateway.services.tools._code_execution_responses import CODE_INTERPRETER_CALL_ID_PREFIX
from gateway.services.tools._code_execution_tool import TOOL as CODE_EXECUTION_TOOL
from gateway.services.tools._combined_backend import CombinedToolBackend, owning_backend
from gateway.services.tools._declarations import Tool
from gateway.services.tools._direct_tool_availability import DirectToolAvailability
from gateway.services.tools._direct_tool_call import (
    DirectCaller,
    DirectToolAccounts,
    DirectToolCall,
    DirectToolGates,
    DirectToolLedger,
    DirectToolOutcome,
    DirectToolRate,
    DirectToolResult,
    DirectToolService,
    DirectToolUsage,
    WorkspaceWebPolicies,
)
from gateway.services.tools._file_search_admission import AdmittedFileSearch, FileSearchAdmission
from gateway.services.tools._file_search_backend import FileSearchBackend
from gateway.services.tools._file_search_responses import ResponsesFileSearchRendering
from gateway.services.tools._file_search_seam import (
    FileSearchFailedError,
    FileSearchHit,
    FileSearchOptions,
    FileSearchPort,
    FileSearchResult,
    FileSearchSource,
)
from gateway.services.tools._legacy_search_settings import LegacySearchValues, warn_about_legacy_search_settings
from gateway.services.tools._loop_limits import MAX_TOOL_ITERATIONS_CAP
from gateway.services.tools._mcp_admission import (
    AdmittedMcpServers,
    admit_mcp_servers,
    declares_provider_mcp,
    refuse_shadowed_builtin_tools,
)
from gateway.services.tools._mcp_connections import (
    CompletedConnection,
    FlowLanding,
    LinkSignIn,
    McpConnectionEligibility,
    McpConnectionService,
    McpRevocation,
    McpServerRef,
    McpUserTokens,
    SignInLinkTarget,
    StoredMcpOAuthClient,
)
from gateway.services.tools._mcp_grant_membership import McpGrantMembershipListener, McpOrganizationReach
from gateway.services.tools._mcp_server_fold import McpServerFold, McpServerFoldCandidate, McpServerFoldOutcome
from gateway.services.tools._mcp_server_health import (
    McpServerContact,
    McpServerContacts,
    WorkspaceMcpServerHealth,
    mcp_server_contacts,
)
from gateway.services.tools._mcp_server_logos import McpServerLogoService
from gateway.services.tools._mcp_server_requests import (
    McpServerRequestService,
)
from gateway.services.tools._mcp_sign_in import McpSignInBackend, McpSignInNeeded, McpSignInReason
from gateway.services.tools._mcp_signed_in_servers import McpSignedInServers
from gateway.services.tools._mcp_tool_listings import McpToolListings
from gateway.services.tools._mcp_workspace_servers import McpServerInWorkspace, McpWorkspaceServers
from gateway.services.tools._native import (
    SERVER_TOOL_USE_ID_PREFIX,
    Dialect,
    NativeCall,
    NativeRendering,
    Refusal,
)
from gateway.services.tools._organization_mcp_servers import (
    OrganizationMcpServerLimit,
    OrganizationMcpServerWorkspace,
    OrganizationMcpServerWorkspaces,
    OrganizationMcpServerWorkspaceService,
)
from gateway.services.tools._provider_tools import provider_tools
from gateway.services.tools._registry import BUILTIN_TOOLS, native_rendering
from gateway.services.tools._sandbox_credential import (
    SANDBOX_KEY_ENV,
    SandboxCredentialStatus,
    clear_sandbox_api_key,
    load_sandbox_credentials_at_startup,
    reset_sandbox_credential_cache,
    run_sandbox_credential_refresher,
    sandbox_api_key,
    sandbox_credential_status,
    store_sandbox_api_key,
)
from gateway.services.tools._screened_backend import ScreenedToolBackend, ToolCallGuard, screened_backend
from gateway.services.tools._search_provider_catalog import search_provider_catalog
from gateway.services.tools._search_tool_connection import check_test_input, run_connection_test
from gateway.services.tools._search_tool_overlay import reset_search_tool_cache, run_search_tool_refresher
from gateway.services.tools._search_tool_service import (
    ReadToolRate,
    ReadToolSettings,
    SearchCatalogCaller,
    SearchToolService,
    StageToolSetting,
    ToolRateInForce,
)
from gateway.services.tools._tool_prices import (
    PricedTool,
    admitted_tools,
    configured_tools_to_price,
    deployment_tool_rate_keys,
    enriching_fetch_tool,
    tools_to_price,
    unfunded_tool_detail,
    unfunded_tools,
    unpriced_tool_detail,
)
from gateway.services.tools._use_budget import MAX_USES_EXCEEDED_ERROR, ToolUseBudget, is_capped_call
from gateway.services.tools._web_access import WebAccessGrant, apply_web_access_policy, web_access_disabled_refusal
from gateway.services.tools._web_admission import (
    NO_WEB_TOOLS,
    AdmittedWebTools,
    DeclaredWebTools,
    WebClaims,
    WorkspaceWebExecutors,
    admit_web_access,
    enrichment_for,
    extract_web_tools,
    read_web_declarations,
    read_web_fetch_max_uses,
    read_web_search_max_uses,
    validate_web_declarations,
)
from gateway.services.tools._web_build import build_web_fetch_backend, build_web_search_backends
from gateway.services.tools._web_call_cap import WebToolCallCap
from gateway.services.tools._web_declarations import (
    WEB_FETCH_HEADER,
    WEB_SEARCH_HEADER,
    retargeted_tool_choice,
    web_search_declaration_forms,
    web_search_intercept_enabled,
)
from gateway.services.tools._web_fetch import WebFetchBackend, register_builtin_fetcher
from gateway.services.tools._web_names import (
    WEB_FETCH_TOOL_NAME,
    WEB_RETRIEVAL_RESULT_MAX_BYTES,
    WEB_SEARCH_NATIVE_TYPE_PREFIX,
    WEB_SEARCH_PURPOSE_HINT,
    WEB_SEARCH_TOOL_NAME,
    web_fetch_tool_definition,
    web_search_tool_definition,
)
from gateway.services.tools._web_provider_client import build_web_provider_client
from gateway.services.tools._web_search import (
    CHARS_PER_TOKEN,
    DEFAULT_MAX_TOKENS_PER_PAGE,
    DIRECT_DEFAULT_MAX_RESULTS,
    DirectFetch,
    DirectFetchResult,
    DirectSearch,
    DirectSearchResult,
    InLoopSearch,
    ResolvedFetch,
    ResolvedSearch,
    SearchQuery,
    WebSearchBackend,
    builtin_fetch_resolved,
    fetch_resolves,
    filter_hits_by_domain,
    page_budget_chars,
    pick_direct_fetch_instance,
    pick_direct_search_instance,
    resolve_direct_fetch,
    resolve_direct_search,
    resolve_fetch,
    resolve_in_loop_search,
    resolve_search,
    run_direct_fetch,
    run_direct_search,
    search_resolves,
    unpriced_direct_fetch_detail,
    unpriced_direct_search_detail,
    warn_about_tool_instances,
    web_search_configured,
)
from gateway.services.tools._web_search_keys import WebSearchKeyService, WorkspaceSearchKeys
from gateway.services.tools._web_search_responses import (
    WEB_SEARCH_CALL_ID_PREFIX,
    provider_web_searches,
    with_provider_web_searches,
)
from gateway.services.tools._web_search_results import DEFAULT_MAX_RESULTS, web_search_max_results_baseline
from gateway.services.tools._web_tool_failure import WebToolFailure
from gateway.services.tools._workspace_mcp_server_urls import WorkspaceMcpServerUrls

__all__ = [
    "AttachedMcpServerIndex",
    "DirectCaller",
    "DirectToolAccounts",
    "DirectToolCall",
    "DirectToolGates",
    "DirectToolLedger",
    "DirectToolOutcome",
    "DirectToolRate",
    "DirectToolResult",
    "DirectToolAvailability",
    "DirectToolService",
    "DirectToolUsage",
    "WorkspaceWebPolicies",
    "LegacySearchValues",
    "warn_about_legacy_search_settings",
    "MAX_TOOL_ITERATIONS_CAP",
    "CodeExecutionEnvironmentPrices",
    "CodeExecutionEnvironmentService",
    "WorkspaceCodeExecutionPolicies",
    "WorkspaceCodeExecutionPolicyPublic",
    "WorkspaceCodeExecutionPolicyService",
    "WorkspaceCodeExecutionPolicyUpdate",
    "BUILTIN_TOOLS",
    "AdmittedFileSearch",
    "FileSearchAdmission",
    "FileSearchBackend",
    "FileSearchFailedError",
    "FileSearchHit",
    "FileSearchOptions",
    "FileSearchPort",
    "FileSearchResult",
    "FileSearchSource",
    "ResponsesFileSearchRendering",
    "CODE_EXECUTION_HEADER",
    "CODE_EXECUTION_TOOL",
    "CODE_INTERPRETER_CALL_ID_PREFIX",
    "CombinedToolBackend",
    "ScreenedToolBackend",
    "ToolCallGuard",
    "screened_backend",
    "CONTAINER_GONE_DETAIL_TEMPLATE",
    "MAX_USES_EXCEEDED_ERROR",
    "OTARI_TOOL_CALLS_FIELD",
    "SERVER_TOOL_USE_ID_PREFIX",
    "WEB_SEARCH_CALL_ID_PREFIX",
    "WEB_FETCH_HEADER",
    "WEB_SEARCH_HEADER",
    "AdmittedCodeExecution",
    "DeclaredCodeExecution",
    "BuiltinTool",
    "CandidateTools",
    "ProviderToolDeclaration",
    "DeclaredWebTools",
    "Dialect",
    "NativeCall",
    "NativeRendering",
    "Refusal",
    "Tool",
    "ToolRateInForce",
    "ToolUseBudget",
    "AdmittedWebTools",
    "PricedTool",
    "admitted_tools",
    "configured_tools_to_price",
    "deployment_tool_rate_keys",
    "enriching_fetch_tool",
    "enrichment_for",
    "tools_to_price",
    "unfunded_tool_detail",
    "unfunded_tools",
    "unpriced_tool_detail",
    "NO_WEB_TOOLS",
    "WebAccessGrant",
    "WorkspaceWebExecutors",
    "WebClaims",
    "WebSearchKeyService",
    "WorkspaceSearchKeys",
    "McpGrantMembershipListener",
    "McpOrganizationReach",
    "CompletedConnection",
    "FlowLanding",
    "LinkSignIn",
    "McpConnectionEligibility",
    "McpConnectionService",
    "McpServerRequestService",
    "McpSignedInServers",
    "McpToolListings",
    "McpServerInWorkspace",
    "McpServerFold",
    "McpServerFoldCandidate",
    "McpServerFoldOutcome",
    "McpWorkspaceServers",
    "OrganizationMcpServerLimit",
    "OrganizationMcpServerWorkspace",
    "OrganizationMcpServerWorkspaceService",
    "OrganizationMcpServerWorkspaces",
    "McpServerContact",
    "McpServerContacts",
    "McpServerLogoService",
    "WorkspaceMcpServerHealth",
    "mcp_server_contacts",
    "McpRevocation",
    "McpServerRef",
    "SignInLinkTarget",
    "McpUserTokens",
    "McpSignInBackend",
    "McpSignInNeeded",
    "McpSignInReason",
    "StoredMcpOAuthClient",
    "AdmittedMcpServers",
    "WorkspaceMcpServerUrls",
    "admit_mcp_servers",
    "declares_provider_mcp",
    "admit_web_access",
    "apply_web_access_policy",
    "web_access_disabled_refusal",
    "code_execution_declaration_forms",
    "decide_code_executor",
    "decide_candidate_tools",
    "declare_code_execution",
    "declares_code_execution",
    "extract_code_execution_tool",
    "extract_web_tools",
    "first_provider_code_execution_tool",
    "is_capped_call",
    "mcp_entry",
    "native_code_execution_dialect",
    "native_rendering",
    "parse_code_execution_header",
    "provider_attempt_kwargs",
    "provider_runs_code_natively",
    "provider_tools",
    "provider_web_searches",
    "read_web_declarations",
    "read_web_fetch_max_uses",
    "read_web_search_max_uses",
    "refuse_shadowed_builtin_tools",
    "resolve_code_executor_preference",
    "with_native_code_execution_tool",
    "with_provider_web_searches",
    "with_typed_code_execution_tool",
    "validate_web_declarations",
    "web_search_declaration_forms",
    "web_search_intercept_enabled",
    "DEFAULT_MAX_RESULTS",
    "web_search_max_results_baseline",
    "search_provider_catalog",
    "ReadToolRate",
    "ReadToolSettings",
    "SearchCatalogCaller",
    "SearchToolService",
    "StageToolSetting",
    "check_test_input",
    "reset_search_tool_cache",
    "run_connection_test",
    "run_search_tool_refresher",
    "SANDBOX_KEY_ENV",
    "SandboxCredentialStatus",
    "clear_sandbox_api_key",
    "load_sandbox_credentials_at_startup",
    "reset_sandbox_credential_cache",
    "run_sandbox_credential_refresher",
    "sandbox_api_key",
    "sandbox_credential_status",
    "store_sandbox_api_key",
    "WEB_FETCH_TOOL_NAME",
    "WEB_RETRIEVAL_RESULT_MAX_BYTES",
    "WEB_SEARCH_NATIVE_TYPE_PREFIX",
    "WEB_SEARCH_PURPOSE_HINT",
    "WEB_SEARCH_TOOL_NAME",
    "web_fetch_tool_definition",
    "web_search_tool_definition",
    "InLoopSearch",
    "ResolvedFetch",
    "ResolvedSearch",
    "WebFetchBackend",
    "WebSearchBackend",
    "WebToolCallCap",
    "build_web_fetch_backend",
    "build_web_search_backends",
    "builtin_fetch_resolved",
    "register_builtin_fetcher",
    "resolve_fetch",
    "resolve_in_loop_search",
    "resolve_search",
    "retargeted_tool_choice",
    "CHARS_PER_TOKEN",
    "DEFAULT_MAX_TOKENS_PER_PAGE",
    "DIRECT_DEFAULT_MAX_RESULTS",
    "DirectFetch",
    "DirectFetchResult",
    "DirectSearch",
    "DirectSearchResult",
    "SearchQuery",
    "WebToolFailure",
    "without_otari_tool_calls",
    "build_web_provider_client",
    "filter_hits_by_domain",
    "owning_backend",
    "page_budget_chars",
    "pick_direct_fetch_instance",
    "pick_direct_search_instance",
    "resolve_direct_fetch",
    "resolve_direct_search",
    "fetch_resolves",
    "run_direct_fetch",
    "run_direct_search",
    "unpriced_direct_fetch_detail",
    "unpriced_direct_search_detail",
    "search_resolves",
    "warn_about_tool_instances",
    "web_search_configured",
]
