"""The built-in tool registry, and the hand-kept tool lists that must agree with it."""

import ast
from pathlib import Path
from typing import Any

import pytest

from gateway.adapters.code_execution_adapter import ProtocolCodeExecutionAdapter
from gateway.api.routes.tools import _DirectAvailability, _managed_tools, _WorkspaceSwitches
from gateway.core.config import GatewayConfig
from gateway.schemas.usage_and_telemetry import GATEWAY_TOOL_NAMES
from gateway.services._tool_loop import ToolBackend
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, SandboxBackend
from gateway.services.tools import (
    BUILTIN_TOOLS,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    BuiltinTool,
    Dialect,
    NativeCall,
    Refusal,
    Tool,
    WebFetchBackend,
    WebSearchBackend,
    WebToolCallCap,
    builtin_fetch_resolved,
    native_rendering,
    resolve_in_loop_search,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "src" / "gateway" / "services" / "tools" / "_registry.py"
TOOL_ENV = (
    "OTARI_SANDBOX_URL",
    "OTARI_WEB_FETCH_ENABLED",
    "OTARI_WEB_SEARCH_URL",
    "OTARI_WEB_SEARCH_PROVIDER",
    "OTARI_WEB_SEARCH_PROVIDER_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_tool_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in TOOL_ENV:
        monkeypatch.delenv(name, raising=False)


def test_the_registry_is_a_literal_tuple() -> None:
    """Nothing scans and nothing computes: the line in the repo is the whole answer."""
    tree = ast.parse(REGISTRY_PATH.read_text(encoding="utf-8"))
    assignments = [
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "BUILTIN_TOOLS"
    ]
    assert len(assignments) == 1, "BUILTIN_TOOLS is assigned once, with its annotation"
    value = assignments[0].value
    assert isinstance(value, ast.Tuple), "BUILTIN_TOOLS is a tuple literal, not a computed value"
    assert all(isinstance(element, ast.Attribute | ast.Name) for element in value.elts), (
        "each entry names the BuiltinTool its own module declares; none is constructed in the registry"
    )


def test_listed_tools_have_distinct_names() -> None:
    names = [tool.name for tool in BUILTIN_TOOLS]
    assert len(set(names)) == len(names), "two listed tools share a name"


def test_every_gateway_tool_type_has_exactly_one_listed_tool() -> None:
    """A tool a caller can declare and the registry does not list, or the reverse, fails here."""
    assert {f"otari_{tool.name}" for tool in BUILTIN_TOOLS} == {str(member) for member in Tool}


def test_usage_filters_on_exactly_the_listed_tools() -> None:
    assert set(GATEWAY_TOOL_NAMES) == {tool.name for tool in BUILTIN_TOOLS}


def test_a_listed_tool_can_be_put_in_a_set() -> None:
    """A tool is identified by its name, so its renderings must not cost it its hash."""
    assert len(set(BUILTIN_TOOLS)) == len(BUILTIN_TOOLS)


def _backend_for(tool: BuiltinTool) -> ToolBackend:
    """The backend that runs ``tool``, built without opening a connection."""
    if tool.name == WEB_SEARCH_TOOL_NAME:
        config = GatewayConfig(search_tools={"searxng": {"provider": "searxng", "api_base": "http://search.invalid"}})
        search = resolve_in_loop_search(config, None)
        assert search is not None
        return WebSearchBackend(search, cap=WebToolCallCap(10), max_results=5)
    if tool.name == WEB_FETCH_TOOL_NAME:
        return WebFetchBackend(builtin_fetch_resolved())
    if tool.name == CODE_EXECUTION_TOOL_NAME:
        return SandboxBackend(port=ProtocolCodeExecutionAdapter("http://sandbox.invalid"))
    raise AssertionError(f"no backend case for listed tool {tool.name!r}")


def _definition_of(tool: BuiltinTool, backend: ToolBackend) -> dict[str, Any]:
    [definition] = [entry for entry in backend.openai_tools if entry["function"]["name"] == tool.name]
    return definition


@pytest.mark.parametrize("tool", BUILTIN_TOOLS, ids=lambda tool: tool.name)
def test_the_backend_that_runs_a_tool_advertises_a_new_definition_of_it_on_every_read(tool: BuiltinTool) -> None:
    backend = _backend_for(tool)
    definition = _definition_of(tool, backend)
    assert definition["type"] == "function"
    assert _definition_of(tool, backend) is not definition, "a caller mutating one definition must not change the next"
    assert backend.owns_tool(tool.name)
    assert tool.name in dict(backend.purpose_hints())


def test_the_listing_publishes_the_code_execution_definition_the_model_is_given() -> None:
    port = ProtocolCodeExecutionAdapter("http://sandbox.invalid")
    config = GatewayConfig(sandbox_url="http://sandbox.invalid")
    listed = _managed_tools(config, _WorkspaceSwitches(), _DirectAvailability(), port.languages)
    [code_execution] = [tool for tool in listed if tool.id == Tool.CODE_EXECUTION]
    [given] = SandboxBackend(port=port).openai_tools
    assert code_execution.input_schema == given["function"]["parameters"]
    assert code_execution.description == given["function"]["description"]


@pytest.mark.parametrize("tool", BUILTIN_TOOLS, ids=lambda tool: tool.name)
def test_a_listed_tool_is_reachable_by_name_in_every_dialect_it_renders(tool: BuiltinTool) -> None:
    """The registry is how a loop finds a rendering, so every declared one must answer."""
    for dialect, rendering in tool.native.items():
        assert native_rendering(tool.name, dialect) is rendering
    for dialect in Dialect:
        if dialect not in tool.native:
            assert native_rendering(tool.name, dialect) is None


def test_chat_completions_reports_every_builtin_tool() -> None:
    assert native_rendering(WEB_SEARCH_TOOL_NAME, Dialect.CHAT) is not None
    assert native_rendering(WEB_FETCH_TOOL_NAME, Dialect.CHAT) is not None
    assert native_rendering(CODE_EXECUTION_TOOL_NAME, Dialect.CHAT) is not None


@pytest.mark.parametrize("tool", BUILTIN_TOOLS, ids=lambda tool: tool.name)
def test_only_chat_completions_announces_a_call_as_it_starts(tool: BuiltinTool) -> None:
    """Messages and Responses describe a call once it ended; Chat Completions reports it running too."""
    call = NativeCall(tool.name, "call_1", {})
    for dialect, rendering in tool.native.items():
        assert bool(rendering.started(call)) is (dialect is Dialect.CHAT)


@pytest.mark.parametrize(
    ("declared_type", "expected"),
    [
        ("code_execution_20250825", {Dialect.CHAT, Dialect.MESSAGES}),
        ("code_interpreter", {Dialect.CHAT, Dialect.RESPONSES}),
        ("code_execution", {Dialect.CHAT}),
        ("otari_code_execution", {Dialect.CHAT}),
    ],
)
def test_code_execution_is_rendered_only_in_the_dialect_whose_keyword_declared_it(
    declared_type: str, expected: set[Dialect]
) -> None:
    """A provider's keyword asks for that provider's blocks back; Chat Completions reports every declaration."""
    rendered = {
        dialect
        for dialect in Dialect
        if (rendering := native_rendering(CODE_EXECUTION_TOOL_NAME, dialect)) is not None
        and rendering.declared({"type": declared_type})
    }
    assert rendered == expected


@pytest.mark.parametrize("dialect", list(Dialect))
def test_a_code_execution_is_never_refused_for_a_call_limit(dialect: Dialect) -> None:
    rendering = native_rendering(CODE_EXECUTION_TOOL_NAME, dialect)
    assert rendering is not None

    assert rendering.refused(NativeCall(CODE_EXECUTION_TOOL_NAME, "c1", {}), Refusal.CALL_LIMIT) == []


def test_a_code_execution_with_invalid_input_is_reported_failed_in_every_dialect() -> None:
    call = NativeCall(CODE_EXECUTION_TOOL_NAME, "c1", {})

    def rendered(dialect: Dialect) -> list[Any]:
        rendering = native_rendering(CODE_EXECUTION_TOOL_NAME, dialect)
        assert rendering is not None
        return rendering.refused(call, Refusal.INVALID_INPUT)

    [entry] = rendered(Dialect.CHAT)
    assert (entry["status"], entry["error"]["tag"]) == ("failed", "invalid_input")
    _use, result = rendered(Dialect.MESSAGES)
    assert result.content.error_code == "invalid_tool_input"
    [item] = rendered(Dialect.RESPONSES)
    assert (item.type, item.status) == ("code_interpreter_call", "failed")


def test_a_name_the_registry_does_not_list_has_no_rendering() -> None:
    """An MCP server may expose a tool of its own; nothing announces it natively."""
    assert native_rendering("a_tool_an_mcp_server_supplied", Dialect.MESSAGES) is None


@pytest.mark.parametrize(
    ("overrides", "env"),
    [
        ({}, {}),
        ({"web_fetch_enabled": True}, {}),
        ({"web_fetch_enabled": False}, {}),
        ({"search_tools": {"searxng": {"provider": "searxng", "api_base": "http://search.invalid"}}}, {}),
        ({"web_search_url": "http://search.invalid"}, {}),
        ({"web_search_provider": "brave", "web_search_provider_api_key": "key"}, {}),
        ({"web_search_provider": "brave"}, {}),
        ({"sandbox_url": "http://sandbox.invalid"}, {}),
        ({}, {"OTARI_SANDBOX_URL": "http://sandbox.invalid"}),
        # A hosted provider needs no URL, so a reading that goes by sandbox_url
        # publishes "unavailable" for a deployment that runs code perfectly well.
        ({"sandbox_provider": "e2b"}, {}),
        ({}, {"OTARI_WEB_SEARCH_URL": "http://search.invalid"}),
    ],
    ids=[
        "nothing",
        "fetch-enabled",
        "fetch-disabled",
        "search-tool",
        "search-url",
        "search-provider",
        "search-provider-without-key",
        "sandbox-url",
        "sandbox-url-from-env",
        "sandbox-hosted-provider-without-url",
        "search-url-from-env",
    ],
)
def test_configured_agrees_with_what_the_tools_endpoint_reports(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], env: dict[str, str]
) -> None:
    config = GatewayConfig(**overrides)
    # Set after the config is built, so the answer depends on the environment read and not on the field.
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    listed = _managed_tools(config, _WorkspaceSwitches(), _DirectAvailability(), ())
    reported = {tool.id: tool.available for tool in listed}

    assert reported == {f"otari_{tool.name}": tool.configured(config) for tool in BUILTIN_TOOLS}


# The vocabularies a request reaches the scope gate in, and the one it cannot.
# NOTE: Gemini's untyped ``{"code_execution": {}}`` is absent because the route
# rewrites it to a typed entry before the gate reads the declarations.
_DECLARATIONS: dict[str, tuple[list[dict[str, Any]], set[str]]] = {
    "the gateway's own types": (
        [{"type": "otari_web_search"}, {"type": "otari_web_fetch"}, {"type": "otari_code_execution"}],
        {WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME, CODE_EXECUTION_TOOL_NAME},
    ),
    "anthropic's dated keywords": (
        [{"type": "web_search_20250305"}, {"type": "web_fetch_20250910"}, {"type": "code_execution_20250522"}],
        {WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME, CODE_EXECUTION_TOOL_NAME},
    ),
    "openai's keywords": (
        [{"type": "web_search_preview"}, {"type": "code_interpreter"}],
        {WEB_SEARCH_TOOL_NAME, CODE_EXECUTION_TOOL_NAME},
    ),
    "a caller's own function of the same name": (
        [{"type": "function", "function": {"name": "web_search"}}, {"type": "function", "name": "code_execution"}],
        set(),
    ),
    "nothing": ([], set()),
}


@pytest.mark.parametrize("vocabulary", list(_DECLARATIONS))
def test_each_tool_recognizes_a_declaration_of_itself_and_no_other(vocabulary: str) -> None:
    """``declares`` decides whether a key needs the tool's scope, so a wrong answer refuses or admits wrongly."""
    tools, expected = _DECLARATIONS[vocabulary]

    assert {tool.name for tool in BUILTIN_TOOLS if tool.declares(tools)} == expected


@pytest.mark.parametrize("tool", BUILTIN_TOOLS, ids=lambda tool: tool.name)
def test_no_tool_reads_an_entry_that_is_not_a_mapping(tool: BuiltinTool) -> None:
    assert not tool.declares(None)
    assert not tool.declares(["web_search", None])  # type: ignore[list-item]
