"""How a request declares the managed web tools, and whether the gateway claims a provider's own search or fetch.

The explicit ``otari_web_search`` and ``otari_web_fetch`` types always run on the gateway.
A provider-native web-search keyword (``web_search`` / ``web_search_<date>``)
is forwarded to the upstream provider unless ``web_search_intercept`` is on or
:data:`WEB_SEARCH_HEADER` asks otherwise. The header takes ``CodeExecutor``'s
vocabulary: ``auto`` claims the keyword for each attempt whose provider cannot
run it (Anthropic's dated keyword on Messages, OpenAI's on Responses are the
native pairings, and DeepSeek runs either on the matching API, the Responses one
with deepseek-v4-pro only), ``otari`` always, ``provider`` never, and none of them can
undo interception. Interception is off by default because turning it on
silently takes a search away from a provider that would have run it (see
``docs/tools.md``). An OpenAI ``function`` named ``web_search`` is deliberately
*not* claimed even then: that is a caller's own tool, and hijacking it means the
caller's handler never fires and it never gets back a ``tool_call`` it can
dispatch.

Anthropic's web-fetch keyword (``web_fetch_<date>``) follows the same rule under
:data:`WEB_FETCH_HEADER`, with no deployment-wide interception of its own.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from gateway.core.env import otari_env
from gateway.models.tools import CodeExecutor
from gateway.services.tools._declarations import Tool, extract_first_matching_tool, first_matching_tool
from gateway.services.tools._native import Dialect
from gateway.services.tools._web_names import (
    ANTHROPIC_WEB_FETCH_TYPE,
    WEB_FETCH_NATIVE_TYPE_PREFIX,
    WEB_SEARCH_NATIVE_TYPE_PREFIX,
    WEB_SEARCH_TOOL_NAME,
)

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig

# Per-request choice of who runs a provider-named web-search declaration, in the
# same vocabulary and for the same reason as ``CODE_EXECUTION_HEADER``. It can
# add a claim but never remove one ``web_search_intercept`` makes.
WEB_SEARCH_HEADER = "Otari-Web-Search"
# The same choice for a provider-named web-fetch declaration, separate because a
# caller may want the provider's fetch and the gateway's search, or the reverse.
WEB_FETCH_HEADER = "Otari-Web-Fetch"


# The provider-named web-search keywords the gateway claims when interception is
# on: the bare short form, and any dated/preview variant. The prefix match keeps
# future Anthropic versions (``web_search_20991231``) and OpenAI's Responses
# spellings (``web_search_preview``) working without a release here.
_BARE_WEB_SEARCH_TYPE = "web_search"


def _is_web_search_tool_type(type_value: Any) -> bool:
    """Recognize the explicit gateway-managed web_search tool type.

    Matches only ``"otari_web_search"``. Provider-named keywords
    (``"web_search"``, ``"web_search_<date>"``) are *not* matched; they pass
    through unchanged to the upstream provider, which runs the search itself.
    """
    if not isinstance(type_value, str):
        return False
    return type_value == Tool.WEB_SEARCH


def is_provider_web_search_tool_type(type_value: Any) -> bool:
    """Recognize a provider-named web-search keyword (interception only).

    ``"web_search"`` (Claude Code's short form, OpenAI Responses' native type)
    or any ``"web_search_<suffix>"`` variant. Does not match
    ``"otari_web_search"``, which :func:`_is_web_search_tool_type` owns.
    """
    if not isinstance(type_value, str):
        return False
    return type_value == _BARE_WEB_SEARCH_TYPE or type_value.startswith(WEB_SEARCH_NATIVE_TYPE_PREFIX)


def _is_any_web_search_tool_type(type_value: Any) -> bool:
    """The gateway-managed type or a provider-named keyword."""
    return _is_web_search_tool_type(type_value) or is_provider_web_search_tool_type(type_value)


# Where a provider-named web-search keyword is the provider's own: Anthropic's
# dated keyword on Messages, OpenAI's bare and preview keywords on Responses.
# Every other pairing, a keyword in the other provider's words included, names a
# search the dispatched provider cannot run, with one exception below.
_ANTHROPIC_WEB_SEARCH_TYPE = re.compile(r"web_search_\d{8}")
_OPENAI_WEB_SEARCH_PREVIEW_PREFIX = "web_search_preview"

# DeepSeek runs both providers' keywords on its compatible APIs: Anthropic's dated
# one on Messages with every model, and the bare one on Responses with
# deepseek-v4-pro only. deepseek-flash ignores it there and answers without
# searching, so the gateway runs the search for it.
_DEEPSEEK = "deepseek"
_DEEPSEEK_RESPONSES_SEARCH_MODEL = "deepseek-v4-pro"


def _native_web_search_pairing(type_value: Any) -> tuple[str, Dialect] | None:
    """The ``(provider, dialect)`` a provider-named web-search keyword is native to."""
    if not isinstance(type_value, str):
        return None
    if type_value == _BARE_WEB_SEARCH_TYPE or type_value.startswith(_OPENAI_WEB_SEARCH_PREVIEW_PREFIX):
        return ("openai", Dialect.RESPONSES)
    if _ANTHROPIC_WEB_SEARCH_TYPE.fullmatch(type_value):
        return ("anthropic", Dialect.MESSAGES)
    return None


def is_anthropic_web_search_tool(tool_entry: dict[str, Any]) -> bool:
    """Whether ``tool_entry`` is Anthropic's dated web-search keyword (``web_search_<date>``)."""
    return _native_web_search_pairing(tool_entry.get("type")) == ("anthropic", Dialect.MESSAGES)


def first_provider_web_search_tool(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The first provider-named web-search declaration in ``tools``, if any."""
    return first_matching_tool(tools, is_provider_web_search_tool_type)


def provider_runs_web_search_natively(
    tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
) -> bool:
    """Whether the dispatched provider would run this web-search declaration itself.

    The web-search counterpart of :func:`provider_runs_code_natively`. ``None``
    for the provider reads as not native, as it does there.
    """
    if provider is None or tool_entry is None:
        return False
    type_value = tool_entry.get("type")
    native = _native_web_search_pairing(type_value)
    if native is None:
        return False
    if native == (provider.lower(), dialect):
        return True
    if provider.lower() != _DEEPSEEK or native[1] is not dialect:
        return False
    return dialect is Dialect.MESSAGES or (
        type_value == _BARE_WEB_SEARCH_TYPE and model == _DEEPSEEK_RESPONSES_SEARCH_MODEL
    )


def _parse_executor_header(value: str | None, header: str) -> CodeExecutor | None:
    if value is None or not value.strip():
        return None
    executor = CodeExecutor.parse(value)
    if executor is None:
        msg = f"{header} must be one of {', '.join(e.value for e in CodeExecutor)}"
        raise ValueError(msg)
    return executor


def parse_web_search_header(value: str | None) -> CodeExecutor | None:
    """Who a request asked to run its web search, ``None`` when it asked for no one.

    Raises ``ValueError`` for a value outside the vocabulary, as
    :func:`parse_code_execution_header` does.
    """
    return _parse_executor_header(value, WEB_SEARCH_HEADER)


def web_search_header_conflicts(requested: CodeExecutor | None, *, intercept: bool) -> bool:
    """Whether the request asked the provider to run a search the deployment claims.

    ``web_search_intercept`` is what puts every search under the workspace's
    web-search policy and tool pricing, so a caller's header may not opt out of it.
    """
    return intercept and requested is CodeExecutor.PROVIDER


def _is_web_fetch_tool_type(type_value: Any) -> bool:
    """Recognize only the canonical gateway-managed Fetch declaration."""
    return isinstance(type_value, str) and type_value == Tool.WEB_FETCH


def is_provider_web_fetch_tool_type(type_value: Any) -> bool:
    """Recognize a provider-named web-fetch keyword, any ``"web_fetch_<suffix>"``."""
    return isinstance(type_value, str) and type_value.startswith(WEB_FETCH_NATIVE_TYPE_PREFIX)


def _is_any_web_fetch_tool_type(type_value: Any) -> bool:
    """The gateway-managed type or a provider-named keyword."""
    return _is_web_fetch_tool_type(type_value) or is_provider_web_fetch_tool_type(type_value)


def declares_web_search(tools: list[dict[str, Any]] | None) -> bool:
    """Whether ``tools`` asks for a web search in any vocabulary, the gateway's or a provider's."""
    return any(isinstance(entry, dict) and _is_any_web_search_tool_type(entry.get("type")) for entry in tools or [])


def declares_web_fetch(tools: list[dict[str, Any]] | None) -> bool:
    """Whether ``tools`` asks for a web fetch in any vocabulary, the gateway's or a provider's."""
    return any(isinstance(entry, dict) and _is_any_web_fetch_tool_type(entry.get("type")) for entry in tools or [])


def first_provider_web_fetch_tool(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The first provider-named web-fetch declaration in ``tools``, if any."""
    return first_matching_tool(tools, is_provider_web_fetch_tool_type)


def provider_runs_web_fetch_natively(
    tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
) -> bool:
    """Whether the dispatched provider would run this web-fetch declaration itself."""
    if provider is None or tool_entry is None:
        return False
    type_value = tool_entry.get("type")
    return (
        isinstance(type_value, str)
        and ANTHROPIC_WEB_FETCH_TYPE.fullmatch(type_value) is not None
        and (provider.lower(), dialect) == ("anthropic", Dialect.MESSAGES)
    )


def parse_web_fetch_header(value: str | None) -> CodeExecutor | None:
    """Who a request asked to run its web fetch, ``None`` when it asked for no one.

    Raises ``ValueError`` for a value outside the vocabulary.
    """
    return _parse_executor_header(value, WEB_FETCH_HEADER)


def extract_web_search_tool(
    tools: list[dict[str, Any]] | None,
    *,
    intercept: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Pull the first gateway-run web-search entry out of ``tools``.

    With ``intercept`` off (the default) only the explicit
    ``{"type": "otari_web_search"}`` is extracted; provider-named web_search
    keywords stay in ``tools[]`` and reach the upstream provider unchanged.

    With ``intercept`` on, the provider-named keywords (``web_search``,
    ``web_search_<date>``) are claimed too, so a client that only speaks a
    provider's vocabulary reaches the gateway's backend. An OpenAI ``function``
    named ``web_search`` is still never claimed; see the module docstring.
    """
    predicate = _is_any_web_search_tool_type if intercept else _is_web_search_tool_type
    return extract_first_matching_tool(tools, predicate)


def extract_web_fetch_tool(
    tools: list[dict[str, Any]] | None,
    *,
    claim: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Pull the first gateway-run Fetch declaration, leaving a provider's keyword alone unless ``claim``."""
    predicate = _is_any_web_fetch_tool_type if claim else _is_web_fetch_tool_type
    return extract_first_matching_tool(tools, predicate)


def web_search_intercept_enabled(config: GatewayConfig | None = None) -> bool:
    """Whether provider-named web-search keywords are claimed by the gateway.

    Effective config value (dashboard override / ``OTARI_WEB_SEARCH_INTERCEPT`` env /
    YAML) first, falling back to the env var so pure-env deployments work without a
    config file. Off when unset, so an upgrade never changes who runs a search.
    """
    configured = config.web_search_intercept if config is not None else None
    if configured is not None:
        return configured
    raw = otari_env("WEB_SEARCH_INTERCEPT")
    if raw is None:
        return False
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def web_search_declaration_forms(config: GatewayConfig | None = None) -> list[str]:
    """Every ``tools[].type`` this deployment routes to the web-search backend.

    Advertised by ``GET /api/v1/tools``. The dated form is spelled with a placeholder
    (``web_search_<date>``) because the match is a prefix, not a fixed list: any
    suffix works, including future Anthropic versions.
    """
    forms = [str(Tool.WEB_SEARCH)]
    if web_search_intercept_enabled(config):
        forms += [_BARE_WEB_SEARCH_TYPE, f"{WEB_SEARCH_NATIVE_TYPE_PREFIX}<date>"]
    return forms


def retargeted_tool_choice(tool_choice: Any, declared_name: str) -> Any:
    """Point a forced ``tool_choice`` at the gateway's canonical web-search tool.

    A caller may declare web search under its own name
    (``{"type": "web_search_20250305", "name": "search_the_web"}``) and force it
    with a matching ``tool_choice``. The declaration is replaced by the backend's
    own tool, which is named :data:`WEB_SEARCH_TOOL_NAME`, so an unrewritten
    ``tool_choice`` would name a tool the provider never received and be rejected.

    Only a choice naming ``declared_name`` is rewritten; ``auto`` / ``any`` /
    ``none`` and choices naming a different tool pass through untouched. Returns a
    new object rather than mutating the caller's.
    """
    if not isinstance(tool_choice, dict) or declared_name == WEB_SEARCH_TOOL_NAME:
        return tool_choice
    # Anthropic: {"type": "tool", "name": ...}. Responses: {"type": "function", "name": ...}.
    if tool_choice.get("name") == declared_name:
        return {**tool_choice, "name": WEB_SEARCH_TOOL_NAME}
    # Chat Completions: {"type": "function", "function": {"name": ...}}.
    function = tool_choice.get("function")
    if isinstance(function, dict) and function.get("name") == declared_name:
        return {**tool_choice, "function": {**function, "name": WEB_SEARCH_TOOL_NAME}}
    return tool_choice
