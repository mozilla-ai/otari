"""An OpenAI ``function`` named ``web_search`` is never claimed, or the caller's handler would never
fire.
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

# It can add a claim but never remove one ``web_search_intercept`` makes.
WEB_SEARCH_HEADER = "Otari-Web-Search"
# Separate because a caller may want the provider's fetch and the gateway's search, or the reverse.
WEB_FETCH_HEADER = "Otari-Web-Fetch"


# The prefix match keeps future Anthropic versions (``web_search_20991231``) and OpenAI's Responses
# spellings (``web_search_preview``) working without a release.
_BARE_WEB_SEARCH_TYPE = "web_search"


def _is_web_search_tool_type(type_value: Any) -> bool:
    if not isinstance(type_value, str):
        return False
    return type_value == Tool.WEB_SEARCH


def is_provider_web_search_tool_type(type_value: Any) -> bool:
    if not isinstance(type_value, str):
        return False
    return type_value == _BARE_WEB_SEARCH_TYPE or type_value.startswith(WEB_SEARCH_NATIVE_TYPE_PREFIX)


def _is_any_web_search_tool_type(type_value: Any) -> bool:
    return _is_web_search_tool_type(type_value) or is_provider_web_search_tool_type(type_value)


# Anthropic's dated keyword is native on Messages and OpenAI's bare and preview keywords on
# Responses; any other pairing is unrunnable.
_ANTHROPIC_WEB_SEARCH_TYPE = re.compile(r"web_search_\d{8}")
_OPENAI_WEB_SEARCH_PREVIEW_PREFIX = "web_search_preview"

# DeepSeek runs both providers' keywords on its compatible APIs: Anthropic's dated
# one on Messages with every model, and the bare one on Responses with
# deepseek-v4-pro only. deepseek-flash ignores it there and answers without
# searching, so the gateway runs the search for it.
_DEEPSEEK = "deepseek"
_DEEPSEEK_RESPONSES_SEARCH_MODEL = "deepseek-v4-pro"


def _native_web_search_pairing(type_value: Any) -> tuple[str, Dialect] | None:
    if not isinstance(type_value, str):
        return None
    if type_value == _BARE_WEB_SEARCH_TYPE or type_value.startswith(_OPENAI_WEB_SEARCH_PREVIEW_PREFIX):
        return ("openai", Dialect.RESPONSES)
    if _ANTHROPIC_WEB_SEARCH_TYPE.fullmatch(type_value):
        return ("anthropic", Dialect.MESSAGES)
    return None


def is_anthropic_web_search_tool(tool_entry: dict[str, Any]) -> bool:
    return _native_web_search_pairing(tool_entry.get("type")) == ("anthropic", Dialect.MESSAGES)


def first_provider_web_search_tool(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    return first_matching_tool(tools, is_provider_web_search_tool_type)


def provider_runs_web_search_natively(
    tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
) -> bool:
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
    return _parse_executor_header(value, WEB_SEARCH_HEADER)


def web_search_header_conflicts(requested: CodeExecutor | None, *, intercept: bool) -> bool:
    """``web_search_intercept`` puts every search under the workspace's web-search policy and tool
    pricing, so a caller's header may not opt out of it.
    """
    return intercept and requested is CodeExecutor.PROVIDER


def _is_web_fetch_tool_type(type_value: Any) -> bool:
    return isinstance(type_value, str) and type_value == Tool.WEB_FETCH


def is_provider_web_fetch_tool_type(type_value: Any) -> bool:
    return isinstance(type_value, str) and type_value.startswith(WEB_FETCH_NATIVE_TYPE_PREFIX)


def _is_any_web_fetch_tool_type(type_value: Any) -> bool:
    return _is_web_fetch_tool_type(type_value) or is_provider_web_fetch_tool_type(type_value)


def declares_web_search(tools: list[dict[str, Any]] | None) -> bool:
    return any(isinstance(entry, dict) and _is_any_web_search_tool_type(entry.get("type")) for entry in tools or [])


def declares_web_fetch(tools: list[dict[str, Any]] | None) -> bool:
    return any(isinstance(entry, dict) and _is_any_web_fetch_tool_type(entry.get("type")) for entry in tools or [])


def first_provider_web_fetch_tool(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    return first_matching_tool(tools, is_provider_web_fetch_tool_type)


def provider_runs_web_fetch_natively(
    tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
) -> bool:
    if provider is None or tool_entry is None:
        return False
    type_value = tool_entry.get("type")
    return (
        isinstance(type_value, str)
        and ANTHROPIC_WEB_FETCH_TYPE.fullmatch(type_value) is not None
        and (provider.lower(), dialect) == ("anthropic", Dialect.MESSAGES)
    )


def parse_web_fetch_header(value: str | None) -> CodeExecutor | None:
    return _parse_executor_header(value, WEB_FETCH_HEADER)


def extract_web_search_tool(
    tools: list[dict[str, Any]] | None,
    *,
    intercept: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """With ``intercept`` off only the explicit ``otari_web_search`` is extracted; provider-named
    keywords reach the provider unchanged.
    """
    predicate = _is_any_web_search_tool_type if intercept else _is_web_search_tool_type
    return extract_first_matching_tool(tools, predicate)


def extract_web_fetch_tool(
    tools: list[dict[str, Any]] | None,
    *,
    claim: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    predicate = _is_any_web_fetch_tool_type if claim else _is_web_fetch_tool_type
    return extract_first_matching_tool(tools, predicate)


def web_search_intercept_enabled(config: GatewayConfig | None = None) -> bool:
    """Off when unset, so an upgrade never changes who runs a search."""
    configured = config.web_search_intercept if config is not None else None
    if configured is not None:
        return configured
    raw = otari_env("WEB_SEARCH_INTERCEPT")
    if raw is None:
        return False
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def web_search_declaration_forms(config: GatewayConfig | None = None) -> list[str]:
    """The dated form is spelled with a placeholder because the match is a prefix, so any suffix
    works, including future Anthropic versions.
    """
    forms = [str(Tool.WEB_SEARCH)]
    if web_search_intercept_enabled(config):
        forms += [_BARE_WEB_SEARCH_TYPE, f"{WEB_SEARCH_NATIVE_TYPE_PREFIX}<date>"]
    return forms


def retargeted_tool_choice(tool_choice: Any, declared_name: str) -> Any:
    """The declaration is replaced by the backend's tool, so a ``tool_choice`` naming the caller's
    own tool must be rewritten or the provider rejects it.
    """
    if not isinstance(tool_choice, dict) or declared_name == WEB_SEARCH_TOOL_NAME:
        return tool_choice
    if tool_choice.get("name") == declared_name:
        return {**tool_choice, "name": WEB_SEARCH_TOOL_NAME}
    function = tool_choice.get("function")
    if isinstance(function, dict) and function.get("name") == declared_name:
        return {**tool_choice, "function": {**function, "name": WEB_SEARCH_TOOL_NAME}}
    return tool_choice
