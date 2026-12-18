"""Assumes the caller declares each tool in the provider's own words and sends no ``Otari-*``
executor header; a workspace's code execution pin is not consulted.
"""

from typing import Any

from gateway.core.config import GatewayConfig
from gateway.models.tools import CodeExecutor
from gateway.services.tools import _code_execution_tool, _web_search_tool
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._candidate_tools import CandidateTools, ProviderToolDeclaration, decide_candidate_tools
from gateway.services.tools._native import Dialect
from gateway.services.tools._registry import BUILTIN_TOOLS
from gateway.services.tools._web_declarations import web_search_intercept_enabled

_PROVIDER_WORDS: tuple[tuple[Dialect, dict[str, Any]], ...] = (
    (Dialect.MESSAGES, {"type": "web_search_20250305"}),
    (Dialect.MESSAGES, {"type": "web_fetch_20250910"}),
    (Dialect.MESSAGES, {"type": "code_execution_20250825"}),
    (Dialect.RESPONSES, {"type": "web_search"}),
    (Dialect.RESPONSES, {"type": "code_interpreter"}),
)


# Tools in the provider's own format (Gemini's ``google_search``, ``url_context``,
# ``code_execution``) are forwarded untouched; the provider runs them.
_OWN_TOOL_FORMATS = frozenset({"gemini", "vertexai"})


def _deployment_preference(config: GatewayConfig, tool: BuiltinTool) -> CodeExecutor:
    if tool is _code_execution_tool.TOOL:
        return config.effective_code_executor()
    if tool is _web_search_tool.TOOL and web_search_intercept_enabled(config):
        return CodeExecutor.OTARI
    return CodeExecutor.AUTO


def provider_tools(config: GatewayConfig, provider: str) -> CandidateTools:
    if provider in _OWN_TOOL_FORMATS:
        claimed = frozenset(
            tool.name
            for tool in BUILTIN_TOOLS
            if _deployment_preference(config, tool) is CodeExecutor.OTARI and tool.configured(config)
        )
        return CandidateTools(claimed=claimed, native=frozenset(tool.name for tool in BUILTIN_TOOLS) - claimed)
    answer = CandidateTools()
    for tool in BUILTIN_TOOLS:
        dialect, entry = next(
            (
                (dialect, entry)
                for dialect, entry in _PROVIDER_WORDS
                if tool.runs_natively(entry, provider=provider, dialect=dialect)
            ),
            (Dialect.CHAT, {"type": tool.name}),
        )
        declaration = ProviderToolDeclaration(
            tool=tool,
            entry=entry,
            preference=_deployment_preference(config, tool),
            backend_configured=tool.configured(config),
        )
        answer |= decide_candidate_tools([declaration], providers=[provider], dialect=dialect)[0]
    return answer
