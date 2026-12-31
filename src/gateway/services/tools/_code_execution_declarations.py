from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from any_llm import AnyLLM

from gateway.models.tools import CodeExecutor
from gateway.services.code_execution import CONTAINER_ID_PREFIX, gateway_container_value
from gateway.services.tools._declarations import Tool, extract_first_matching_tool, first_matching_tool
from gateway.services.tools._native import Dialect

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.core.config import GatewayConfig

# A header rather than a body field so the body stays the untouched payload a provider's own SDK
# sends.
CODE_EXECUTION_HEADER = "Otari-Code-Execution"


def _is_code_execution_tool_type(type_value: Any) -> bool:
    if not isinstance(type_value, str):
        return False
    return type_value == Tool.CODE_EXECUTION


_BARE_CODE_EXECUTION_TYPES = frozenset({"code_execution", "code_interpreter"})
_VERSIONED_CODE_EXECUTION_PREFIX = "code_execution_"
_OPENAI_CODE_INTERPRETER_TYPE = "code_interpreter"
# Gemini runs code natively on both Chat Completions and Messages. Vertex AI is left out because
# that provider also serves Claude and Mistral models.
_GOOGLE_PROVIDERS = frozenset({"gemini"})
_NATIVE_CODE_EXECUTION: dict[str, frozenset[tuple[str, Dialect]]] = {
    _VERSIONED_CODE_EXECUTION_PREFIX: frozenset(
        {("anthropic", Dialect.MESSAGES), *((provider, Dialect.MESSAGES) for provider in _GOOGLE_PROVIDERS)}
    ),
    _OPENAI_CODE_INTERPRETER_TYPE: frozenset({("openai", Dialect.RESPONSES)}),
    "code_execution": frozenset(
        (provider, dialect) for provider in _GOOGLE_PROVIDERS for dialect in (Dialect.CHAT, Dialect.MESSAGES)
    ),
}
_GEMINI_CODE_EXECUTION_KEY = "code_execution"


# Anthropic charges nothing for code execution in a request that carries web_search_20260209,
# web_fetch_20260209 or a later version (https://platform.claude.com/docs/en/about-claude/pricing).
_FREE_CODE_EXECUTION_WEB_TOOL = re.compile(r"web_(?:search|fetch)_(\d{8})")
_FREE_CODE_EXECUTION_SINCE = "20260209"


def anthropic_code_execution_is_free(tools: list[dict[str, Any]] | None) -> bool:
    """Whether the tools forwarded to Anthropic make the code it runs free of charge."""
    for entry in tools or []:
        type_value = entry.get("type") if isinstance(entry, dict) else None
        found = _FREE_CODE_EXECUTION_WEB_TOOL.fullmatch(type_value) if isinstance(type_value, str) else None
        if found is not None and found.group(1) >= _FREE_CODE_EXECUTION_SINCE:
            return True
    return False


def _is_provider_code_execution_tool_type(type_value: Any) -> bool:
    """Matched on the tool ``type`` alone, never on a caller's ``function`` named
    ``code_execution``, which is the caller's own tool.
    """
    if not isinstance(type_value, str):
        return False
    return type_value in _BARE_CODE_EXECUTION_TYPES or type_value.startswith(_VERSIONED_CODE_EXECUTION_PREFIX)


def _is_any_code_execution_tool_type(type_value: Any) -> bool:
    return _is_code_execution_tool_type(type_value) or _is_provider_code_execution_tool_type(type_value)


def declares_code_execution(tools: list[dict[str, Any]] | None) -> bool:
    return any(isinstance(entry, dict) and _is_any_code_execution_tool_type(entry.get("type")) for entry in tools or [])


def first_provider_code_execution_tool(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    return first_matching_tool(tools, _is_provider_code_execution_tool_type)


def native_code_execution_dialect(tool_entry: Mapping[str, Any] | None) -> Dialect | None:
    """``messages`` for Anthropic's dated keyword (``server_tool_use`` blocks); ``responses`` for
    ``code_interpreter`` (a ``code_interpreter_call`` item).
    """
    type_value = tool_entry.get("type") if tool_entry else None
    if not isinstance(type_value, str):
        return None
    if type_value.startswith(_VERSIONED_CODE_EXECUTION_PREFIX):
        return Dialect.MESSAGES
    if type_value == _OPENAI_CODE_INTERPRETER_TYPE:
        return Dialect.RESPONSES
    return None


def provider_runs_code_natively(
    tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
) -> bool:
    if provider is None or tool_entry is None:
        return False
    type_value = tool_entry.get("type")
    if not isinstance(type_value, str):
        return False
    key = _VERSIONED_CODE_EXECUTION_PREFIX if type_value.startswith(_VERSIONED_CODE_EXECUTION_PREFIX) else type_value
    return (provider.lower(), dialect) in _NATIVE_CODE_EXECUTION.get(key, frozenset())


def _is_gemini_code_execution_tool(entry: Any) -> bool:
    return isinstance(entry, dict) and set(entry) == {_GEMINI_CODE_EXECUTION_KEY}


def with_typed_code_execution_tool(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools or not any(_is_gemini_code_execution_tool(entry) for entry in tools):
        return tools
    return [{"type": "code_execution"} if _is_gemini_code_execution_tool(entry) else entry for entry in tools]


def with_native_code_execution_tool(
    tools: list[dict[str, Any]] | None, *, provider: str
) -> list[dict[str, Any]] | None:
    """Gemini rejects the ``type``-keyed spellings. Rewritten per attempt so a fallback to another
    provider still receives the keyword as the caller wrote it.
    """
    if not tools or provider.lower() not in _GOOGLE_PROVIDERS:
        return tools
    out: list[dict[str, Any]] = []
    declared = False
    for entry in tools:
        if isinstance(entry, dict) and (
            _is_provider_code_execution_tool_type(entry.get("type")) or _is_gemini_code_execution_tool(entry)
        ):
            if not declared:
                out.append({_GEMINI_CODE_EXECUTION_KEY: {}})
                declared = True
            continue
        out.append(entry)
    return out


def provider_attempt_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        provider, _ = AnyLLM.split_model_provider(str(kwargs.get("model") or ""))
    except Exception:  # noqa: BLE001 - an unknown selector is left for the provider call to refuse
        return kwargs
    tools = kwargs.get("tools")
    rewritten = with_native_code_execution_tool(tools, provider=str(getattr(provider, "value", provider)))
    return kwargs if rewritten is tools else {**kwargs, "tools": rewritten}


def parse_code_execution_header(value: str | None) -> CodeExecutor | None:
    if value is None or not value.strip():
        return None
    executor = CodeExecutor.parse(value)
    if executor is None:
        msg = f"{CODE_EXECUTION_HEADER} must be one of {', '.join(e.value for e in CodeExecutor)}"
        raise ValueError(msg)
    return executor


def resolve_code_executor_preference(
    *,
    requested: CodeExecutor | None,
    workspace: CodeExecutor | None,
    deployment: CodeExecutor,
) -> tuple[CodeExecutor, bool]:
    """A workspace pin wins over the request, and the request wins over the deployment default."""
    if workspace is not None:
        return workspace, requested is not None and requested != workspace
    return requested or deployment, False


def resolve_request_code_executor(
    *,
    requested: CodeExecutor | None,
    workspace: CodeExecutor | None,
    deployment: CodeExecutor,
    containers: tuple[object, ...],
    sandbox_configured: bool,
) -> tuple[CodeExecutor, bool]:
    """:func:`resolve_code_executor_preference`, with a sandbox ID this gateway minted pinning the code here.

    ``containers`` are the request's container values. An explicit header or a pin other than ``auto`` wins over them.
    """
    names_held_sandbox = any((gateway_container_value(raw) or "").startswith(CONTAINER_ID_PREFIX) for raw in containers)
    # Only with a sandbox, so a stale ID gets the container refusal rather than the executor one.
    if names_held_sandbox and sandbox_configured and requested in (None, CodeExecutor.AUTO):
        requested = CodeExecutor.OTARI
        if workspace is CodeExecutor.AUTO:
            workspace = None
    return resolve_code_executor_preference(requested=requested, workspace=workspace, deployment=deployment)


def decide_code_executor(
    preference: CodeExecutor,
    *,
    sandbox_configured: bool,
    native_available: bool,
) -> CodeExecutor:
    if preference is not CodeExecutor.AUTO:
        return preference
    if native_available or not sandbox_configured:
        return CodeExecutor.PROVIDER
    return CodeExecutor.OTARI


def extract_code_execution_tool(
    tools: list[dict[str, Any]] | None,
    *,
    intercept: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    predicate = _is_any_code_execution_tool_type if intercept else _is_code_execution_tool_type
    return extract_first_matching_tool(tools, predicate)


def code_execution_declaration_forms(config: GatewayConfig | None = None) -> list[str]:
    forms = [str(Tool.CODE_EXECUTION)]
    executor = config.effective_code_executor() if config is not None else CodeExecutor.AUTO
    if executor is not CodeExecutor.PROVIDER:
        forms += sorted(_BARE_CODE_EXECUTION_TYPES) + [f"{_VERSIONED_CODE_EXECUTION_PREFIX}<date>"]
    return forms
