from __future__ import annotations

from typing import Any

from gateway.core.env import otari_env
from gateway.services.mcp_loop import PURPOSE_HINT_HEADER


def openai_to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Entries that are not OpenAI function tools pass through unchanged so mixed lists do not
    break.
    """
    out: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            converted: dict[str, Any] = {"name": fn.get("name", "")}
            if "description" in fn:
                converted["description"] = fn["description"]
            if "parameters" in fn:
                converted["input_schema"] = fn["parameters"]
            else:
                # Anthropic requires input_schema even when no parameters.
                converted["input_schema"] = {"type": "object", "properties": {}}
            out.append(converted)
        else:
            out.append(tool)
    return out


def _resolve_header(header: str | None) -> str:
    return header or otari_env("TOOLS_HEADER") or PURPOSE_HINT_HEADER


def _build_hint_block(hints: list[tuple[str, str]], header: str | None) -> str:
    lines = [_resolve_header(header)]
    for name, hint in hints:
        lines.append(f"- {name}: {hint}")
    return "\n".join(lines)


def inject_purpose_hints_anthropic(
    call_kwargs: dict[str, Any],
    hints: list[tuple[str, str]],
    *,
    header: str | None = None,
) -> dict[str, Any]:
    """system may be a string or a list of content blocks (cache_control); the hint is prepended in
    both cases.
    """
    if not hints:
        return call_kwargs

    block = _build_hint_block(hints, header)
    existing = call_kwargs.get("system")

    if existing is None:
        call_kwargs["system"] = block
    elif isinstance(existing, str):
        call_kwargs["system"] = f"{block}\n\n{existing}" if existing else block
    elif isinstance(existing, list):
        call_kwargs["system"] = [{"type": "text", "text": block}, *existing]
    else:
        call_kwargs["system"] = block
    return call_kwargs


def openai_to_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            converted: dict[str, Any] = {"type": "function", "name": fn.get("name", "")}
            if "description" in fn:
                converted["description"] = fn["description"]
            if "parameters" in fn:
                converted["parameters"] = fn["parameters"]
            out.append(converted)
        else:
            out.append(tool)
    return out


def inject_purpose_hints_responses(
    call_kwargs: dict[str, Any],
    hints: list[tuple[str, str]],
    *,
    header: str | None = None,
) -> dict[str, Any]:
    """The Responses instructions field is a plain string with no content-block form."""
    if not hints:
        return call_kwargs

    block = _build_hint_block(hints, header)
    existing = call_kwargs.get("instructions")

    if not existing:
        call_kwargs["instructions"] = block
    elif isinstance(existing, str):
        call_kwargs["instructions"] = f"{block}\n\n{existing}"
    else:
        # Defensive: Responses types instructions as str | None; if the SDK widens it, fall back to
        # string replacement rather than drop the hints.
        call_kwargs["instructions"] = block
    return call_kwargs
