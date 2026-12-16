from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum, auto
from typing import Any


class Tool(StrEnum):
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[Any]) -> str:
        return f"otari_{name.lower()}"

    CODE_EXECUTION = auto()
    WEB_FETCH = auto()
    WEB_SEARCH = auto()


def is_caller_function_tool(entry: Any) -> bool:
    """Chat and Responses spell it ``type: function``; Anthropic's is flat with an ``input_schema``
    and no ``type`` (or ``custom``). Anything else is a keyword.
    """
    if not isinstance(entry, dict):
        return False
    kind = entry.get("type")
    if kind == "function":
        return True
    return kind in (None, "custom") and isinstance(entry.get("input_schema"), dict)


def first_matching_tool(tools: list[dict[str, Any]] | None, predicate: Callable[[Any], bool]) -> dict[str, Any] | None:
    for entry in tools or []:
        if isinstance(entry, dict) and predicate(entry.get("type")):
            return entry
    return None


def extract_first_matching_tool(
    tools: list[dict[str, Any]] | None,
    predicate: Callable[[Any], bool],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    if not tools:
        return None, tools
    entry: dict[str, Any] | None = None
    remaining: list[dict[str, Any]] = []
    for t in tools:
        if entry is None and isinstance(t, dict) and predicate(t.get("type")):
            entry = t
        else:
            remaining.append(t)
    return entry, (remaining or None)
