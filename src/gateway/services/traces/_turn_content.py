import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gateway.log_config import logger
from gateway.services.traces._turns import TurnFacts

_TEXT_PARTS = frozenset({"text", "input_text", "output_text"})


@dataclass(frozen=True)
class ToolContent:
    arguments: str | None
    result: str | None


@dataclass(frozen=True)
class TurnContent:
    prompt: str | None = None
    calls: Mapping[tuple[str, int], ToolContent] = field(default_factory=dict)


def text_of(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, Mapping):
        text = value.get("text")
        return text if isinstance(text, str) and value.get("type", "text") in _TEXT_PARTS and text else None
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        parts = [part for item in value if (part := text_of(item)) is not None]
        return "\n\n".join(parts) or None
    return None


def arguments_of(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return None


def read_turn_content(turn: TurnFacts, *, tool_output: bool) -> TurnContent | None:
    try:
        return TurnContent(
            prompt=text_of(turn.prompt) if turn.opens_turn else None,
            calls={
                (call.call_id, call.position): ToolContent(
                    arguments=arguments_of(call.arguments), result=text_of(call.result) if tool_output else None
                )
                for call in turn.answered
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Request content not read (%s)", type(exc).__name__)
        return None
