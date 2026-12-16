"""Bounded normalized state and shared projection for native extractors."""

import json
from dataclasses import replace
from typing import Any, Literal

from gateway.services.traces._native_tool_types import NativeToolLimits, NativeToolObservation, is_gateway_minted
from gateway.types.traces import SPAN_CONTENT_MAX_LENGTH, is_identifier


def field(value: object, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _shorter(text: str, excess: int) -> str:
    """``text`` cut by ``excess`` characters, or by half where that would leave nothing.

    The excess is measured in encoded characters, and an escaped character
    encodes to more than one, so cutting it from the raw value can overshoot.
    Halving instead keeps a prefix, and the caller measures again.
    """
    return text[:-excess] if len(text) > excess else text[: len(text) // 2]


def _project(value: object, fields: tuple[str, ...]) -> dict[str, Any]:
    """``value``'s string, integer, boolean, and string-list ``fields``, each within the content limit."""
    projected: dict[str, Any] = {}
    for key in fields:
        item = field(value, key)
        if isinstance(item, str):
            projected[key] = item[:SPAN_CONTENT_MAX_LENGTH]
        elif isinstance(item, int):
            projected[key] = item
        elif isinstance(item, list):
            strings: list[str] = []
            remaining = SPAN_CONTENT_MAX_LENGTH
            for part in item:
                if remaining <= 0:
                    break
                if isinstance(part, str):
                    text = part[:remaining]
                    strings.append(text)
                    remaining -= len(text) + 3
            if strings:
                projected[key] = strings
    return projected


def _encode_within_limit(projected: dict[str, Any]) -> str | None:
    """Encode arguments as JSON that fits the content limit, trimming trailing values rather than the encoding.

    Clipping the encoded string would cut its closing quotes and brackets, so
    the last value is shortened and the arguments encoded again until they fit.
    """
    while projected.keys() - {"type"}:
        encoded = json.dumps(projected, ensure_ascii=False)
        excess = len(encoded) - SPAN_CONTENT_MAX_LENGTH
        if excess <= 0:
            return encoded
        key = next(name for name in reversed(projected) if name != "type")
        value = projected[key]
        if not isinstance(value, str | list):
            del projected[key]
        elif isinstance(value, list):
            if len(value) > 1 and len(value[-1]) <= excess:
                value.pop()
            else:
                value[-1] = _shorter(value[-1], excess)
                if not value[-1]:
                    value.pop()
                    if not value:
                        del projected[key]
        else:
            projected[key] = _shorter(value, excess)
            if not projected[key]:
                del projected[key]
    return None


class NativeToolState:
    """Keep projected invocation state, never provider payloads."""

    def __init__(self, provider: str, limits: NativeToolLimits) -> None:
        self.provider = provider
        self.limits = limits
        self.capacity = limits.capacity
        self.rows: dict[str, NativeToolObservation] = {}

    def invoke(self, identity: object, name: str = "web_search", *, new: bool = True) -> str | None:
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 512 or is_gateway_minted(identity):
            return None
        if identity not in self.rows:
            if self.limits.known is not None and self.limits.known(identity):
                return None
            if not new:
                return None
            if len(self.rows) >= self.capacity:
                if self.limits.on_drop is not None:
                    self.limits.on_drop(1)
                return None
            self.rows[identity] = NativeToolObservation(identity, self.provider, name, len(self.rows))
        return identity

    def conclude(self, identity: object, outcome: Literal["ok", "error", "unknown"], code: object = None) -> None:
        if not isinstance(identity, str) or identity not in self.rows:
            return
        previous = self.rows[identity]
        error_code = (
            code
            if isinstance(code, str) and is_identifier(code)
            else (previous.error_code if previous.outcome == outcome else None)
        )
        self.rows[identity] = replace(previous, outcome=outcome, error_code=error_code)

    def input(self, identity: object, value: object) -> None:
        if self.limits.keep_input and isinstance(identity, str) and identity in self.rows and isinstance(value, str):
            self.rows[identity] = replace(self.rows[identity], input=value[:SPAN_CONTENT_MAX_LENGTH])

    def arguments(self, identity: object, value: object, fields: tuple[str, ...]) -> None:
        if not self.limits.keep_input or not isinstance(identity, str) or identity not in self.rows:
            return
        encoded = _encode_within_limit(_project(value, fields))
        if encoded is not None:
            self.input(identity, encoded)

    def record(self, identity: object, value: object, fields: tuple[str, ...]) -> None:
        """Keep one result as a JSON object whose trailing fields are cut to fit, so a long one is never dropped."""
        if not self.limits.keep_output or not isinstance(identity, str) or identity not in self.rows:
            return
        encoded = _encode_within_limit(_project(value, fields))
        if encoded is not None:
            self.rows[identity] = replace(self.rows[identity], output=encoded)

    def output(self, identity: object, records: list[object], fields: tuple[str, ...]) -> None:
        if not self.limits.keep_output or not isinstance(identity, str) or identity not in self.rows:
            return
        parts: list[str] = []
        size = 2
        for record in records:
            projected = {
                key: value[:SPAN_CONTENT_MAX_LENGTH] for key in fields if isinstance(value := field(record, key), str)
            }
            if not projected:
                continue
            part = json.dumps(projected, ensure_ascii=False)
            grown = size + bool(parts) + len(part)
            if grown > SPAN_CONTENT_MAX_LENGTH:
                # A hit too large for the room left does not hide a later one that fits.
                continue
            parts.append(part)
            size = grown
        if records and not parts:
            # "[]" would read as a search that found nothing.
            return
        self.rows[identity] = replace(self.rows[identity], output="[" + ",".join(parts) + "]")

    def finalize(self) -> tuple[NativeToolObservation, ...]:
        observations = tuple(self.rows.values())
        self.rows.clear()
        return observations
