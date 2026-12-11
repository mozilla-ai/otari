"""Bounded normalized state and shared projection for native extractors."""

import json
from dataclasses import replace
from typing import Any, Literal

from gateway.services.traces._native_tool_types import NativeToolLimits, NativeToolObservation, is_gateway_minted
from gateway.types.traces import SPAN_CONTENT_MAX_LENGTH, is_identifier


def field(value: object, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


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
        self.rows[identity] = replace(
            self.rows[identity],
            outcome=outcome,
            error_code=code if isinstance(code, str) and is_identifier(code) else None,
        )

    def input(self, identity: object, value: object) -> None:
        if self.limits.keep_input and isinstance(identity, str) and identity in self.rows and isinstance(value, str):
            self.rows[identity] = replace(self.rows[identity], input=value[:SPAN_CONTENT_MAX_LENGTH])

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
            if size + len(part) + bool(parts) > SPAN_CONTENT_MAX_LENGTH:
                break
            parts.append(part)
            size += len(part) + 1
        self.rows[identity] = replace(self.rows[identity], output="[" + ",".join(parts) + "]")

    def finalize(self) -> tuple[NativeToolObservation, ...]:
        observations = tuple(self.rows.values())
        self.rows.clear()
        return observations
