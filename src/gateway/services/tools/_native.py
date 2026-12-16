from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend


class Dialect(StrEnum):
    CHAT = "chat"
    MESSAGES = "messages"
    RESPONSES = "responses"


class Refusal(StrEnum):
    CALL_LIMIT = "call_limit"
    INVALID_INPUT = "invalid_input"


# Anthropic issues ``srvtoolu_``-prefixed IDs of its own, so a reserved prefix tells an echoed
# transcript apart from one describing a call the provider really ran.
SERVER_TOOL_USE_ID_PREFIX = "otari_srvtoolu_"


@dataclass(frozen=True)
class NativeCall:
    """``token`` is minted once per call: a rendering that announces a call both when it starts and
    when it ends builds the ID of both from it, so a caller can match the two.
    """

    name: str
    id: str
    arguments: Mapping[str, Any]
    failed: bool = False
    raised: bool = False
    token: str = field(default_factory=lambda: uuid.uuid4().hex, compare=False)


class NativeRendering(Protocol):
    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool: ...

    def started(self, call: NativeCall) -> list[Any]: ...

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]: ...

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]: ...
