from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from gateway.core.config import GatewayConfig
from gateway.services.tools._native import Dialect, NativeRendering
from gateway.types.key_scope import KeyScope


class NativeCheck(Protocol):
    """``model`` is the candidate's model, for a provider that runs a tool with some of its models
    only; ``None`` reads as a model that does not.
    """

    def __call__(
        self, tool_entry: dict[str, Any] | None, *, provider: str | None, dialect: Dialect, model: str | None = None
    ) -> bool: ...


@dataclass(frozen=True)
class BuiltinTool:
    """``name`` is also the name a call is metered and priced under, so renaming a tool orphans its
    pricing and usage history.
    """

    name: str
    configured: Callable[[GatewayConfig], bool]
    declares: Callable[[list[dict[str, Any]] | None], bool] = field(compare=False)
    key_scope: KeyScope
    runs_natively: NativeCheck = field(compare=False)
    native: Mapping[Dialect, NativeRendering] = field(default=MappingProxyType({}), compare=False)
