from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface

if TYPE_CHECKING:
    from gateway.container import Container

Worker = Callable[[GatewayConfig, "Container"], Coroutine[Any, Any, None]]


@dataclass(frozen=True)
class CoreFeature:
    """``enabled`` must read only settings the dashboard cannot change, since a dashboard switch
    never takes effect, even after a restart.
    """

    name: str
    surface: Surface | None
    enabled: Callable[[GatewayConfig], bool]
    routers: Callable[[GatewayConfig], tuple[APIRouter, ...]]
    worker: Worker | None = None
