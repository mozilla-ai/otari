from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.container import Container
from gateway.core.config import GatewayConfig
from gateway.core.database import get_db
from gateway.core.feature import CoreFeature
from gateway.core.unit_of_work import UnitOfWork
from gateway.services.log_writer import LogWriter
from gateway.services.routing import clear_router_backend_cache

# Legacy fallback for callers that set config directly; config lives on app.state.config.
_config: GatewayConfig | None = None


def set_config(config: GatewayConfig) -> None:
    global _config  # noqa: PLW0603
    _config = config


async def get_config(request: Request) -> GatewayConfig:
    config: GatewayConfig | None = getattr(request.app.state, "config", None)
    if config is None:
        config = _config
    if config is None:
        msg = "Config not initialized"
        raise RuntimeError(msg)
    return config


def reset_config() -> None:
    global _config  # noqa: PLW0603
    _config = None
    # Router backends are cached per config signature with a per-process decision cache, so a test
    # that swaps config must not inherit stickiness or smart-routing session memory.
    clear_router_backend_cache()


def get_enabled_features(request: Request) -> tuple[CoreFeature, ...]:
    enabled: tuple[CoreFeature, ...] | None = getattr(request.app.state, "enabled_features", None)
    if enabled is None:
        msg = "Enabled features not initialized"
        raise RuntimeError(msg)
    return enabled


def get_container(request: Request) -> Container:
    container: Container | None = getattr(request.app.state, "container", None)
    if container is None:
        msg = "Composition root not initialized"
        raise RuntimeError(msg)
    return container


ContainerDep = Annotated[Container, Depends(get_container)]
# FastAPI caches a dependency per callable, so a port resolved on this shares the route's session
# and its writes land in the settling commit.
PortSessionDep = Annotated[AsyncSession, Depends(get_db)]


def get_unit_of_work(db: Annotated[AsyncSession, Depends(get_db)]) -> UnitOfWork:
    """The rest of the request writes to this same session: a block's commit also stores what was
    staged outside a block, and its rollback discards it.
    """
    return UnitOfWork(db)


UnitOfWorkDep = Annotated[UnitOfWork, Depends(get_unit_of_work)]


async def get_log_writer(request: Request) -> LogWriter:
    writer: LogWriter = request.app.state.log_writer
    return writer
