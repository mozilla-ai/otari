from gateway.api.deps.remote import build_remote_session_service
from gateway.core.config import GatewayConfig
from gateway.core.feature import CoreFeature
from gateway.services.remote import run_remote_retention


async def _retention(config: GatewayConfig) -> None:
    await run_remote_retention(
        lambda uow: build_remote_session_service(uow, None), retention_days=config.remote_retention_days
    )


FEATURE = CoreFeature(
    name="remote",
    surface=None,
    enabled=lambda config: config.remote_enabled,
    routers=lambda config: (),
    worker=_retention,
)
