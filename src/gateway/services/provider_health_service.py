"""checked_at is when the gateway last produced the verdict (from the discovery cache), not when the
dashboard asked.
"""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.services.model_discovery_service import (
    DiscoveryDial,
    HostedDiscovery,
    discover_provider_models,
    discovery_sources,
    get_model_cache,
)

# clear() detaches in-flight discovery, so a burst of forced refreshes within this window would
# defeat single-flight coalescing.
_REFRESH_DEBOUNCE_SECONDS = 5.0


@dataclass
class ProviderHealth:
    """One provider instance's reachability, from the model-discovery test path."""

    instance: str
    ok: bool
    model_count: int
    error: str | None = None
    checked_at: datetime | None = None
    # True when the backend has no model-listing endpoint: a warning, not unreachable, since it may
    # still serve requests.
    discovery_unsupported: bool = False


def _refresh_should_redial(instance: str) -> bool:
    checked_at = get_model_cache().checked_at(instance)
    if checked_at is None:
        return True
    return datetime.now(UTC) - checked_at >= timedelta(seconds=_REFRESH_DEBOUNCE_SECONDS)


async def check_provider_health(
    config: GatewayConfig,
    instance: str,
    *,
    refresh: bool = False,
    serve_stale: bool = False,
    dial: DiscoveryDial | None = None,
) -> ProviderHealth:
    """serve_stale is ignored under refresh; the polled monitor must not pay the timeout for an
    unreachable provider since the refresher owns dialing.
    """
    if refresh and _refresh_should_redial(instance):
        get_model_cache().clear(instance)
    discovery = await discover_provider_models(config, instance, serve_stale=serve_stale and not refresh, dial=dial)
    return ProviderHealth(
        instance=instance,
        ok=discovery.error is None,
        model_count=len(discovery.models),
        error=discovery.error,
        checked_at=get_model_cache().checked_at(instance),
        discovery_unsupported=discovery.discovery_unsupported,
    )


async def check_all_provider_health(
    config: GatewayConfig,
    *,
    hosted: HostedDiscovery | None,
    refresh: bool = False,
    serve_stale: bool = False,
) -> list[ProviderHealth]:
    """A hosted provider is reported under its own name unless a configured instance shadows it, as
    at dispatch.
    """
    dials = await discovery_sources(config, hosted)
    instances = list(dials)
    results = await asyncio.gather(
        *(
            check_provider_health(config, name, refresh=refresh, serve_stale=serve_stale, dial=dial)
            for name, dial in dials.items()
        ),
        return_exceptions=True,
    )
    health: list[ProviderHealth] = []
    for name, result in zip(instances, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result  # real cancellation still bubbles
            logger.warning("Provider health check raised for '%s': %s", name, type(result).__name__)
            health.append(
                ProviderHealth(
                    instance=name,
                    ok=False,
                    model_count=0,
                    error="Health check failed unexpectedly.",
                    checked_at=get_model_cache().checked_at(name),
                )
            )
        else:
            health.append(result)
    return health
