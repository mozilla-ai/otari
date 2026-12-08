"""The Prometheus scrape endpoint, mounted at the origin's root where scrapers look for it.

Mounted only with ``enable_metrics``. Where ``metrics_require_api_key`` is set it
takes the master key or an API key holding ``metrics:read``; otherwise it answers
anyone, since a scraper that predates the setting sends no credential. Left out
of the document: it serves the exposition format, not the API.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from gateway.api.deps import PortSessionDep, get_config, verify_api_key_or_master_key
from gateway.api.key_scopes import key_scope
from gateway.core.config import GatewayConfig
from gateway.metrics import metrics_endpoint
from gateway.types.key_scope import KeyScope

router = APIRouter(tags=["metrics"], include_in_schema=False)


async def _admit_scraper(
    request: Request, db: PortSessionDep, config: Annotated[GatewayConfig, Depends(get_config)]
) -> None:
    """Refuse a caller that may not read the deployment's metrics, where the deployment asks for a credential."""
    if config.metrics_require_api_key:
        await verify_api_key_or_master_key(request, db, config)


@router.get("/metrics", openapi_extra=key_scope(KeyScope.METRICS_READ), dependencies=[Depends(_admit_scraper)])
async def metrics(request: Request) -> Response:
    """Serve the process's Prometheus metrics."""
    return await metrics_endpoint(request)
