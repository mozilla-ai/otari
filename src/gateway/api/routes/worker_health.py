import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from gateway.api.routes import health


async def _require_ingestion(request: Request) -> None:
    """Restarting is the only cure, since nothing starts the loops again, so liveness fails with it too."""
    running: list[asyncio.Task[None]] = request.app.state.app_worker_tasks
    if not running or any(task.done() for task in running):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail={"status": "unhealthy", "ingestion": "stopped"})


# The paths and answers of an API instance's probes, for the image's own health check and an operator's.
router = APIRouter(prefix="/health", dependencies=[Depends(_require_ingestion)])
router.get("")(health.health_check)
router.get("/liveness")(health.health_liveness)


@router.get("/readiness")
async def worker_readiness(ready: Annotated[dict[str, Any], Depends(health.health_readiness)]) -> dict[str, Any]:
    return {**ready, "ingestion": "running"}
