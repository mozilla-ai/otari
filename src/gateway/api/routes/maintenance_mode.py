from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import get_db, require_deployment_operator
from gateway.api.routes._helpers import database_error
from gateway.core.database import DATABASE_ERRORS
from gateway.log_config import logger
from gateway.services.maintenance_mode_service import is_maintenance_mode, stage_maintenance_mode

router = APIRouter(
    prefix="/settings/maintenance-mode",
    tags=["settings"],
    dependencies=[Depends(require_deployment_operator)],
)


class MaintenanceMode(BaseModel):
    """Whether this deployment is currently refusing new dashboard sign-ins."""

    enabled: bool = Field(
        description=(
            "When true, POST /api/v1/auth/session refuses every credential with 503 so nobody starts "
            "a new dashboard session during a redeploy. Sessions already issued keep working, and "
            "the management API and the data plane are unaffected: a caller presenting the master "
            "key or an API key through the header is never frozen out."
        )
    )


class UpdateMaintenanceModeRequest(BaseModel):
    """Turn the sign-in freeze on or off."""

    enabled: bool = Field(description="True to freeze new dashboard sign-ins, false to allow them again.")


@router.get("")
async def get_maintenance_mode(db: Annotated[AsyncSession, Depends(get_db)]) -> MaintenanceMode:
    """Report whether new dashboard sign-ins are frozen."""
    return MaintenanceMode(enabled=await is_maintenance_mode(db))


@router.patch("")
async def update_maintenance_mode(
    request: UpdateMaintenanceModeRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MaintenanceMode:
    """Freeze or unfreeze dashboard sign-ins, for this and every other replica.

    The new state is persisted and nothing is applied to the running worker,
    because every reader goes back to the stored row. That is what makes one
    call enough for a deployment running more than one of them.
    """
    try:
        await stage_maintenance_mode(db, enabled=request.enabled)
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("persist the maintenance-mode flag", exc) from None
    logger.info("Dashboard sign-in freeze set to %s", request.enabled)
    return MaintenanceMode(enabled=request.enabled)
