"""The sign-in address is not editable here because changing it is a credential change that needs a
verification flow.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import CurrentIdentity, get_config, get_db, verify_master_key
from gateway.api.routes._public_auth import client_origin
from gateway.core.config import GatewayConfig
from gateway.models.tenancy import MAX_FULL_NAME_LENGTH, CallerIdentityPublic
from gateway.schemas.identity import UpdateAvatarRequest, UpdateIpConsentRequest
from gateway.services.tenancy import describe_caller, update_avatar_face, update_full_name, update_ip_consent

router = APIRouter(
    prefix="/auth/profile",
    tags=["auth"],
    dependencies=[Depends(verify_master_key)],
)


class UpdateProfileRequest(BaseModel):
    """The caller's own display name, or ``null`` to go back to having none."""

    model_config = {"json_schema_extra": {"example": {"full_name": "Ada Lovelace"}}}

    # Bounded at the column width, which a longer value would be truncated to or refused by
    # depending on the engine.
    full_name: str | None = Field(
        max_length=MAX_FULL_NAME_LENGTH,
        description=(
            "The name to be known by on this deployment, or null to have none. Whitespace is "
            "collapsed, and a value with nothing else in it is stored as null, which leaves "
            "every surface naming this identity by its address again."
        ),
    )


@router.get("")
async def get_own_profile(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> CallerIdentityPublic:
    """Report who the caller is, whether or not they belong to an organization.

    The same shape ``GET /api/v1/organizations/me`` carries as ``caller``, for
    an identity that context cannot describe because it has no active
    membership.
    """
    return await describe_caller(db, identity)


@router.patch("")
async def update_own_profile(
    body: UpdateProfileRequest,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> CallerIdentityPublic:
    """Change the name the caller is known by on this deployment.

    Always the caller's own identity. The same shape
    ``GET /api/v1/organizations/me`` carries as ``caller`` comes back, so a
    client can seat the answer where it read the old value rather than refetch
    the whole membership context.
    """
    updated = await update_full_name(db, identity, full_name=body.full_name)
    return await describe_caller(db, updated)


@router.put("/avatar")
async def update_own_avatar(
    body: UpdateAvatarRequest,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> CallerIdentityPublic:
    """Change the avatar the caller is drawn with, everywhere their organization lists them.

    Always the caller's own identity, and the same answer as ``PATCH``, for the
    same reason.
    """
    updated = await update_avatar_face(db, identity, face=body.face)
    return await describe_caller(db, updated)


@router.put("/ip-consent")
async def update_own_ip_consent(
    body: UpdateIpConsentRequest,
    request: Request,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> CallerIdentityPublic:
    """Give or withdraw the caller's consent to the deployment storing their IP address.

    A provider listed in ``ip_consent_providers`` serves the caller's own keys
    and sessions only while they hold this consent. Always the caller's own
    identity, and the same answer as ``PATCH``.
    """
    updated = await update_ip_consent(db, identity, consent=body.consent, origin=client_origin(request, config))
    return await describe_caller(db, updated)


__all__ = ["router"]
