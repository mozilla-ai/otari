from fastapi import APIRouter, Depends, status

from gateway.api.deps import CurrentIdentity, OIDCConnectionServiceDep, verify_master_key
from gateway.api.routes import auth_sso
from gateway.core.feature import CoreFeature
from gateway.core.surface import Surface
from gateway.schemas.identity import (
    OIDCConnectionEnabledRequest,
    OIDCConnectionRequest,
    OrganizationSsoEnforcementRequest,
    OrganizationSsoPreflightPublic,
    OrganizationSsoPublic,
)

router = APIRouter(
    prefix="/organizations/me/sso",
    tags=["organization-sso"],
    dependencies=[Depends(verify_master_key)],
)


@router.get("")
async def get_organization_sso(
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationSsoPublic:
    """Read the caller's organization's own sign-in connection. Owners and admins only.

    ``connection`` is null until the organization saves one.
    """
    return await connections.settings_for_user(user=identity)


@router.put("")
async def put_organization_sso(
    request: OIDCConnectionRequest,
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationSsoPublic:
    """Discover the submitted issuer and save the caller's organization's own sign-in connection.

    Owners and admins only. Replaces any existing connection. The client secret is
    encrypted at rest and never served back.
    """
    return await connections.save_for_user(user=identity, request=request)


@router.patch("")
async def patch_organization_sso(
    request: OIDCConnectionEnabledRequest,
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationSsoPublic:
    """Pause or resume sign-in through the caller's organization's own connection. Owners and admins only.

    Writes the one field, so the issuer is neither re-read nor re-submitted and the stored client
    secret stands. Refused with 404 when the organization has not saved a connection yet, and with
    409 when pausing a connection the organization still requires sign-in through: stop requiring
    it first.
    """
    return await connections.set_enabled_for_user(user=identity, enabled=request.enabled)


@router.post("/test")
async def test_organization_sso(
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationSsoPublic:
    """Re-discover the caller's organization's own issuer and store the result. Owners and admins only.

    Refused with 404 when the organization has not saved a connection yet.
    """
    return await connections.test_for_user(user=identity)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_organization_sso(
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> None:
    """Remove the caller's organization's own sign-in connection. Owners and admins only.

    Refused with 404 when the organization has not saved a connection yet, and with 400 while
    the organization still requires sign-in through it: turn that requirement off first.
    """
    await connections.delete_for_user(user=identity)


@router.get("/preflight")
async def get_organization_sso_preflight(
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationSsoPreflightPublic:
    """Report who requiring sign-in through the caller's organization's own connection would affect.

    Owners and admins only. Refused with 404 when the organization has not configured a connection yet.
    """
    return await connections.preflight_sso_enforcement_for_user(user=identity)


@router.put("/enforcement", status_code=status.HTTP_204_NO_CONTENT)
async def put_organization_sso_enforcement(
    request: OrganizationSsoEnforcementRequest,
    identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> None:
    """Require, or stop requiring, sign-in through the caller's organization's own connection. Owners and admins only.

    Requiring sign-in is refused with 404 when the organization has not configured a connection, with
    409 while the connection is paused, and with 400 before anybody has signed in through it (unless
    sign-in is already required), when no owner is named to keep another way in and that exception is
    not waived, or when the named account is not one of the organization's active owners or has no way
    to sign in without the connection. Turning enforcement off asks only that a named account exists.
    """
    await connections.set_sso_enforcement_for_user(
        user=identity,
        required=request.required,
        break_glass_user_id=request.break_glass_user_id,
        break_glass_waived=request.break_glass_waived,
    )


FEATURE = CoreFeature(
    name="organization_sso",
    surface=Surface("organization_sso"),
    enabled=lambda config: config.organization_oidc_enabled,
    routers=lambda config: (auth_sso.router, router),
)
