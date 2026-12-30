"""Anchored by a ``runtime_settings`` row, not the default organization's slug, since an operator
may rename or delete that organization.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError, TenancyNotFoundError
from gateway.exceptions.organizations_exceptions import ForeignTenancyError
from gateway.log_config import logger
from gateway.models.platform import BOOTSTRAP_IDENTITY_KEY, RuntimeSetting
from gateway.models.tenancy import (
    MEMBERSHIP_GRANTED_BY_PROVISIONING,
    Organization,
    User,
)
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.users_repository import get_or_create_attribution_user
from gateway.services.organizations import MembershipListener

DEFAULT_ORGANIZATION_NAME = "Default organization"
DEFAULT_ORGANIZATION_SLUG = "default"
DEFAULT_WORKSPACE_NAME = "Default workspace"
OPERATOR_FULL_NAME = "Operator"

_FOREIGN_ORGANIZATIONS_NAMED = 5


class BootstrapIdentityUnavailableError(TenancyError):
    def __init__(self) -> None:
        super().__init__("Could not resolve the operator identity; retry the request")


async def ensure_bootstrap_identity(
    db: AsyncSession,
    *,
    uow: UnitOfWork,
    membership_listener: MembershipListener,
) -> User:
    existing = await load_bootstrap_identity(db)
    if existing is not None:
        return existing

    await _refuse_to_shadow_existing_tenancy(db)

    try:
        return await _provision(
            db,
            uow=uow,
            membership_listener=membership_listener,
        )
    except IntegrityError:
        # Two first requests raced: the loser re-reads the winner's work, since the slug and the
        # marker are both unique.
        logger.info("Concurrent first-boot tenancy provisioning; using the identity that won")
        resolved = await load_bootstrap_identity(db)
        if resolved is None:
            raise BootstrapIdentityUnavailableError from None
        return resolved


async def _refuse_to_shadow_existing_tenancy(db: AsyncSession) -> None:
    """Provisioning adopts only an organization with slug ``default``, so an imported tenancy would
    be unreachable; this fails loudly.
    """
    unadoptable = list(
        (
            await db.execute(
                select(Organization)
                .where(col(Organization.slug) != DEFAULT_ORGANIZATION_SLUG)
                .order_by(col(Organization.created_at), col(Organization.id))
                .limit(_FOREIGN_ORGANIZATIONS_NAMED + 1)
            )
        )
        .scalars()
        .all()
    )
    if not unadoptable:
        return

    named = sorted(f"{one.name!r} ({one.slug})" for one in unadoptable[:_FOREIGN_ORGANIZATIONS_NAMED])
    if len(unadoptable) > _FOREIGN_ORGANIZATIONS_NAMED:
        named.append("and others")
    names = ", ".join(named)
    raise ForeignTenancyError(
        f"This database already holds organizations this gateway did not provision: {names}. "
        f"Provisioning beside them would make them unreachable, because every route is scoped to "
        f"the organization the operator identity is pointed at. Point the {BOOTSTRAP_IDENTITY_KEY} "
        f"marker at an identity in the organization you mean to serve, and point that identity's "
        f"active_organization_id at it (both are needed; see docs/access-control.md), or start "
        f"from an empty database."
    )


async def load_bootstrap_identity(db: AsyncSession) -> User | None:
    """Public because the sign-in policy asks what this identity holds without provisioning; an
    unresolved marker reads as no identity yet.
    """
    # Past the session's identity map: a guard must see a handover committed after this session last
    # read the rows, which ``db.get`` would miss.
    marker = (
        await db.execute(
            select(RuntimeSetting)
            .where(col(RuntimeSetting.key) == BOOTSTRAP_IDENTITY_KEY)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()
    if marker is None:
        return None
    try:
        user_id = uuid.UUID(marker.value)
    except ValueError:
        logger.warning(
            "Ignoring an unreadable %s marker; treating this deployment as unprovisioned",
            BOOTSTRAP_IDENTITY_KEY,
        )
        return None
    return await UserRepository(db).get_fresh(user_id)


async def password_claims_deployment(db: AsyncSession, identity: User) -> bool:
    if identity.hashed_password is not None:
        return False
    operator = await load_bootstrap_identity(db)
    return operator is not None and operator.id == identity.id


async def _provision(
    db: AsyncSession,
    *,
    uow: UnitOfWork,
    membership_listener: MembershipListener,
) -> User:
    async with uow:
        organizations = OrganizationRepository(db)
        organization = await organizations.get_by_slug(DEFAULT_ORGANIZATION_SLUG)
        if organization is None:
            organization = await organizations.create_organization(
                name=DEFAULT_ORGANIZATION_NAME,
                slug=DEFAULT_ORGANIZATION_SLUG,
                created_by_user_id=None,
            )

        # The default organization usually exists already, so no unique key separates two first
        # requests: the lock does, and the second finds the first one's marker.
        await organizations.lock_settings(organization.id)
        winner = await load_bootstrap_identity(db)
        if winner is not None:
            return winner

        operator = await UserRepository(db).create_local_identity(
            full_name=OPERATOR_FULL_NAME,
            active_organization_id=organization.id,
            is_superuser=True,
        )
        await organizations.update_organization(organization, {"created_by_user_id": operator.id})
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id,
            user_id=operator.id,
            role="owner",
            granted_through=MEMBERSHIP_GRANTED_BY_PROVISIONING,
        )
        # Aliased by name because this identity deliberately has no address.
        await get_or_create_attribution_user(db, user_id=str(operator.id), alias=OPERATOR_FULL_NAME)

        workspaces = WorkspaceRepository(db)
        workspace = await workspaces.get_by_organization_and_name(organization.id, DEFAULT_WORKSPACE_NAME)
        if workspace is None:
            workspace = await workspaces.create_workspace(
                name=DEFAULT_WORKSPACE_NAME,
                organization_id=organization.id,
                created_by_user_id=operator.id,
            )
        # Serialized against ``create_default`` via the lock ``WorkspaceService.add_member`` takes,
        # or both could read first and leave no ceiling.
        await workspaces.lock(workspace.id)
        member = await WorkspaceMemberRepository(db).create(
            workspace_id=workspace.id,
            user_id=operator.id,
            role="owner",
        )
        # A no-op on a genuine first boot. Flush-only, so it lands in the commit below and a lost
        # race rolls it back.
        try:
            await membership_listener.member_joined(member)
        except TenancyNotFoundError as exc:
            # Logged and skipped rather than raised: raising would leave the marker unwritten, so
            # every later request would re-enter this function and fail identically.
            logger.warning("Skipping budget-default materialization for the operator identity: %s", exc)

        # Upsert, not insert: a marker that no longer resolves would otherwise raise on the
        # duplicate primary key and 500 every later request.
        marker = await db.get(RuntimeSetting, BOOTSTRAP_IDENTITY_KEY)
        if marker is None:
            db.add(RuntimeSetting(key=BOOTSTRAP_IDENTITY_KEY, value=str(operator.id)))
        else:
            marker.value = str(operator.id)
    await db.refresh(operator)
    logger.info("Provisioned the default organization and operator identity on first boot")
    return operator


__all__ = [
    "BOOTSTRAP_IDENTITY_KEY",
    "DEFAULT_ORGANIZATION_NAME",
    "DEFAULT_ORGANIZATION_SLUG",
    "DEFAULT_WORKSPACE_NAME",
    "BootstrapIdentityUnavailableError",
    "ensure_bootstrap_identity",
    "load_bootstrap_identity",
    "password_claims_deployment",
]
