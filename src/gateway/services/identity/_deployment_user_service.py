"""Neither flag may be turned off on the bootstrap operator: master-key sign-in mints a session for
it, and a deactivated identity's session is refused.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from typing import TYPE_CHECKING

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    BootstrapOperatorProtectedError,
    DeploymentAdministrationUnavailableError,
    DeploymentUserNotFoundError,
    DeploymentUserSelfChangeError,
    EmptyDeploymentUserUpdateError,
)
from gateway.log_config import logger
from gateway.models.tenancy import (
    DeploymentUserOrganizationPublic,
    DeploymentUserPublic,
    DeploymentUsersPublic,
    DeploymentUserUpdateRequest,
    Organization,
    OrganizationMember,
    User,
)
from gateway.repositories.identity.dashboard_session_repository import DashboardSessionRepository
from gateway.repositories.identity.personal_access_token_repository import PersonalAccessTokenRepository
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.organizations import BootstrapOperatorMarker

if TYPE_CHECKING:
    from gateway.services.identity._deactivation import SelfServiceKeyDeactivationListener


class DeploymentAdministrationAccess:
    """Callers must build its collaborators on an AsyncSession; one built on a UnitOfWork raises
    OutsideUnitOfWorkError at the first read.
    """

    def __init__(
        self,
        users: UserRepository,
        members: OrganizationMemberRepository,
        bootstrap_operator: BootstrapOperatorMarker,
    ) -> None:
        self.users = users
        self.members = members
        self._bootstrap_operator = bootstrap_operator

    async def has_administration_access(self, actor: User) -> bool:
        """The marker lookup is skipped for a superuser, so the common path stays one comparison
        against a row the request already resolved.
        """
        if actor.is_superuser:
            return True
        return await self.is_bootstrap_operator(actor)

    async def is_bootstrap_operator(self, actor: User) -> bool:
        bootstrap_id = await self._bootstrap_operator.user_id()
        return bootstrap_id is not None and bootstrap_id == actor.id

    async def administration_access_ids(self, actors: Iterable[User]) -> set[uuid.UUID]:
        candidates = list(actors)
        superusers = {actor.id for actor in candidates if actor.is_superuser}
        if len(superusers) == len(candidates):
            return superusers
        bootstrap_id = await self._bootstrap_operator.user_id()
        if bootstrap_id is None:
            return superusers
        return superusers | {actor.id for actor in candidates if actor.id == bootstrap_id}

    async def list_users(
        self,
        *,
        actor: User,
        skip: int = 0,
        limit: int = 100,
        search: str | None = None,
    ) -> DeploymentUsersPublic:
        await self._require_administration_access(actor)

        rows, count = await self.users.list_all(skip=skip, limit=limit, search=search)
        organizations = await self.members.get_by_users_with_organizations(user.id for user in rows)
        bootstrap_id = await self._bootstrap_operator.user_id()
        return DeploymentUsersPublic(
            data=[
                _to_public(
                    user,
                    organizations.get(user.id, []),
                    bootstrap_id=bootstrap_id,
                    actor_id=actor.id,
                )
                for user in rows
            ],
            count=count,
        )

    async def _require_administration_access(self, actor: User) -> None:
        if not await self.has_administration_access(actor):
            raise DeploymentAdministrationUnavailableError


class DeploymentUserService(DeploymentAdministrationAccess):
    def __init__(
        self,
        users: UserRepository,
        members: OrganizationMemberRepository,
        bootstrap_operator: BootstrapOperatorMarker,
        *,
        uow: UnitOfWork,
        sessions: DashboardSessionRepository,
        access_tokens: PersonalAccessTokenRepository,
        keys: SelfServiceKeyDeactivationListener,
    ) -> None:
        super().__init__(users, members, bootstrap_operator)
        self.uow, self.keys = uow, keys
        self._sessions = sessions
        self._access_tokens = access_tokens

    async def update_user(
        self,
        *,
        actor: User,
        user_id: uuid.UUID,
        request: DeploymentUserUpdateRequest,
    ) -> DeploymentUserPublic:
        """Deactivating ends dashboard sessions in this transaction, since reactivating would
        otherwise hand back every cookie the account held.
        """
        await self._require_administration_access(actor)
        if request.is_active is None and request.is_superuser is None:
            raise EmptyDeploymentUserUpdateError

        target = await self.users.get(user_id)
        if target is None:
            raise DeploymentUserNotFoundError(user_id)

        # Only the directions that can lock somebody out are guarded; turning either flag on is not.
        removes_access = request.is_active is False or request.is_superuser is False
        if removes_access:
            if target.id == actor.id:
                raise DeploymentUserSelfChangeError(
                    "You cannot deactivate your own account or remove your own operator access"
                )
            if await self.is_bootstrap_operator(target):
                raise BootstrapOperatorProtectedError(
                    "The deployment's bootstrap operator cannot be deactivated or have its operator access removed"
                )

        async with self.uow:
            # App-key issuance holds this lock until its credential is committed.
            target = await self.users.get_locked(user_id)
            if target is None:
                raise DeploymentUserNotFoundError(user_id)
            # Read under the target's lock, which a handover holds until the marker has moved, so a
            # concurrent handover is seen rather than overwritten.
            if removes_access and await self.is_bootstrap_operator(target):
                raise BootstrapOperatorProtectedError(
                    "The deployment's bootstrap operator cannot be deactivated or have its operator access removed"
                )
            if request.is_active is not None:
                target.is_active = request.is_active
            if request.is_active is False:
                target.email_verification_token_hash = None
                target.email_verification_token_expires_at = None
                target.password_reset_token_hash = None
                target.password_reset_token_expires_at = None
            if request.is_superuser is not None:
                target.is_superuser = request.is_superuser
            self.users.stage(target)
            if request.is_active is False:
                await self._sessions.delete_for_user(target.id)
                await self._access_tokens.delete_all_for_users({target.id})
                await self.keys.deactivate_self_service_keys(target.id)
        target = await self.users.reload(target)
        # Operator access opens shared session content and break-glass, so who granted or removed it
        # is on the record.
        logger.warning(
            "Deployment account changed by operator: actor=%s target=%s is_active=%s is_superuser=%s",
            actor.id,
            target.id,
            request.is_active,
            request.is_superuser,
        )

        memberships = await self.members.get_by_users_with_organizations([target.id])
        return _to_public(
            target,
            memberships.get(target.id, []),
            bootstrap_id=await self._bootstrap_operator.user_id(),
            actor_id=actor.id,
        )


def _to_public(
    user: User,
    memberships: list[tuple[OrganizationMember, Organization]],
    *,
    bootstrap_id: uuid.UUID | None,
    actor_id: uuid.UUID,
) -> DeploymentUserPublic:
    return DeploymentUserPublic(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_superuser=user.is_superuser,
        is_bootstrap_operator=bootstrap_id is not None and bootstrap_id == user.id,
        is_self=user.id == actor_id,
        last_sign_in_at=user.last_sign_in_at,
        created_at=user.created_at,
        organizations=[
            DeploymentUserOrganizationPublic(
                organization_id=organization.id,
                name=organization.name,
                slug=organization.slug,
                role=membership.role,
                status=membership.status,
            )
            for membership, organization in memberships
        ],
    )


__all__ = ["DeploymentAdministrationAccess", "DeploymentUserService"]
