"""A method acting for a caller never trusts an organization the request names, and another tenant's
ID answers not-found so IDs cannot be probed.
"""

import re
import secrets
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, database_refusal, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyNotFoundError
from gateway.exceptions.organizations_exceptions import (
    DefaultOrganizationDeletionError,
    LastOrganizationError,
    MembershipUpdateError,
    NoActiveOrganizationError,
    NotAuthorizedError,
    OrganizationHoldsVectorStoresError,
    OrganizationInUseError,
    OrganizationMemberAddressUnprovenError,
    OrganizationMemberDeactivatedError,
    OrganizationMemberNotFoundError,
    OrganizationNameInvalidError,
    OrganizationNameRequiredError,
    OrganizationNotFoundError,
    OrganizationSlugUnavailableError,
    SignupRegistrationUnresolvedError,
    SuspendedMembershipNeedsInvitationError,
    WorkspaceNotFoundError,
)
from gateway.log_config import logger
from gateway.models.identity import is_organization_connection_provider
from gateway.models.money import as_float
from gateway.models.tenancy import (
    ACTIVE_MEMBERSHIP_STATUS,
    MANAGEMENT_ROLES,
    MEMBERSHIP_ENDED_REASONS,
    MEMBERSHIP_GRANTED_BY_CONNECTION,
    MEMBERSHIP_GRANTED_BY_FOUNDING,
    MEMBERSHIP_GRANTED_BY_INVITATION,
    MEMBERSHIP_INVITATION_DECLINED,
    MEMBERSHIP_INVITATION_REVOKED,
    MEMBERSHIP_REMOVED_BY_ADMIN,
    OWNER_ROLE,
    ActiveOrganizationMemberPublic,
    ActiveOrganizationMembersPublic,
    ActiveOrganizationMemberUpdateRequest,
    CallerIdentityPublic,
    CallerOrganizationMembershipPublic,
    CallerOrganizationMembershipsPublic,
    CallerWorkspaceMembershipPublic,
    CallerWorkspacePublic,
    MemberAttributionPublic,
    MemberCeilingPublic,
    MembershipEndedReason,
    MemberWorkspacePlacementPublic,
    Organization,
    OrganizationCreateRequest,
    OrganizationDomainRole,
    OrganizationMember,
    OrganizationMemberRole,
    OrganizationMembershipContextPublic,
    OrganizationPublic,
    User,
    Workspace,
    WorkspaceAssignmentRequest,
    WorkspaceMember,
    WorkspaceMemberUpdate,
    WorkspacePublic,
    WorkspacesPublic,
)
from gateway.models.vector_stores import VECTOR_STORE_WORKSPACE_FK
from gateway.repositories.organizations import BootstrapMarkerRepository
from gateway.repositories.organizations.organization_invitation_repository import (
    OrganizationInvitationRepository,
)
from gateway.repositories.tenancy import (
    OrganizationDomainRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.tenancy.organization_member_repository import ENDED_STATUSES
from gateway.repositories.tenancy.organization_repository import SsoSettings
from gateway.repositories.users_repository import (
    attribution_spend,
    ensure_attribution_user,
    get_active_user,
    get_or_create_attribution_user,
    get_or_create_default_user,
    live_attribution_user_ids,
    owned_by_organization,
)
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository

if TYPE_CHECKING:
    from gateway.services.identity import DeploymentAdministrationAccess

# ``provisioning_service`` reaches nothing in this module, so this import direction is safe;
# ``tests/unit/test_service_module_imports.py`` pins it.
from gateway.services.organizations import (
    AdmittedMember,
    BootstrapOperatorMarker,
    MembershipListener,
    SsoEnforcement,
)
from gateway.services.secret_box import secret_box_configured
from gateway.services.tenancy.email_address import validated_email as _validated_email
from gateway.services.tenancy.provisioning_service import (
    DEFAULT_ORGANIZATION_SLUG,
    DEFAULT_WORKSPACE_NAME,
    load_bootstrap_identity,
    password_claims_deployment,
)


def _validated_organization_name(name: str | None) -> str:
    """A name blank once trimmed is rejected rather than replaced, since ``min_length=1`` admits a
    single space.
    """
    trimmed = (name or "").strip()
    if not trimmed:
        raise OrganizationNameRequiredError
    if _has_control_characters(trimmed):
        raise OrganizationNameInvalidError
    return trimmed


_LINE_BREAKING_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def _has_control_characters(text: str) -> bool:
    return any(unicodedata.category(character) in _LINE_BREAKING_CATEGORIES for character in text)


def _single_line(text: str) -> str:
    spaced = "".join(" " if unicodedata.category(c) in _LINE_BREAKING_CATEGORIES else c for c in text)
    return " ".join(spaced.split())


def _admin_ended_reason(previous_status: str) -> MembershipEndedReason:
    """An admin's suspension of a membership still waiting on an unanswered invitation is a
    withdrawal of the offer, not a removal, whichever endpoint reached it.
    """
    if previous_status == ACTIVE_MEMBERSHIP_STATUS:
        return MEMBERSHIP_REMOVED_BY_ADMIN
    return MEMBERSHIP_INVITATION_REVOKED


def _refuse_unproven_address(target: User, membership: OrganizationMember | None, email: str) -> None:
    """An identity verified but not proved carries a password its first organization's admins could
    have chosen, so admitting it elsewhere hands them access.
    """
    if membership is None and target.email_verified_at is not None and target.email_proven_at is None:
        raise OrganizationMemberAddressUnprovenError(email)


_SLUG_SEPARATORS = re.compile(r"[^a-z0-9]+")
_SLUG_STEM_LIMIT = 64
_SLUG_FALLBACK_STEM = "organization"


def _generated_slug(name: str) -> str:
    """The random suffix means this never produces ``default``, the slug ``provisioning_service``
    adopts on first boot.
    """
    stem = _SLUG_SEPARATORS.sub("-", name.lower()).strip("-")[:_SLUG_STEM_LIMIT].strip("-")
    return f"{stem or _SLUG_FALLBACK_STEM}-{secrets.token_hex(4)}"


# ``Organization.name`` holds 255 and both possible subjects can reach it, so an untruncated name
# would fail the flush on an otherwise valid signup.
_DEFAULT_ORGANIZATION_NAME_SUFFIX = "'s organization"
_DEFAULT_ORGANIZATION_SUBJECT_LIMIT = 255 - len(_DEFAULT_ORGANIZATION_NAME_SUFFIX)


def _default_organization_name(email: str, full_name: str | None) -> str:
    """Truncated to fit the column rather than validated, since the subject is something somebody
    typed about themselves and refusing the signup over it would be absurd.
    """
    who = _single_line(full_name or "") or email.split("@", 1)[0]
    return f"{who[:_DEFAULT_ORGANIZATION_SUBJECT_LIMIT].strip()}{_DEFAULT_ORGANIZATION_NAME_SUFFIX}"


CALLER_WORKSPACE_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class SignupRegistration:
    identity: User
    created: bool


_CONTRIBUTOR_ROLES = frozenset({"owner", "admin", "member"})
_READ_ONLY_DETAIL = "Viewers have read-only access to this workspace"


def _blocks_for(user: User, enforcement: SsoEnforcement) -> Callable[[Organization], Awaitable[bool]]:

    async def blocks(organization: Organization) -> bool:
        return await enforcement.blocks_membership(user=user, organization=organization)

    return blocks


@dataclass(frozen=True)
class SignInDestination:
    """``refused_everywhere`` is true only where the account holds a live membership and every one
    of them refused it.
    """

    organization_id: uuid.UUID | None
    refused_everywhere: bool


# Neither a database refusal (contention on the workspace row included) nor a listener's not-found
# is a reason to refuse the admission the grant completes.
_GRANT_REFUSALS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, TenancyNotFoundError)


PRIVATE_INFERENCE_OFF_DETAIL = "Private inference is turned off for this organization"
PRIVATE_INFERENCE_GUARDED_DETAIL = (
    "This organization requires guardrails, which cannot run on requests Otari cannot read. "
    "An owner or admin can allow private inference anyway in the organization's settings."
)


class OrganizationService:
    def __init__(
        self,
        db: AsyncSession,
        *,
        membership_listener: MembershipListener | None,
        uow: UnitOfWork | None = None,
        max_api_key_lifetime_days: int | None = None,
    ):
        """A service that changes workspace membership needs a listener and a Unit of Work over the
        same session, because the listener writes through that Unit of Work's open block.
        """
        self.db = db
        self._max_api_key_lifetime_days = max_api_key_lifetime_days
        self._membership_listener = membership_listener
        self._uow = uow
        self.organizations = OrganizationRepository(db)
        self.members = OrganizationMemberRepository(db)
        self.users = UserRepository(db)
        self.workspaces = WorkspaceMemberRepository(db)
        self.workspace_rows = WorkspaceRepository(db)
        self.organization_invitations = OrganizationInvitationRepository(db)
        self.domains = OrganizationDomainRepository(db)

    def _deployment_access(self) -> "DeploymentAdministrationAccess":
        """Function-local import because the identity domain imports this package, so a module-scope
        edge back would be a cycle.
        """
        from gateway.services.identity import DeploymentAdministrationAccess  # noqa: PLC0415

        return DeploymentAdministrationAccess(
            self.users, self.members, BootstrapOperatorMarker(BootstrapMarkerRepository(self.db))
        )

    async def bootstrap_operator_id(self) -> uuid.UUID | None:
        bootstrap = await load_bootstrap_identity(self.db)
        return None if bootstrap is None else bootstrap.id

    async def sso_refuses_joining(
        self, *, organization_id: uuid.UUID, is_linked: bool, role: OrganizationMemberRole, user: User
    ) -> bool:
        """Settings are read here because a caller deciding under a lock resolved the organization
        before taking it, so the instance holds stale state.
        """
        settings = await self.organizations.sso_settings(organization_id)
        if settings is None or not settings.required:
            return False
        return _sso_would_block_joining(
            settings=settings,
            is_deployment_operator=await self.is_deployment_operator(user),
            is_linked=is_linked,
            role=role,
            user_id=user.id,
        )

    async def is_deployment_operator(self, user: User) -> bool:
        """Delegated so this and the gate on the deployment-wide routers cannot disagree about who
        holds that authority.
        """
        return await self._deployment_access().has_administration_access(user)

    async def deployment_operator_ids(self, users: Iterable[User]) -> set[uuid.UUID]:
        return await self._deployment_access().administration_access_ids(users)

    async def require_user_in_organization(self, user_id: str, organization_id: uuid.UUID) -> None:
        """Another organization's user gets the same 404 so ids are not revealed; an unknown id
        would otherwise be an opaque 500.
        """
        if await get_active_user(self.db, user_id) is None or not await owned_by_organization(
            self.db, user_id, organization_id
        ):
            raise TenancyNotFoundError(f"User '{user_id}' not found")

    async def get_active_organization_for_user(self, user: User) -> Organization:
        """A stale pointer falls back only to an organization that requires nothing of its own;
        reads only.
        """
        pointed_at = (
            await self.organizations.get(user.active_organization_id)
            if user.active_organization_id is not None
            else None
        )
        if pointed_at is not None and await self._has_active_membership(user, pointed_at):
            return pointed_at
        for _membership, candidate in await self.members.get_active_by_user_with_organizations(user.id):
            if candidate.sso_required:
                continue
            return candidate
        raise NotAuthorizedError(f"Identity {user.id} has no active membership in this organization")

    async def _has_active_membership(self, user: User, organization: Organization) -> bool:
        return await self.members.get_active_by_organization_and_user(organization.id, user.id) is not None

    async def _live_active_organization(
        self,
        user: User,
        *,
        blocked: Callable[[Organization], Awaitable[bool]],
        repair: bool = False,
    ) -> Organization | None:
        organization = await self.organizations.get(user.active_organization_id)
        if organization is not None:
            membership = await self.members.get_active_by_organization_and_user(organization.id, user.id)
            if membership is not None and not await blocked(organization):
                return organization
        for _membership, candidate in await self.members.get_active_by_user_with_organizations(user.id):
            if await blocked(candidate):
                continue
            if repair:
                await self.users.set_active_organization(user, candidate.id)
            return candidate
        if repair:
            await self.users.set_active_organization(user, None)
        return None

    async def sign_in_destination(
        self, user: User, *, blocked: Callable[[Organization], Awaitable[bool]]
    ) -> SignInDestination:
        """An absent organization has two causes: an account that belongs nowhere signs in, while
        one whose every organization refused it is told so.
        """
        memberships = await self.members.get_active_by_user_with_organizations(user.id)
        organization = await self._live_active_organization(user, repair=True, blocked=blocked)
        if organization is not None:
            return SignInDestination(organization_id=organization.id, refused_everywhere=False)
        return SignInDestination(organization_id=None, refused_everywhere=bool(memberships))

    async def _require_active_membership(self, user: User, organization: Organization) -> OrganizationMember:
        membership = await self.members.get_active_by_organization_and_user(organization.id, user.id)
        if membership is None:
            raise NotAuthorizedError(f"Identity {user.id} has no active membership in this organization")
        return membership

    @staticmethod
    def _enforce_management_role(membership: OrganizationMember) -> None:
        if membership.role not in MANAGEMENT_ROLES:
            raise NotAuthorizedError

    async def require_active_organization_management_access(
        self,
        *,
        user: User,
        organization: Organization,
    ) -> OrganizationMember:
        membership = await self._require_active_membership(user, organization)
        self._enforce_management_role(membership)
        return membership

    async def manages_organization(self, *, user: User, organization: Organization) -> bool:
        membership = await self.members.get_active_by_organization_and_user(organization.id, user.id)
        return membership is not None and membership.role in MANAGEMENT_ROLES

    async def hold_workspace_write_access(
        self,
        *,
        user: User,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID,
        revoking: bool,
    ) -> None:
        """The lock lasts until the commit so a removal cannot land between check and write; a
        commit before the write releases it.
        """
        if not revoking:
            await self.lock_workspace(workspace_id)
        await self.require_workspace_contributor_access(
            user=user, organization_id=organization_id, workspace_id=workspace_id, membership_required=not revoking
        )

    async def hold_delegated_workspace_access(self, *, user_id: uuid.UUID, workspace_id: uuid.UUID) -> User:
        """Hold the identity and workspace through key issuance so deactivation or membership
        removal cannot race the delegated write.
        """
        user = await self.users.get_locked(user_id)
        if user is None or not user.is_active:
            raise NotAuthorizedError("The approving identity is no longer active")
        organization_id = await self.get_organization_id_for_workspace(workspace_id)
        if organization_id is None:
            raise WorkspaceNotFoundError(workspace_id)
        await self.hold_workspace_write_access(
            user=user, organization_id=organization_id, workspace_id=workspace_id, revoking=False
        )
        return user

    async def require_workspace_contributor_access(
        self,
        *,
        user: User,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID,
        membership_required: bool = True,
    ) -> None:
        """The more restrictive of the two roles wins, since invitations gave organization viewers
        ``member`` in their workspaces.
        """
        organization_membership = await self.members.get_active_by_organization_and_user(organization_id, user.id)
        if organization_membership is not None and organization_membership.role in MANAGEMENT_ROLES:
            return
        if organization_membership is None or organization_membership.role not in _CONTRIBUTOR_ROLES:
            raise NotAuthorizedError(_READ_ONLY_DETAIL)
        membership = await self.workspaces.get_active_by_workspace_and_user(workspace_id, user.id)
        if membership is None:
            if membership_required:
                raise NotAuthorizedError("You are no longer a member of this workspace")
            return
        if membership.role not in _CONTRIBUTOR_ROLES:
            raise NotAuthorizedError(_READ_ONLY_DETAIL)

    async def user_has_active_membership(self, *, organization_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        return await self.members.get_active_by_organization_and_user(organization_id, user_id) is not None

    async def list_app_workspaces(
        self, *, user: User, search: str = "", skip: int = 0, limit: int = 50
    ) -> WorkspacesPublic:
        organization = await self.get_active_organization_for_user(user)
        membership = await self.members.get_active_by_organization_and_user(organization.id, user.id)
        if membership is None or membership.role not in _CONTRIBUTOR_ROLES:
            return WorkspacesPublic(data=[], count=0)
        rows, count = await self.workspace_rows.page_for_contributor(
            organization.id,
            member_id=None if membership.role in MANAGEMENT_ROLES else user.id,
            contributor_roles=_CONTRIBUTOR_ROLES,
            search=search,
            skip=skip,
            limit=limit,
        )
        return WorkspacesPublic(data=[WorkspacePublic.model_validate(row) for row in rows], count=count)

    async def is_invited_anywhere(self, address: str) -> bool:
        """Whether any organization holds an invitation to this address that can still be accepted.

        Asked by address, because an invitation names one and the person may hold no account yet.
        Call inside the write's UoW: the invitation that answers is held until the transaction ends.

        NOTE: An invitation another writer holds is passed over, not waited for, and False refuses.
        Waiting would deadlock against a reader or an acceptance, which take the invitation first.
        """
        return await self.organization_invitations.lock_live_addressed_to(address, now=datetime.now(UTC))

    async def is_still_wanted(self, identity: User) -> bool:
        """Whether an organization still wants this identity, as an active member or as an invitee.

        A canceled, declined or lapsed invitation leaves its identity behind, so an identity alone
        proves no one wants it. Call inside the write's UoW. ``is_invited_anywhere`` states what the
        invitation half does not hold.
        """
        if await self.members.get_first_active_for_user(identity.id, lock=True) is not None:
            return True
        return identity.email is not None and await self.is_invited_anywhere(identity.email)

    async def has_organization(self, organization_id: uuid.UUID) -> bool:
        return await self.organizations.get(organization_id) is not None

    async def get_organization_id_for_workspace(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        return await self.workspace_rows.get_organization_id(workspace_id)

    async def billing_user_id(self, user_id: str | None) -> str:
        """No id names the shared ``default`` user, as a key minted without an owner bills to."""
        if user_id is None:
            return (await get_or_create_default_user(self.db)).user_id
        return (await get_or_create_attribution_user(self.db, user_id=user_id, alias=f"User {user_id}")).user_id

    async def lock_workspace(self, workspace_id: uuid.UUID) -> None:
        await self.workspace_rows.lock(workspace_id)

    async def lock_identity(self, user_id: uuid.UUID) -> None:
        """Take it before ``is_still_wanted``: signup writes the identity and then the membership,
        so the other lock order deadlocks.
        """
        await self.users.lock(user_id)

    async def get_organization_id_for_organization_member(
        self,
        organization_member_id: uuid.UUID,
    ) -> uuid.UUID | None:
        return await self.members.get_organization_id(organization_member_id)

    async def get_workspace_id_for_workspace_member(self, workspace_member_id: uuid.UUID) -> uuid.UUID | None:
        return await self.workspaces.get_workspace_id(workspace_member_id)

    async def get_membership_ids(
        self, *, workspace_id: uuid.UUID, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> tuple[uuid.UUID | None, uuid.UUID | None]:
        workspace_member = await self.workspaces.get_by_workspace_and_user(workspace_id, user_id)
        organization_member = await self.members.get_by_organization_and_user(organization_id, user_id)
        return (
            None if workspace_member is None else workspace_member.id,
            None if organization_member is None else organization_member.id,
        )

    async def get_own_membership_ids(
        self, *, user: User, organization: Organization
    ) -> tuple[uuid.UUID, list[uuid.UUID]]:
        membership = await self._require_active_membership(user, organization)
        workspace_memberships, _ = await self.workspaces.get_workspaces_for_user(
            user_id=user.id, organization_id=organization.id, limit=CALLER_WORKSPACE_LIMIT
        )
        return membership.id, [one.id for one in workspace_memberships]

    async def get_workspace_ids_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        return await self.workspace_rows.get_ids_by_organization(organization_id)

    async def get_organization_member_ids(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        return await self.members.get_ids_by_organization(organization_id)

    async def get_workspace_member_ids_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        return await self.workspaces.get_ids_by_organization(organization_id)

    async def page_active_workspace_member_ids(
        self, workspace_id: uuid.UUID, *, skip: int, limit: int
    ) -> tuple[list[uuid.UUID], int]:
        """Callers must authorize the workspace themselves: no organization predicate is applied."""
        return await self.workspaces.page_active_ids_for_workspace(workspace_id, skip=skip, limit=limit)

    async def _to_context(
        self,
        *,
        user: User,
        membership: OrganizationMember,
        organization: Organization,
    ) -> OrganizationMembershipContextPublic:
        """``membership`` decides which workspaces are listed, so it must be the caller's own active
        membership of ``organization``."""
        manages_organization = membership.role in MANAGEMENT_ROLES
        workspaces = await self.workspace_rows.page_openable(
            organization.id,
            user_id=user.id,
            every_workspace=manages_organization,
            limit=CALLER_WORKSPACE_LIMIT,
        )
        return OrganizationMembershipContextPublic(
            organization_member_id=membership.id,
            role=membership.role,
            status=membership.status,
            organization=OrganizationPublic.model_validate(organization),
            workspace_memberships=[
                CallerWorkspaceMembershipPublic(workspace_id=workspace_id, name=name, role=role)
                for workspace_id, name, role in workspaces
                if role is not None
            ],
            workspaces=[
                CallerWorkspacePublic(
                    workspace_id=workspace_id,
                    name=name,
                    # No role at all only happens to someone who manages the organization.
                    role="admin" if role is None or (manages_organization and role not in MANAGEMENT_ROLES) else role,
                    inherited=role is None,
                )
                for workspace_id, name, role in workspaces
            ],
            caller=CallerIdentityPublic.of(user, claims_deployment=await password_claims_deployment(self.db, user)),
            deployment_operator=await self._deployment_access().has_administration_access(user),
            provider_key_encryption_available=secret_box_configured(),
            max_api_key_lifetime_days=self._max_api_key_lifetime_days,
        )

    async def _resolve_active_organization(self, user: User, *, sso_enforcement: SsoEnforcement) -> Organization:
        """A pointer at a deleted organization is checked for imported databases; unlike the
        platform, this never provisions an organization as a fallback.
        """
        stale_id = user.active_organization_id
        organization = await self._live_active_organization(
            user, repair=True, blocked=_blocks_for(user, sso_enforcement)
        )
        if organization is None:
            raise NoActiveOrganizationError
        if organization.id != stale_id:
            await self.db.commit()
        return organization

    async def get_active_membership_context_for_user(
        self, user: User, *, sso_enforcement: SsoEnforcement
    ) -> OrganizationMembershipContextPublic:
        """Repairs a stale pointer, so it never points the caller at an organization whose own
        enforcement refuses them.
        """
        organization = await self._resolve_active_organization(user, sso_enforcement=sso_enforcement)
        membership = await self._require_active_membership(user, organization)
        return await self._to_context(
            user=user,
            membership=membership,
            organization=organization,
        )

    async def create_organization_for_user(
        self,
        *,
        user: User,
        request: OrganizationCreateRequest,
        config: GatewayConfig,
    ) -> OrganizationPublic:
        """Does not switch the caller in; where ``open_signup`` is off the caller must already be an
        active member somewhere, locked until commit.
        """
        name = _validated_organization_name(request.name)
        try:
            async with self._require_unit_of_work():
                # Serialize with account deletion before taking the closed-signup membership lock.
                identity = await self.users.get_locked(user.id)
                if identity is None or not identity.is_active:
                    raise NotAuthorizedError("This account has been deactivated")
                if not config.open_signup and await self.members.get_first_active_for_user(user.id, lock=True) is None:
                    raise NotAuthorizedError("Only a member of an organization can create another one")
                organization = await self.organizations.create_organization(
                    name=name,
                    slug=_generated_slug(name),
                    created_by_user_id=user.id,
                )
                await self.members.create_membership(
                    organization_id=organization.id,
                    user_id=user.id,
                    role="owner",
                    granted_through=MEMBERSHIP_GRANTED_BY_FOUNDING,
                )
                workspace = await self.workspace_rows.create_workspace(
                    name=DEFAULT_WORKSPACE_NAME,
                    organization_id=organization.id,
                    created_by_user_id=user.id,
                )
                await self._apply_workspace_assignments(
                    user_id=user.id,
                    assignments=[WorkspaceAssignmentRequest(workspace_id=workspace.id, role="owner")],
                )
        except IntegrityError:
            # The slug's unique index is the only one this unit of work can lose to.
            raise OrganizationSlugUnavailableError from None

        return OrganizationPublic.model_validate(organization)

    async def provision_signup_tenancy(self, *, email: str, full_name: str | None) -> SignupRegistration:
        """If another registration holds the address first nothing is created and the result holds
        that identity.
        """
        async with self._require_unit_of_work():
            address = _validated_email(email)
            name = _default_organization_name(address, full_name)
            organization = await self.organizations.create_organization(
                name=name,
                slug=_generated_slug(name),
                created_by_user_id=None,
            )
            identity = await self.users.try_create(
                email=address,
                full_name=full_name,
                active_organization_id=organization.id,
            )
            if identity is None:
                await self.organizations.delete(organization)
                winner = await self.users.get_by_email(address)
                if winner is None:
                    raise SignupRegistrationUnresolvedError
                return SignupRegistration(identity=winner, created=False)
            await self._found_own_tenancy(identity, organization, address=address)
            return SignupRegistration(identity=identity, created=True)

    async def provision_sso_tenancy(
        self, *, organization_id: uuid.UUID, full_name: str | None, default_role: OrganizationDomainRole
    ) -> User:
        async with self._require_unit_of_work():
            identity = await self.users.try_create(
                email=None,
                full_name=full_name,
                active_organization_id=organization_id,
            )
            assert identity is not None  # A NULL address never conflicts, so this always succeeds.
            await self.members.create_membership(
                organization_id=organization_id,
                user_id=identity.id,
                role=default_role,
                granted_through=MEMBERSHIP_GRANTED_BY_CONNECTION,
            )
            # The request-plane owner, without which this account has no attribution id and could
            # never own a key.
            await ensure_attribution_user(self.db, user_id=str(identity.id), alias=full_name)
            await self.grant_default_workspace(user_id=identity.id, organization_id=organization_id, role=default_role)
            return identity

    async def grant_default_workspace(
        self, *, user_id: uuid.UUID, organization_id: uuid.UUID, role: OrganizationDomainRole
    ) -> None:
        """Owns every failure inside one savepoint, so contending for the workspace row never
        refuses admission or sign-in.
        """
        try:
            async with self._require_unit_of_work().savepoint():
                workspace = await self.workspace_rows.get_by_organization_and_name(
                    organization_id, DEFAULT_WORKSPACE_NAME
                )
                if workspace is None:
                    workspace = await self.workspace_rows.get_sole_by_organization(organization_id)
                if workspace is None:
                    logger.info(
                        "Organization %s has no workspace to grant, so identity %s holds none in it",
                        organization_id,
                        user_id,
                    )
                    return
                await self._apply_workspace_assignments(
                    user_id=user_id,
                    assignments=[WorkspaceAssignmentRequest(workspace_id=workspace.id, role=role)],
                )
        except _GRANT_REFUSALS as exc:
            logger.warning(
                "Could not grant the default workspace to identity %s, who holds none in organization %s: %s",
                user_id,
                organization_id,
                describe_database_error(exc),
            )

    async def provision_tenancy_for_claim(
        self,
        identity: User,
        *,
        open_signup: bool,
        full_name: str | None,
        replaces_unproven: bool = False,
    ) -> bool:
        """Acts only while the address is unproven, so a decline or removal cannot found a tenant at
        next sign-in; the identity is locked and re-read.
        """
        replaces_unproven = replaces_unproven and identity.email_verified_at is None
        unproven = identity.email_proven_at is None
        if not replaces_unproven and not (open_signup and unproven):
            return False
        assert identity.email is not None
        async with self._require_unit_of_work():
            await self.users.lock(identity.id)
            if replaces_unproven:
                await self._forget_unproven_name(identity, address=identity.email, full_name=full_name)
            if not open_signup or not unproven or await self.is_still_wanted(identity):
                return True
            name = _default_organization_name(identity.email, full_name or identity.full_name)
            organization = await self.organizations.create_organization(
                name=name,
                slug=_generated_slug(name),
                created_by_user_id=None,
            )
            await self._found_own_tenancy(identity, organization, address=identity.email)
            await self.users.set_home_organization(identity, organization.id)
        return True

    async def _forget_unproven_name(self, identity: User, *, address: str, full_name: str | None) -> None:
        identity.full_name = full_name
        self.users.stage(identity)
        if identity.default_organization_id is None:
            return
        organization = await self.organizations.get(identity.default_organization_id)
        if organization is None or organization.created_by_user_id != identity.id:
            return
        own = await self.members.get_by_organization_and_user(organization.id, identity.id)
        if own is None or await self.members.get_ids_by_organization(organization.id) != [own.id]:
            return
        await self.organizations.update_organization(
            organization, {"name": _default_organization_name(address, full_name)}
        )

    async def _found_own_tenancy(self, identity: User, organization: Organization, *, address: str) -> None:
        await self.organizations.update_organization(organization, {"created_by_user_id": identity.id})
        await self.members.create_membership(
            organization_id=organization.id,
            user_id=identity.id,
            role="owner",
            granted_through=MEMBERSHIP_GRANTED_BY_FOUNDING,
        )
        await ensure_attribution_user(self.db, user_id=str(identity.id), alias=address)
        workspace = await self.workspace_rows.create_workspace(
            name=DEFAULT_WORKSPACE_NAME,
            organization_id=organization.id,
            created_by_user_id=identity.id,
        )
        await self._apply_workspace_assignments(
            user_id=identity.id,
            assignments=[WorkspaceAssignmentRequest(workspace_id=workspace.id, role="owner")],
        )

    async def list_organization_memberships_for_user(
        self,
        *,
        user: User,
        blocked: Callable[[Organization], Awaitable[bool]],
        skip: int = 0,
        limit: int = 100,
    ) -> CallerOrganizationMembershipsPublic:
        """``blocked`` is applied before the page is cut so ``count`` is the number of real
        destinations.
        """
        rows = await self.members.get_active_by_user_with_organizations(user.id)
        admitted = [row for row in rows if not await blocked(row[1])]
        count = len(admitted)
        rows = admitted[skip : skip + limit]
        return CallerOrganizationMembershipsPublic(
            data=[
                CallerOrganizationMembershipPublic(
                    organization_member_id=membership.id,
                    organization=OrganizationPublic.model_validate(organization),
                    role=membership.role,
                    status=membership.status,
                    is_active_organization=organization.id == user.active_organization_id,
                )
                for membership, organization in rows
            ],
            count=count,
        )

    async def switch_active_organization_for_user(
        self,
        *,
        user: User,
        organization_id: uuid.UUID,
        blocked: Callable[[Organization], Awaitable[bool]],
    ) -> OrganizationMembershipContextPublic:
        """A missing membership answers not-found, not forbidden, so another tenant's organization
        id is indistinguishable from an unissued one.
        """
        membership = await self.members.get_active_by_organization_and_user(organization_id, user.id)
        if membership is None:
            raise OrganizationNotFoundError(organization_id)
        organization = await self.organizations.get(organization_id)
        if organization is None:
            raise OrganizationNotFoundError(organization_id)
        if await blocked(organization):
            raise OrganizationNotFoundError(organization_id)

        await self.users.set_active_organization(user, organization.id)
        await self.db.commit()

        return await self._to_context(
            user=user,
            membership=membership,
            organization=organization,
        )

    async def update_active_organization_for_user(
        self,
        *,
        user: User,
        organization_name: str,
    ) -> OrganizationMembershipContextPublic:
        organization = await self.get_active_organization_for_user(user)
        membership = await self.require_active_organization_management_access(user=user, organization=organization)

        updated = await self.organizations.update_organization(
            organization,
            {"name": _validated_organization_name(organization_name)},
        )
        await self.db.commit()

        return await self._to_context(
            user=user,
            membership=membership,
            organization=updated,
        )

    async def set_private_inference_for_user(
        self,
        *,
        user: User,
        enabled: bool | None,
    ) -> OrganizationMembershipContextPublic:
        """``None`` returns to the default, which allows private inference unless the organization
        mandates guardrails.
        """
        async with self._require_unit_of_work():
            organization = await self.get_active_organization_for_user(user)
            membership = await self.require_active_organization_management_access(user=user, organization=organization)
            await self.organizations.lock_settings(organization.id)
            current = await self.organizations.get_as_stored(organization.id)
            if current is None:
                raise OrganizationNotFoundError(organization.id)
            # An explicit None is kept: it returns the organization to the default.
            updated = await self.organizations.update_organization(current, {"private_inference_enabled": enabled})

        return await self._to_context(
            user=user,
            membership=membership,
            organization=updated,
        )

    async def private_inference_refusal(self, *, organization_id: uuid.UUID, workspace_id: uuid.UUID) -> str | None:
        """Otari cannot read a private request, so where any mandated guardrail applies private
        inference is off, even one whose credential will not decrypt.
        """
        from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError
        from gateway.services.tenancy.organization_guardrail_service import resolve_organization_guardrails

        enabled = await self.organizations.private_inference_enabled(organization_id)
        if enabled is True:
            return None
        if enabled is False:
            return PRIVATE_INFERENCE_OFF_DETAIL
        try:
            mandated = bool(
                await resolve_organization_guardrails(
                    self.db, organization_id=organization_id, workspace_id=workspace_id
                )
            )
        except (SecretBoxUnavailableError, SecretDecryptionError):
            mandated = True
        return PRIVATE_INFERENCE_GUARDED_DETAIL if mandated else None

    async def delete_active_organization_for_user(
        self, *, user: User, sso_enforcement: SsoEnforcement
    ) -> OrganizationMembershipContextPublic:
        """Refuses the default organization, the caller's only one, and one whose workspaces hold
        keys, usage, aliases or policies.
        """
        organization = await self.get_active_organization_for_user(user)
        await self.require_active_organization_management_access(user=user, organization=organization)
        if organization.slug == DEFAULT_ORGANIZATION_SLUG:
            raise DefaultOrganizationDeletionError
        listener = self._require_membership_listener()
        # Read before the delete: a refusal rolls back, which expires the instance.
        organization_id = organization.id

        try:
            async with self._require_unit_of_work():
                # Serializes against the invariant checks that lock the same row, and each workspace
                # lock against a member joining after the listener's snapshot.
                await self.organizations.lock(organization.id)
                pointed = await self.users.get_ids_by_active_organization(organization.id)
                # App-key issuance holds identity before workspace, and pointer moves write
                # identities too, so acquire those locks in the same order.
                for user_id in sorted({user.id, *pointed}):
                    await self.users.lock(user_id)
                workspace_ids = await self.workspace_rows.get_ids_by_organization(organization.id)
                for workspace_id in sorted(workspace_ids):
                    await self.workspace_rows.lock(workspace_id)

                blocks = _blocks_for(user, sso_enforcement)
                admits_the_caller = [
                    candidate
                    for _membership, candidate in await self.members.get_active_by_user_with_organizations(user.id)
                    if candidate.id != organization.id and not await blocks(candidate)
                ]
                if not admits_the_caller:
                    raise LastOrganizationError
                # Cleared rather than moved: nothing here can ask whether another organization
                # admits each identity, and resolving their context chooses under the rule.
                await self.users.move_active_organization(pointed, None)

                for workspace_id in workspace_ids:
                    member_ids = await self.workspaces.ids_for_workspace(workspace_id)
                    await listener.workspace_deleted(workspace_id, member_ids)
                await self.organizations.delete(organization)

                destination = await self._live_active_organization(user, repair=True, blocked=blocks)
                if destination is None:  # pragma: no cover - the check above found one
                    raise LastOrganizationError
                membership = await self._require_active_membership(user, destination)
        except IntegrityError as exc:
            constraint = database_refusal(exc)[1]
            if constraint == VECTOR_STORE_WORKSPACE_FK or (
                constraint is None and await self._holds_vector_stores(organization_id)
            ):
                raise OrganizationHoldsVectorStoresError from None
            raise OrganizationInUseError from None

        return await self._to_context(
            user=user,
            membership=membership,
            organization=destination,
        )

    async def list_active_organization_members_for_user(
        self,
        *,
        user: User,
        skip: int = 0,
        limit: int = 100,
        search: str | None = None,
        ended: MembershipEndedReason | None = None,
    ) -> ActiveOrganizationMembersPublic:
        """``ended`` is refused to a caller who does not manage, because each row says why the
        membership ended and a reason can name a person who refused an invitation.
        """
        organization = await self.get_active_organization_for_user(user)
        membership = await self._require_active_membership(user, organization)
        manages = membership.role in MANAGEMENT_ROLES
        if ended is not None:
            self._enforce_management_role(membership)

        rows, count = await self.members.get_by_organization_with_users(
            organization.id, skip=skip, limit=limit, search=search, ended=ended
        )
        live = await live_attribution_user_ids(self.db, [str(member_user.id) for _, member_user in rows])
        placements = await self.members.placements_for_users(
            organization.id, [member_user.id for _, member_user in rows]
        )
        ceiling_rows = await self.members.ceilings_for_memberships(
            membership.id for by_user in placements.values() for membership, _ in by_user
        )
        ceilings = {
            scope_id: MemberCeilingPublic(
                id=ceiling.id,
                budget_id=ceiling.budget_id,
                max_budget=as_float(budget.max_budget),
            )
            for scope_id, (ceiling, budget) in ceiling_rows.items()
        }
        # Deployment-wide spend is withheld, not zeroed, from a caller who does not operate the
        # deployment: a zero would read as a member who has spent nothing.
        spend_rows = (
            await attribution_spend(self.db, [str(member_user.id) for _, member_user in rows])
            if await self._deployment_access().has_administration_access(user)
            else {}
        )
        spend = {
            user_id: MemberAttributionPublic(
                spend=float(row.spend),
                reserved=float(row.reserved),
                blocked=row.blocked,
                allowed_models=row.allowed_models,
                allowed_tools=row.allowed_tools,
            )
            for user_id, row in spend_rows.items()
        }
        return ActiveOrganizationMembersPublic(
            data=[
                self._to_member_public(
                    membership,
                    member_user,
                    live=live,
                    placements=placements.get(member_user.id, []),
                    ceilings=ceilings,
                    spend=spend.get(str(member_user.id)),
                    reveal_reason=manages,
                )
                for membership, member_user in rows
            ],
            count=count,
        )

    async def _drop_vanished_workspace_assignments(
        self,
        organization: Organization,
        assignments: list[WorkspaceAssignmentRequest],
    ) -> list[WorkspaceAssignmentRequest]:
        """Accept drops a vanished workspace assignment, since raising would make a stale invitation
        un-acceptable and name the workspace id to a token holder.
        """
        if not assignments:
            return assignments
        found = {
            workspace.id
            for workspace in await WorkspaceRepository(self.db).get_by_ids(
                {assignment.workspace_id for assignment in assignments}
            )
            if workspace.organization_id == organization.id
        }
        return [assignment for assignment in assignments if assignment.workspace_id in found]

    def _require_membership_listener(self) -> MembershipListener:
        if self._membership_listener is None:
            msg = "This organization service cannot change workspace membership"
            raise RuntimeError(msg)
        return self._membership_listener

    async def _holds_vector_stores(self, organization_id: uuid.UUID) -> bool:
        uow = self._require_unit_of_work()
        async with uow:
            workspace_ids = await self.workspace_rows.get_ids_by_organization(organization_id)
            return await VectorStoreRepository(uow).any_in_workspaces(workspace_ids)

    def _require_unit_of_work(self) -> UnitOfWork:
        if self._uow is None:
            msg = "This organization service cannot change workspace membership"
            raise RuntimeError(msg)
        return self._uow

    async def _apply_workspace_assignments(
        self,
        *,
        user_id: uuid.UUID,
        assignments: list[WorkspaceAssignmentRequest],
    ) -> None:
        """Workspaces are locked in sorted id order before any membership read to avoid deadlocks,
        since ``update_member_role`` holds only the workspace lock.
        """
        listener = self._require_membership_listener()
        members = WorkspaceMemberRepository(self.db)
        workspaces = WorkspaceRepository(self.db)
        wanted: dict[uuid.UUID, str] = {}
        for assignment in assignments:
            wanted.setdefault(assignment.workspace_id, assignment.role)

        for workspace_id in sorted(wanted, key=str):
            # Serialized against a concurrent `BudgetService.create_member_policy` on this
            # workspace; see `WorkspaceService.add_member`'s identical lock.
            await workspaces.lock(workspace_id)
        existing_by_workspace = {
            member.workspace_id: member for member in await members.get_by_workspaces_and_user(wanted, user_id)
        }
        for workspace_id, role in sorted(wanted.items(), key=lambda item: str(item[0])):
            existing = existing_by_workspace.get(workspace_id)
            if existing is not None:
                was_inactive = existing.status != "active"
                takes_a_new_role = existing.role != role
                revived = await members.update(existing, WorkspaceMemberUpdate(role=role, status="active"))
                if was_inactive:
                    await listener.member_joined(revived)
                if takes_a_new_role:
                    await listener.member_role_changed(revived)
                continue
            member = await members.create(workspace_id=workspace_id, user_id=user_id, role=role)
            await listener.member_joined(member)

    async def admit(
        self,
        *,
        organization_id: uuid.UUID,
        role: OrganizationMemberRole,
        user_id: uuid.UUID,
        workspaces: Sequence[WorkspaceAssignmentRequest],
    ) -> AdmittedMember:
        """Locks organization, identity, then workspaces, the order the membership update path
        takes. A workspace deleted since the offer is dropped, not refused.
        """
        async with self._require_unit_of_work():
            organization = await self.organizations.get(organization_id)
            if organization is None:
                raise OrganizationNotFoundError(organization_id)
            await self.organizations.lock(organization_id)
            identity = await self.users.get_locked(user_id)
            if identity is None or not identity.is_active:
                raise OrganizationMemberDeactivatedError(identity.email if identity is not None else user_id)
            membership, created = await self.members.add_if_absent(
                organization_id=organization_id,
                user_id=user_id,
                role=role,
                granted_through=MEMBERSHIP_GRANTED_BY_INVITATION,
            )
            _refuse_unproven_address(identity, None if created else membership, identity.email or str(user_id))
            if not created:
                await self._require_an_owner_remains(
                    membership, organization_id=organization_id, new_role=role, new_status=ACTIVE_MEMBERSHIP_STATUS
                )
                workspace_ids = await self.workspace_rows.lock_in_organization(organization_id)
                membership = await self._update_membership(
                    membership,
                    {
                        "role": role,
                        "status": ACTIVE_MEMBERSHIP_STATUS,
                        "granted_through": MEMBERSHIP_GRANTED_BY_INVITATION,
                    },
                )
                await self._require_membership_listener().organization_member_changed(membership, workspace_ids)
            assignments = await self._drop_vanished_workspace_assignments(organization, list(workspaces))
            await self._apply_workspace_assignments(user_id=user_id, assignments=assignments)
            await ensure_attribution_user(self.db, user_id=str(user_id), alias=identity.email)
            await self.users.move_active_organization([user_id], organization_id)
            return AdmittedMember(created=created, member_id=membership.id)

    async def _suspend_membership(
        self,
        membership: OrganizationMember,
        update_data: dict[str, str],
        *,
        reason: MembershipEndedReason,
    ) -> OrganizationMember:
        """Every write of ``suspended`` goes through here so the reason is required; a refusal by
        the holder replaces an earlier reason.
        """
        recorded = membership.ended_reason
        if reason == MEMBERSHIP_INVITATION_DECLINED or recorded is None:
            recorded = reason
        return await self._update_membership(
            membership, {**update_data, "status": "suspended", "ended_reason": recorded}
        )

    async def _update_membership(
        self, membership: OrganizationMember, update_data: dict[str, str | None]
    ) -> OrganizationMember:
        was_manager = membership.status == "active" and membership.role in MANAGEMENT_ROLES
        if update_data.get("status", membership.status) == ACTIVE_MEMBERSHIP_STATUS:
            update_data = {**update_data, "ended_reason": None}
        updated = await self.members.update_membership(membership, update_data)
        if updated.status == "suspended":
            await self._move_off_ended_membership(updated)
            await self._tell_listener_workspaces_lost(updated, only_inherited=False)
        elif was_manager and updated.status == "active" and updated.role not in MANAGEMENT_ROLES:
            await self._tell_listener_workspaces_lost(updated, only_inherited=True)
        return updated

    async def _tell_listener_workspaces_lost(self, membership: OrganizationMember, *, only_inherited: bool) -> None:
        """Ending a membership takes every workspace of the organization; losing a management role
        takes only the ones the role alone reached.
        """
        if self._membership_listener is None or self._uow is None:
            return
        async with self._uow:
            workspace_ids = await self.workspace_rows.get_ids_by_organization(membership.organization_id)
            if only_inherited:
                kept = set(
                    await self.workspaces.get_workspace_ids_for_user(
                        user_id=membership.user_id, organization_id=membership.organization_id
                    )
                )
                workspace_ids = [workspace_id for workspace_id in workspace_ids if workspace_id not in kept]
                for member in await self.workspaces.get_by_workspaces_and_user(kept, membership.user_id):
                    if member.status == "active" and member.role == "viewer":
                        await self._membership_listener.member_role_changed(member)
            if workspace_ids:
                await self._membership_listener.member_lost_workspaces(membership.user_id, workspace_ids)

    async def _move_off_ended_membership(self, membership: OrganizationMember) -> None:
        """Cleared rather than moved because this cannot ask whether another membership admits the
        identity; resolving their context chooses the next one.
        """
        identity = await self.users.get(membership.user_id)
        if identity is None or identity.active_organization_id != membership.organization_id:
            return
        await self.users.set_active_organization(identity, None)

    async def update_active_organization_member_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
        request: ActiveOrganizationMemberUpdateRequest,
        sso_enforcement: SsoEnforcement,
    ) -> ActiveOrganizationMemberPublic:
        """Role only: status results from an act; a role this organization's enforcement refuses
        also ends the member's live session.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        target = await self.members.get_by_id_and_organization(organization_member_id, organization.id)
        if target is None:
            raise OrganizationMemberNotFoundError(organization_member_id)

        # ``exclude_unset`` keeps an explicit ``null``, and the column is NOT NULL, so a null means
        # "leave this alone" and is dropped.
        update_data = {key: value for key, value in request.model_dump(exclude_unset=True).items() if value is not None}
        target = await self._validate_membership_update(
            actor_membership=actor_membership,
            target_membership=target,
            update_data=update_data,
            organization_id=organization.id,
        )
        async with self._require_unit_of_work():
            # Match app-key issuance's identity-before-workspace lock order.
            await self.users.lock(target.user_id)
            workspace_ids = await self.workspace_rows.lock_in_organization(organization.id)
            updated = await self._update_membership(target, dict(update_data))
            target_user = await self.users.get(updated.user_id)
            if target_user is None:
                raise OrganizationMemberNotFoundError(organization_member_id)
            await self._require_membership_listener().organization_member_changed(updated, workspace_ids)
            # Inside the block so the change and the revocation commit together.
            await sso_enforcement.revoke_refused_sessions(organization=organization)

        live = await live_attribution_user_ids(self.db, [str(target_user.id)])
        return self._to_member_public(updated, target_user, live=live, reveal_reason=True)

    async def restore_active_organization_member_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
        sso_enforcement: SsoEnforcement,
    ) -> ActiveOrganizationMemberPublic:
        """Only an owner or admin removal is an admin's to undo; a holder's refusal or a withdrawn
        offer needs a new invite.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        target = await self.members.get_by_id_and_organization(organization_member_id, organization.id)
        if target is None:
            raise OrganizationMemberNotFoundError(organization_member_id)

        target = await self._validate_membership_update(
            actor_membership=actor_membership,
            target_membership=target,
            update_data={"status": ACTIVE_MEMBERSHIP_STATUS},
            organization_id=organization.id,
        )
        # The validation re-read this row under the organization lock, so its status and reason are
        # the committed ones: a refusal and a restore racing must not both pass.
        if target.status != ACTIVE_MEMBERSHIP_STATUS and target.ended_reason != MEMBERSHIP_REMOVED_BY_ADMIN:
            raise SuspendedMembershipNeedsInvitationError

        # The validation holds the organization lock and only a block's commit ends the transaction,
        # so every answering path opens one.
        async with self._require_unit_of_work():
            if target.status != ACTIVE_MEMBERSHIP_STATUS:
                target = await self._restore_membership(
                    target, organization=organization, sso_enforcement=sso_enforcement
                )
            member_user = await self.users.get(target.user_id)
            if member_user is None:
                raise OrganizationMemberNotFoundError(organization_member_id)
            live = await live_attribution_user_ids(self.db, [str(member_user.id)])
        return self._to_member_public(target, member_user, live=live, reveal_reason=True)

    async def _restore_membership(
        self,
        membership: OrganizationMember,
        *,
        organization: Organization,
        sso_enforcement: SsoEnforcement,
    ) -> OrganizationMember:
        """The organization's lock must already be held; this takes the identity lock then workspace
        locks, the order every membership write takes.
        """
        async with self._require_unit_of_work():
            identity = await self.users.get_locked(membership.user_id)
            if identity is None:
                raise OrganizationMemberNotFoundError(membership.id)
            if not identity.is_active:
                raise OrganizationMemberDeactivatedError(identity.email or str(identity.id))
            workspace_ids = await self.workspace_rows.lock_in_organization(organization.id)
            updated = await self._update_membership(membership, {"status": ACTIVE_MEMBERSHIP_STATUS})
            await self._require_membership_listener().organization_member_changed(updated, workspace_ids)
            # Inside the block so the change and the revocation commit together.
            await sso_enforcement.revoke_refused_sessions(organization=organization)
        return updated

    async def remove_active_organization_member_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
    ) -> None:
        """Suspension, not deletion: the row is what every historical attribution resolves through."""
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        target = await self.members.get_by_id_and_organization(organization_member_id, organization.id)
        if target is None:
            raise OrganizationMemberNotFoundError(organization_member_id)

        target = await self._validate_membership_update(
            actor_membership=actor_membership,
            target_membership=target,
            update_data={"status": "suspended"},
            organization_id=organization.id,
        )

        async with self._require_unit_of_work():
            await self.users.lock(target.user_id)
            workspace_ids = await self.workspace_rows.lock_in_organization(organization.id)
            updated = await self._suspend_membership(target, {}, reason=_admin_ended_reason(target.status))
            await self._require_membership_listener().organization_member_changed(updated, workspace_ids)

    async def _validate_membership_update(
        self,
        *,
        actor_membership: OrganizationMember,
        target_membership: OrganizationMember,
        update_data: dict[str, str],
        organization_id: uuid.UUID,
        target_role_counts: bool = True,
    ) -> OrganizationMember:
        """An admin cannot act on or make an owner and the last active owner cannot be demoted or
        deactivated; both memberships are re-read under the lock.
        """
        await self.organizations.lock(organization_id)
        actor = await self.members.get_by_id_and_organization(actor_membership.id, organization_id, refresh=True)
        if actor is None or actor.status != "active":
            raise NotAuthorizedError(
                f"Identity {actor_membership.user_id} has no active membership in this organization"
            )
        self._enforce_management_role(actor)
        actor_membership = actor
        current = await self.members.get_by_id_and_organization(target_membership.id, organization_id, refresh=True)
        if current is None:
            raise OrganizationMemberNotFoundError(target_membership.id)
        target_membership = current

        new_role = update_data.get("role", target_membership.role)
        new_status = update_data.get("status", target_membership.status)

        if target_role_counts and actor_membership.role != "owner" and target_membership.role == "owner":
            raise MembershipUpdateError("Only organization owners can modify owner memberships")

        # Narrower than the platform, whose guard lets an admin promote anyone to owner; narrowing
        # can be widened later, escalation cannot be undone.
        if actor_membership.role != "owner" and new_role == "owner":
            raise MembershipUpdateError("Only organization owners can grant the owner role")

        await self._require_an_owner_remains(
            target_membership, organization_id=organization_id, new_role=new_role, new_status=new_status
        )
        return target_membership

    async def _require_an_owner_remains(
        self,
        membership: OrganizationMember,
        *,
        organization_id: uuid.UUID,
        new_role: str,
        new_status: str,
    ) -> None:
        """Callers must hold the organization's row lock: this counts active owners and the caller
        then writes, with no unique index behind the count.
        """
        target_is_active_owner = membership.role == "owner" and membership.status == "active"
        if target_is_active_owner and (new_role != "owner" or new_status != "active"):
            if await self.members.count_active_owners(organization_id) <= 1:
                raise MembershipUpdateError("An organization must keep at least one active owner")

    @staticmethod
    def _to_member_public(
        membership: OrganizationMember,
        user: User,
        *,
        live: set[str],
        placements: list[tuple[WorkspaceMember, Workspace]] | None = None,
        ceilings: dict[str, MemberCeilingPublic] | None = None,
        spend: MemberAttributionPublic | None = None,
        reveal_reason: bool = False,
    ) -> ActiveOrganizationMemberPublic:
        """``reveal_reason`` is the caller's answer to whether they manage the organization; why a
        membership ended is for managers only.
        """
        attribution_user_id = str(user.id)
        by_membership = ceilings or {}
        return ActiveOrganizationMemberPublic(
            organization_member_id=membership.id,
            user_id=user.id,
            attribution_user_id=attribution_user_id if attribution_user_id in live else None,
            email=user.email,
            is_sso_account=is_organization_connection_provider(user.oauth_provider),
            full_name=user.full_name,
            avatar_face=user.avatar_face,
            role=membership.role,
            status=membership.status,
            ended_reason=(
                _published_reason(membership.ended_reason)
                if reveal_reason and membership.status in ENDED_STATUSES
                else None
            ),
            created_at=membership.created_at,
            updated_at=membership.updated_at,
            workspaces=[
                MemberWorkspacePlacementPublic(
                    workspace_id=workspace.id,
                    workspace_name=workspace.name,
                    workspace_member_id=workspace_membership.id,
                    role=workspace_membership.role,
                    ceiling=by_membership.get(str(workspace_membership.id)),
                )
                for workspace_membership, workspace in (placements or [])
            ],
            attribution=spend,
        )


def _published_reason(stored: str | None) -> MembershipEndedReason | None:
    """A row written before a reason was retired reads as null rather than as a value the generated
    client has no case for.
    """
    return stored if stored in MEMBERSHIP_ENDED_REASONS else None


def sso_blocks_membership(
    *,
    organization: Organization,
    membership: OrganizationMember,
    is_linked: bool,
    is_deployment_operator: bool,
) -> bool:
    """Callers must resolve both facts rather than infer them; the break-glass exception holds only
    while its account is still an active owner.
    """
    return organization.sso_required and sso_would_block_membership(
        organization=organization,
        membership=membership,
        is_linked=is_linked,
        is_deployment_operator=is_deployment_operator,
    )


def sso_would_block_membership(
    *,
    organization: Organization,
    membership: OrganizationMember,
    is_linked: bool,
    is_deployment_operator: bool,
) -> bool:
    """The rule without the switch, which a preflight reports before enforcement is on."""
    return _sso_would_block(
        is_deployment_operator=is_deployment_operator,
        is_linked=is_linked,
        break_glass=_break_glass_holds(break_glass_user_id=organization.sso_break_glass_user_id, membership=membership),
    )


def _break_glass_holds(*, break_glass_user_id: uuid.UUID | None, membership: OrganizationMember) -> bool:
    return (
        break_glass_user_id == membership.user_id
        and membership.role == OWNER_ROLE
        and membership.status == ACTIVE_MEMBERSHIP_STATUS
    )


def _sso_would_block_joining(
    *,
    settings: SsoSettings,
    is_deployment_operator: bool,
    is_linked: bool,
    role: str,
    user_id: uuid.UUID,
) -> bool:
    return _sso_would_block(
        is_deployment_operator=is_deployment_operator,
        is_linked=is_linked,
        break_glass=settings.break_glass_user_id == user_id and role == OWNER_ROLE,
    )


def _sso_would_block(*, is_deployment_operator: bool, is_linked: bool, break_glass: bool) -> bool:
    if is_deployment_operator or break_glass:
        return False
    return not is_linked


__all__ = [
    "OrganizationService",
    "SignupRegistration",
    "SignInDestination",
    "sso_blocks_membership",
    "sso_would_block_membership",
]
