"""A method acting for a caller never trusts an organization the request names, and another tenant's
ID answers not-found so IDs cannot be probed.
"""

import asyncio
import hashlib
import re
import secrets
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from fastapi import BackgroundTasks
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.address_proof import address_values
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, database_refusal, describe_database_error
from gateway.core.email_domains import email_domain
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyConflictError, TenancyNotFoundError, TenancyValidationError
from gateway.exceptions.identity_exceptions import BlockedEmailError, TermsNotAcceptedError
from gateway.exceptions.organizations_exceptions import (
    DefaultOrganizationDeletionError,
    InvitationAlreadyPendingError,
    InvitationAlreadyUsedError,
    InvitationClosedError,
    InvitationExpiredError,
    InvitationNotFoundError,
    InvitationPasswordNotAcceptedError,
    InvitedMembershipNeedsAcceptanceError,
    LastOrganizationError,
    MembershipUpdateError,
    NoActiveOrganizationError,
    NotAuthorizedError,
    OrganizationHoldsVectorStoresError,
    OrganizationInUseError,
    OrganizationMemberAddressUnprovenError,
    OrganizationMemberAddressUnresolvedError,
    OrganizationMemberAlreadyExistsError,
    OrganizationMemberDeactivatedError,
    OrganizationMemberDomainClaimedError,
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
from gateway.models.identity import AddressAuthority, is_organization_connection_provider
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
    AcceptedMembershipPublic,
    AcceptInvitationResultPublic,
    ActiveOrganizationMemberPublic,
    ActiveOrganizationMembersPublic,
    ActiveOrganizationMemberUpdateRequest,
    BulkInvitationFailurePublic,
    BulkInviteOrganizationMembersRequest,
    BulkInviteOrganizationMembersResultPublic,
    CallerIdentityPublic,
    CallerOrganizationMembershipPublic,
    CallerOrganizationMembershipsPublic,
    CallerWorkspaceMembershipPublic,
    CallerWorkspacePublic,
    Invitation,
    InvitationNextStep,
    InvitationPreviewPublic,
    InvitationWayIn,
    InviteOrganizationMemberRequest,
    InviteOrganizationMemberResultPublic,
    MemberAttributionPublic,
    MemberCeilingPublic,
    MemberPendingWorkspacePublic,
    MembershipEndedReason,
    MemberWorkspacePlacementPublic,
    Organization,
    OrganizationCreateRequest,
    OrganizationDomainRole,
    OrganizationMember,
    OrganizationMemberRole,
    OrganizationMembershipContextPublic,
    OrganizationPublic,
    PendingOrganizationInvitationPublic,
    PendingOrganizationInvitationsPublic,
    SignInMeans,
    User,
    Workspace,
    WorkspaceAssignmentRequest,
    WorkspaceMember,
    WorkspaceMemberUpdate,
    WorkspacePublic,
    WorkspacesPublic,
)
from gateway.models.vector_stores import VECTOR_STORE_WORKSPACE_FK
from gateway.ports.growth_signal_port import GrowthAction, GrowthSignalPort
from gateway.repositories.organizations import BootstrapMarkerRepository
from gateway.repositories.organizations.organization_invitation_repository import (
    OrganizationInvitationRepository,
)
from gateway.repositories.tenancy import (
    InvitationRepository,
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
from gateway.services.mail import Mailer

if TYPE_CHECKING:
    from gateway.services.identity import DeploymentAdministrationAccess

# ``provisioning_service`` reaches nothing in this module, so this import direction is safe;
# ``tests/unit/test_service_module_imports.py`` pins it.
from gateway.services.organizations import (
    AdmittedMember,
    BlockedAddresses,
    BootstrapOperatorMarker,
    InvitationMailLimit,
    MembershipListener,
    SsoEnforcement,
)
from gateway.services.password_service import hash_password_async
from gateway.services.secret_box import secret_box_configured
from gateway.services.tenancy.email_address import validated_email as _validated_email
from gateway.services.tenancy.invitation_email import render_invitation_email
from gateway.services.tenancy.password_policy import validate_new_password
from gateway.services.tenancy.provisioning_service import (
    DEFAULT_ORGANIZATION_SLUG,
    DEFAULT_WORKSPACE_NAME,
    load_bootstrap_identity,
    password_claims_deployment,
)
from gateway.types.client_origin import ClientOrigin


def _shaped_addresses(raw: list[str]) -> set[str]:
    shaped: set[str] = set()
    for value in raw:
        try:
            shaped.add(_validated_email(value))
        except TenancyValidationError:
            continue
    return shaped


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


def _ways_in(settings: "InvitationClaimSettings") -> list[InvitationWayIn]:
    ways: list[InvitationWayIn] = []
    if settings.sign_in_providers:
        ways.append("provider")
    if settings.can_deliver_links:
        ways.append("password_reset")
    return ways


def _invitation_outcome(
    means: SignInMeans, *, may_set_password: bool, settings: "InvitationClaimSettings"
) -> tuple[InvitationNextStep, list[InvitationWayIn]]:
    """``verify_email`` cannot be answered without ``password_reset``, because both read
    ``can_deliver_links``, which needs a transport that delivers.
    """
    if may_set_password:
        step = InvitationNextStep.SET_PASSWORD
    elif means.completes_sign_in:
        step = InvitationNextStep.SIGN_IN
    elif means is SignInMeans.UNVERIFIED_PASSWORD and settings.can_deliver_links:
        step = InvitationNextStep.VERIFY_EMAIL
    else:
        step = InvitationNextStep.USE_ANOTHER_WAY_IN
    return step, _ways_in(settings) if step.carries_ways_in else []


def _way_in_without_the_link(settings: "InvitationClaimSettings") -> str:
    phrases: dict[InvitationWayIn, str] = {
        "provider": "sign in with " + " or ".join(settings.sign_in_providers),
        "password_reset": 'choose a password with "Forgot your password?" on the sign-in screen',
    }
    ways = [phrases[way] for way in _ways_in(settings)]
    if not ways:
        return "ask whoever administers this gateway how to sign in"
    return ", or ".join(ways)


def _admin_ended_reason(previous_status: str) -> MembershipEndedReason:
    """An admin's suspension of a membership still waiting on an unanswered invitation is a
    withdrawal of the offer, not a removal, whichever endpoint reached it.
    """
    if previous_status == ACTIVE_MEMBERSHIP_STATUS:
        return MEMBERSHIP_REMOVED_BY_ADMIN
    return MEMBERSHIP_INVITATION_REVOKED


def _may_share_accept_link(*, operator: bool, open_signup: bool) -> bool:
    """The unsent accept link accepts for the invitee when opened, and under ``open_signup`` anyone
    can create an organization, so only an operator gets it.
    """
    return operator or not open_signup


def _hash_invitation_token(token: str) -> str:
    """Only the SHA-256 hex is stored: a bearer-style secret in a queryable column is the same risk
    class as a password.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def _refuse_unproven_address(target: User, membership: OrganizationMember | None, email: str) -> None:
    """An identity verified but not proved carries a password its first organization's admins could
    have chosen, so admitting it elsewhere hands them access.
    """
    if membership is None and target.email_verified_at is not None and target.email_proven_at is None:
        raise OrganizationMemberAddressUnprovenError(email)


async def _report_invitations(
    growth: GrowthSignalPort | None,
    background_tasks: BackgroundTasks | None,
    *,
    user: User,
    organization: Organization,
    role: str,
    count: int,
) -> None:
    if growth is None or background_tasks is None:
        return
    for _ in range(count):
        await growth.record_action(
            background_tasks=background_tasks,
            action=GrowthAction.MEMBER_INVITED,
            user_id=user.id,
            email=user.email,
            organization_id=organization.id,
            details={"role": role},
        )


def _invitation_accept_path(token: str) -> str:
    """Left relative where the deployment does not know its own address, so emailing is gated on
    ``Mailer.can_deliver_links``.
    """
    return f"/accept-invitation#token={token}"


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


_BULK_INVITE_MAIL_CONCURRENCY = 5


@dataclass(frozen=True, slots=True)
class InvitationClaimSettings:
    terms_url: str | None
    sign_in_providers: tuple[str, ...] = ()
    can_deliver_links: bool = False


@dataclass(frozen=True, slots=True)
class InvitationAcceptance:
    result: AcceptInvitationResultPublic
    claimed: User | None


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
        self.invitations = InvitationRepository(db)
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

    async def sso_refuses_membership(self, *, membership: OrganizationMember, is_linked: bool, user: User) -> bool:
        """Settings are read here because a caller deciding under a lock resolved the organization
        before taking it, so the instance holds stale state.
        """
        settings = await self.organizations.sso_settings(membership.organization_id)
        if settings is None or not settings.required:
            return False
        return _sso_would_block(
            is_deployment_operator=await self.is_deployment_operator(user),
            is_linked=is_linked,
            break_glass=_break_glass_holds(break_glass_user_id=settings.break_glass_user_id, membership=membership),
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
            # An explicit None is kept: it returns the organization to the default.
            updated = await self.organizations.update_organization(organization, {"private_inference_enabled": enabled})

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
        invitation_by_member = await self.invitations.get_current_by_organization_members(
            membership.id for membership, _ in rows if membership.status == "invited"
        )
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
                    invitation=invitation_by_member.get(membership.id),
                    placements=placements.get(member_user.id, []),
                    ceilings=ceilings,
                    spend=spend.get(str(member_user.id)),
                    reveal_reason=manages,
                )
                for membership, member_user in rows
            ],
            count=count,
        )

    async def _require_workspaces_in_organization(
        self,
        organization: Organization,
        assignments: list[WorkspaceAssignmentRequest],
    ) -> None:
        if not assignments:
            return
        requested = {assignment.workspace_id for assignment in assignments}
        found = {
            workspace.id
            for workspace in await WorkspaceRepository(self.db).get_by_ids(requested)
            if workspace.organization_id == organization.id
        }
        missing = requested - found
        if missing:
            raise WorkspaceNotFoundError(next(iter(sorted(missing, key=str))))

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

    async def invite_active_organization_member_for_user(
        self,
        *,
        user: User,
        request: InviteOrganizationMemberRequest,
        config: GatewayConfig,
        mail_limit: InvitationMailLimit,
        blocked_addresses: BlockedAddresses,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> InviteOrganizationMemberResultPublic:
        """The membership lands ``invited`` and only ``accept_invitation`` flips it; an expired
        unaccepted invitation is superseded via the revive branch.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        email = _validated_email(request.email)
        assignments = request.workspace_assignments or []
        await self._require_workspaces_in_organization(organization, assignments)

        if actor_membership.role != "owner" and request.role == "owner":
            raise MembershipUpdateError("Only organization owners can grant the owner role")
        # Before the commit, so a failed read cannot leave a committed invitation unmailed.
        operator = await self.is_deployment_operator(user)
        share_link = _may_share_accept_link(operator=operator, open_signup=config.open_signup)

        try:
            async with self._require_unit_of_work():
                # Inside the block, so the blocklist lock lasts until the invitation commits.
                if await blocked_addresses.blocked_among([email]):
                    raise BlockedEmailError(email)
                invitation, membership, token = await self._stage_invitation(
                    user=user,
                    operator=operator,
                    organization=organization,
                    actor_membership=actor_membership,
                    email=email,
                    role=request.role,
                    assignments=assignments,
                    config=config,
                )
        except IntegrityError:
            # Concurrent invites of one address: the unique index on (organization, user) picks the
            # winner and the loser reports a conflict, not a 500.
            raise OrganizationMemberAlreadyExistsError(email) from None

        result = await self._mail_invitation(
            mailer=Mailer(config),
            user=user,
            organization=organization,
            invitation=invitation,
            membership=membership,
            token=token,
            config=config,
            mail_limit=mail_limit,
            share_link=share_link,
        )
        # Last, so nothing an adapter does can stand between a committed invitation and its email.
        await _report_invitations(
            growth, background_tasks, user=user, organization=organization, role=request.role, count=1
        )
        return result

    async def invite_active_organization_members_for_user(
        self,
        *,
        user: User,
        request: BulkInviteOrganizationMembersRequest,
        config: GatewayConfig,
        mail_limit: InvitationMailLimit,
        blocked_addresses: BlockedAddresses,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> BulkInviteOrganizationMembersResultPublic:
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        assignments = request.workspace_assignments or []
        await self._require_workspaces_in_organization(organization, assignments)
        if actor_membership.role != "owner" and request.role == "owner":
            raise MembershipUpdateError("Only organization owners can grant the owner role")

        operator = await self.is_deployment_operator(user)
        share_link = _may_share_accept_link(operator=operator, open_signup=config.open_signup)
        staged: list[tuple[Invitation, OrganizationMember, str]] = []
        failed: list[BulkInvitationFailurePublic] = []
        seen: set[str] = set()
        async with self._require_unit_of_work():
            blocked = await blocked_addresses.blocked_among(_shaped_addresses(request.emails))
            for raw in request.emails:
                try:
                    email = _validated_email(raw)
                    if email in seen:
                        failed.append(
                            BulkInvitationFailurePublic(email=raw, detail=f"{email} is listed more than once")
                        )
                        continue
                    seen.add(email)
                    if email in blocked:
                        raise BlockedEmailError(email)
                    # A savepoint, not a rollback, which would expire every instance loaded so far.
                    async with self.db.begin_nested():
                        staged.append(
                            await self._stage_invitation(
                                user=user,
                                operator=operator,
                                organization=organization,
                                actor_membership=actor_membership,
                                email=email,
                                role=request.role,
                                assignments=assignments,
                                config=config,
                            )
                        )
                except IntegrityError:
                    failed.append(
                        BulkInvitationFailurePublic(
                            email=raw, detail=str(OrganizationMemberAlreadyExistsError(raw.strip()))
                        )
                    )
                except (TenancyConflictError, TenancyValidationError) as exc:
                    failed.append(BulkInvitationFailurePublic(email=raw, detail=str(exc), code=exc.error_code))

        mailer = Mailer(config)
        limit = asyncio.Semaphore(_BULK_INVITE_MAIL_CONCURRENCY)

        async def mail(
            invitation: Invitation, membership: OrganizationMember, token: str
        ) -> InviteOrganizationMemberResultPublic:
            async with limit:
                return await self._mail_invitation(
                    mailer=mailer,
                    user=user,
                    organization=organization,
                    invitation=invitation,
                    membership=membership,
                    token=token,
                    config=config,
                    mail_limit=mail_limit,
                    share_link=share_link,
                )

        invited = await asyncio.gather(*(mail(*one) for one in staged))
        await _report_invitations(
            growth, background_tasks, user=user, organization=organization, role=request.role, count=len(staged)
        )
        return BulkInviteOrganizationMembersResultPublic(invited=list(invited), failed=failed)

    async def _stage_invitation(
        self,
        *,
        user: User,
        operator: bool,
        organization: Organization,
        actor_membership: OrganizationMember,
        email: str,
        role: OrganizationMemberRole,
        assignments: list[WorkspaceAssignmentRequest],
        config: GatewayConfig,
    ) -> tuple[Invitation, OrganizationMember, str]:
        if not operator:
            await self._refuse_address_at_domain_proven_elsewhere(email, organization)
        target = await self._identity_for_address(email, organization)

        # Locked before the status check because two concurrent invites to one suspended membership
        # could each mint a pending invitation.
        await self.organizations.lock(organization.id)
        membership = await self.members.get_by_organization_and_user(organization.id, target.id)
        if membership is not None and membership.status == "active":
            raise OrganizationMemberAlreadyExistsError(email)
        _refuse_unproven_address(target, membership, email)
        if membership is not None and membership.status == "invited":
            # Expiry is lazy: a link nobody opened stays `pending` past its ``expires_at``, so the
            # timestamp is rechecked here, not the stored status.
            pending = await self.invitations.get_pending_by_organization_members([membership.id])
            now = datetime.now(UTC)
            if any(invitation.expires_at >= now for invitation in pending):
                raise InvitationAlreadyPendingError(email)
            for stale in pending:
                await self.invitations.update_status(stale, {"status": "expired"})

        if membership is None:
            membership = await self.members.create_membership(
                organization_id=organization.id,
                user_id=target.id,
                role=role,
                status="invited",
                granted_through=MEMBERSHIP_GRANTED_BY_INVITATION,
            )
        else:
            # Reviving a suspended or lapsed membership: the role offered last time no longer
            # decides who may offer a new one, but the role being granted still does.
            membership = await self._validate_membership_update(
                actor_membership=actor_membership,
                target_membership=membership,
                update_data={"role": role, "status": "invited"},
                organization_id=organization.id,
                target_role_counts=False,
            )
            membership = await self._update_membership(
                membership,
                {"role": role, "status": "invited", "granted_through": MEMBERSHIP_GRANTED_BY_INVITATION},
            )

        token = secrets.token_urlsafe(32)
        expires_at = datetime.now(UTC) + timedelta(hours=config.invitation_expiry_hours)
        invitation = await self.invitations.create_invitation(
            organization_id=organization.id,
            organization_member_id=membership.id,
            email=email,
            invited_by_user_id=user.id,
            token_hash=_hash_invitation_token(token),
            workspace_assignments=[assignment.model_dump(mode="json") for assignment in assignments],
            expires_at=expires_at,
        )
        return invitation, membership, token

    async def _mail_invitation(
        self,
        *,
        mailer: Mailer,
        user: User,
        organization: Organization,
        invitation: Invitation,
        membership: OrganizationMember,
        token: str,
        config: GatewayConfig,
        mail_limit: InvitationMailLimit,
        share_link: bool,
    ) -> InviteOrganizationMemberResultPublic:
        """The link is returned to the inviter only when the email did not go out, so an admin
        cannot open a delivered link as the invitee.
        """
        email = invitation.email
        accept_link = mailer.link(_invitation_accept_path(token))
        mail_sent = False
        mail_limited = False
        # ``can_deliver_links`` is false for a relative link or a transport that only shows the
        # operator the message; this is the degrading branch.
        if mailer.can_deliver_links:
            mail_limited = not await mail_limit.admit(organization.id, email)
        if mailer.can_deliver_links and not mail_limited:
            delivery = await mailer.send(
                to=email,
                message=render_invitation_email(
                    organization_name=organization.name,
                    inviter_name=user.full_name,
                    inviter_email=user.email,
                    role=membership.role,
                    accept_link=accept_link,
                    expiry_hours=config.invitation_expiry_hours,
                    asset_root=mailer.asset_root,
                ),
            )
            mail_sent = delivery.delivered

        return InviteOrganizationMemberResultPublic(
            invitation_id=invitation.id,
            organization_member_id=membership.id,
            email=email,
            role=membership.role,
            mail_sent=mail_sent,
            mail_limited=mail_limited,
            accept_link=None if mail_sent or not share_link else accept_link,
            expires_at=invitation.expires_at,
            created_at=invitation.created_at,
        )

    async def _resolve_pending_invitation(
        self, token: str
    ) -> tuple[Invitation, OrganizationMember, Organization, User]:
        """An unknown or foreign token collapses into one ``InvitationNotFoundError``."""
        invitation = await self.invitations.get_by_token_hash(_hash_invitation_token(token))
        if invitation is None:
            raise InvitationNotFoundError

        if invitation.status == "expired":
            raise InvitationExpiredError
        if invitation.status != "pending":
            raise InvitationAlreadyUsedError

        if invitation.expires_at < datetime.now(UTC):
            await self.invitations.update_status(invitation, {"status": "expired"})
            await self.db.commit()
            raise InvitationExpiredError

        membership = await self.members.get(invitation.organization_member_id)
        organization = await self.organizations.get(invitation.organization_id)
        if membership is None or organization is None:
            raise InvitationNotFoundError
        # A pending row on a membership that has left `invited` is a stale link, and accepting it
        # would undo whatever moved the membership on.
        if membership.status != "invited":
            raise InvitationAlreadyUsedError
        invitee = await self.users.get(membership.user_id)
        if invitee is None or not invitee.is_active:
            raise InvitationAlreadyUsedError
        return invitation, membership, organization, invitee

    async def _invitee_is_claimable(self, invitee: User | None, organization_id: uuid.UUID) -> bool:
        """An identity another organization holds a live membership for is refused, or any admin
        could claim the account; ended memberships do not count.
        """
        if invitee is None or not invitee.is_active or invitee.sign_in_means is not SignInMeans.NONE:
            return False
        elsewhere = [m for m in await self.members.get_by_user(invitee.id) if m.organization_id != organization_id]
        if any(membership.status == "active" for membership in elsewhere):
            return False
        invited = [membership.id for membership in elsewhere if membership.status == "invited"]
        now = datetime.now(UTC)
        pending = await self.invitations.get_pending_by_organization_members(invited)
        return not any(invitation.expires_at >= now for invitation in pending)

    async def get_invitation_preview(self, token: str, *, claims: InvitationClaimSettings) -> InvitationPreviewPublic:
        """Only said to someone holding this invitation, which already names the address, so it
        widens nothing signup's enumeration-safety protects.
        """
        invitation, membership, organization, invitee = await self._resolve_pending_invitation(token)
        next_step, ways_in = _invitation_outcome(
            invitee.sign_in_means,
            may_set_password=await self._invitee_is_claimable(invitee, organization.id),
            settings=claims,
        )
        return InvitationPreviewPublic(
            email=invitation.email,
            organization_name=organization.name,
            role=membership.role,
            expires_at=invitation.expires_at,
            next_step=next_step,
            ways_in=ways_in,
        )

    async def accept_invitation(
        self,
        token: str,
        *,
        claims: InvitationClaimSettings,
        blocked_addresses: BlockedAddresses,
        password: str | None = None,
        full_name: str | None = None,
        terms_accepted: bool = False,
        ip_consent: bool = False,
        origin: ClientOrigin | None = None,
    ) -> InvitationAcceptance:
        """``password`` is accepted only where ``_invitee_is_claimable`` allows, so a link can claim
        an unclaimed seat and never take over an account.
        A first password with ``ip_consent`` records consent to storing ``origin``'s address.
        """
        if password is not None:
            # Before the lookup, so a policy refusal says nothing about the token.
            validate_new_password(password)
            if claims.terms_url is not None and not terms_accepted:
                raise TermsNotAcceptedError
        pending, _, organization, _ = await self._resolve_pending_invitation(token)
        if await blocked_addresses.blocked_among([pending.email]):
            raise BlockedEmailError(pending.email)
        hashed_password = None if password is None else await hash_password_async(password)
        # Locked then re-resolved, or two concurrent accepts of one token would hit
        # ``uq_workspace_member_workspace_user`` as an uncaught ``IntegrityError``.
        await self.organizations.lock(organization.id)
        invitation, membership, organization, invitee = await self._resolve_pending_invitation(token)
        claimed_identity: User | None = None
        if hashed_password is not None:
            if not await self._invitee_is_claimable(invitee, organization.id):
                raise InvitationPasswordNotAcceptedError(_way_in_without_the_link(claims))
            if await self.sso_refuses_membership(membership=membership, is_linked=False, user=invitee):
                raise InvitationPasswordNotAcceptedError("sign in through this organization's own connection")
            now = datetime.now(UTC)
            values: dict[str, str | datetime | None] = {
                "full_name": invitee.full_name or (full_name or "").strip() or None,
                **address_values(AddressAuthority.ORGANIZATION, now=now),
            }
            if terms_accepted:
                values["terms_accepted_at"] = now
            if ip_consent and origin is not None:
                values.update(origin.consent_values(now))
            # The check above only supplies the message; this conditional write decides, in the same
            # commit as the membership.
            claimed = await self.users.claim_first_password(
                invitee.id,
                hashed_password=hashed_password,
                require_unverified=True,
                values=values,
            )
            if not claimed:
                await self.db.rollback()
                raise InvitationPasswordNotAcceptedError(_way_in_without_the_link(claims))
            # The claim was a conditional UPDATE the session did not see, so the row is re-read.
            claimed_identity = await self.users.reload(invitee)
        else:
            name = (full_name or "").strip()
            if name and not invitee.full_name and await self._invitee_is_claimable(invitee, organization.id):
                # Signup locks the identity, not the organization, so it can commit a name during
                # the await above; the conditional write decides and an existing name wins.
                await self.users.set_full_name_if_unset(invitee, name)
        accepted = await self._resolve_invitation_to_active_membership(
            invitation, membership, organization, blocked_addresses
        )
        # This link is spent, so no later call may choose a password through it.
        next_step, ways_in = _invitation_outcome(
            (claimed_identity or invitee).sign_in_means, may_set_password=False, settings=claims
        )
        return InvitationAcceptance(
            result=AcceptInvitationResultPublic(
                organization_name=accepted.organization_name,
                role=accepted.role,
                next_step=next_step,
                ways_in=ways_in,
            ),
            claimed=claimed_identity,
        )

    async def _resolve_invitation_to_active_membership(
        self,
        invitation: Invitation,
        membership: OrganizationMember,
        organization: Organization,
        blocked_addresses: BlockedAddresses,
    ) -> AcceptedMembershipPublic:
        """Shared by token accept and inbox accept; callers take the organization lock first, and
        every workspace is locked before writing.
        """
        async with self._require_unit_of_work():
            if await blocked_addresses.blocked_among([invitation.email]):
                raise BlockedEmailError(invitation.email)
            await self.workspace_rows.lock_in_organization(organization.id)
            await self.invitations.update_status(invitation, {"status": "accepted"})
            membership = await self._update_membership(membership, {"status": "active"})
            assignments = [
                WorkspaceAssignmentRequest.model_validate(assignment) for assignment in invitation.workspace_assignments
            ]
            # Workspaces deleted since invite time are dropped, not refused, since a 404 would leak
            # a workspace id to an unauthenticated caller.
            assignments = await self._drop_vanished_workspace_assignments(organization, assignments)
            await self._apply_workspace_assignments(user_id=membership.user_id, assignments=assignments)
            await ensure_attribution_user(self.db, user_id=str(membership.user_id), alias=invitation.email)

        return AcceptedMembershipPublic(organization_name=organization.name, role=membership.role)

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

    async def list_pending_organization_invitations_for_user(
        self,
        *,
        user: User,
        skip: int = 0,
        limit: int = 100,
    ) -> PendingOrganizationInvitationsPublic:
        """No token here, unlike ``/v1/invitations/*``: the caller is already authenticated as the
        addressee and the membership's ``user_id`` scopes the query.
        """
        rows, count = await self.invitations.get_live_pending_for_user_with_context(
            user.id,
            now=datetime.now(UTC),
            skip=skip,
            limit=limit,
        )
        return PendingOrganizationInvitationsPublic(
            data=[
                PendingOrganizationInvitationPublic(
                    organization_member_id=membership.id,
                    invitation_id=invitation.id,
                    organization_id=organization.id,
                    organization_name=organization.name,
                    email=invitation.email,
                    role=membership.role,
                    expires_at=invitation.expires_at,
                    created_at=invitation.created_at,
                )
                for invitation, membership, organization in rows
            ],
            count=count,
        )

    async def _resolve_own_pending_invitation(
        self,
        user: User,
        organization_member_id: uuid.UUID,
    ) -> tuple[Invitation, OrganizationMember, Organization]:
        """A membership that is not the caller's, or in the wrong state, collapses into
        ``InvitationNotFoundError`` so a 404 cannot probe other tenants' rosters.
        """
        membership = await self.members.get_by_id_and_user(organization_member_id, user.id)
        if membership is None or membership.status != "invited":
            raise InvitationNotFoundError(organization_member_id)

        pending = await self.invitations.get_pending_by_organization_members([membership.id])
        if not pending:
            raise InvitationNotFoundError(organization_member_id)

        # At most one is pending per membership by a service-layer invariant that is not a database
        # constraint, so this takes the newest rather than trusting it.
        now = datetime.now(UTC)
        live = sorted(
            (invitation for invitation in pending if invitation.expires_at >= now),
            key=lambda invitation: (invitation.created_at, invitation.id),
            reverse=True,
        )
        if not live:
            # Every row here is past its deadline and sat `pending` only because expiry is lazy;
            # recorded now so the roster stops offering a revoke for a dead link.
            for lapsed in pending:
                await self.invitations.update_status(lapsed, {"status": "expired"})
            await self.db.commit()
            raise InvitationExpiredError

        organization = await self.organizations.get(membership.organization_id)
        if organization is None:
            raise InvitationNotFoundError(organization_member_id)
        return live[0], membership, organization

    async def accept_pending_membership_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
        blocked_addresses: BlockedAddresses,
    ) -> AcceptedMembershipPublic:
        """Takes the organization's lock before the resolve, as ``accept_invitation`` does, to
        serialize against the other accept route and revokes.
        """
        already = await self._accepted_result_if_active(user, organization_member_id)
        if already is not None:
            return already

        # Resolved once to learn which organization to lock, then again under it; the second answer
        # is what this acts on.
        pending, _, organization = await self._resolve_own_pending_invitation(user, organization_member_id)
        if await blocked_addresses.blocked_among([pending.email]):
            raise BlockedEmailError(pending.email)
        await self.organizations.lock(organization.id)
        # Re-asked under the lock: the accept this one duplicates may have committed since the check
        # above, and without this the loser gets the 404 the check exists to avoid.
        already = await self._accepted_result_if_active(user, organization_member_id)
        if already is not None:
            return already
        invitation, membership, organization = await self._resolve_own_pending_invitation(user, organization_member_id)
        return await self._resolve_invitation_to_active_membership(
            invitation, membership, organization, blocked_addresses
        )

    async def _accepted_result_if_active(
        self,
        user: User,
        organization_member_id: uuid.UUID,
    ) -> AcceptedMembershipPublic | None:
        membership = await self.members.get_by_id_and_user(organization_member_id, user.id)
        if membership is None or membership.status != "active":
            return None
        organization = await self.organizations.get(membership.organization_id)
        if organization is None:
            return None
        return AcceptedMembershipPublic(organization_name=organization.name, role=membership.role)

    async def decline_pending_membership_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
    ) -> None:
        """Suspending, not deleting, makes the decline stick, because the emailed link is a separate
        credential that would otherwise undo it.
        """
        _, _, organization = await self._resolve_own_pending_invitation(user, organization_member_id)
        async with self._require_unit_of_work():
            # Locked before the resolve, matching accept, or a decline and a concurrent accept could
            # both pass their pending check and leave whichever state committed last.
            await self.organizations.lock(organization.id)
            _, membership, _ = await self._resolve_own_pending_invitation(user, organization_member_id)

            await self._suspend_membership(membership, {}, reason=MEMBERSHIP_INVITATION_DECLINED)

    async def revoke_organization_member_invitation_for_user(
        self,
        *,
        user: User,
        invitation_id: uuid.UUID,
    ) -> None:
        """Goes through ``_validate_membership_update`` so an admin cannot suspend a pending owner-
        role invitation.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        async with self._require_unit_of_work():
            # Locked before the invitation is read because accept_invitation holds this lock, so
            # this never overwrites an accepted membership back to suspended.
            await self.organizations.lock(organization.id)

            invitation, membership = await self._open_invitation(invitation_id, organization)
            # Only a membership still waiting on this invitation is suspended with it; one that
            # became active another way keeps its access.
            suspended = membership if membership is not None and membership.status == "invited" else None
            if suspended is not None:
                suspended = await self._validate_membership_update(
                    actor_membership=actor_membership,
                    target_membership=suspended,
                    update_data={"status": "suspended"},
                    organization_id=organization.id,
                )
            await self.invitations.update_status(invitation, {"status": "cancelled"})
            if suspended is not None:
                await self._suspend_membership(suspended, {}, reason=MEMBERSHIP_INVITATION_REVOKED)

    async def _open_invitation(
        self, invitation_id: uuid.UUID, organization: Organization
    ) -> tuple[Invitation, OrganizationMember | None]:
        """A pending invitation, or an expired one its membership is still waiting on, since the
        roster lists that row as invited.
        """
        invitation = await self.invitations.get(invitation_id)
        if invitation is None or invitation.organization_id != organization.id:
            raise InvitationNotFoundError(invitation_id)
        if invitation.status not in ("pending", "expired"):
            raise InvitationClosedError(invitation.status)
        membership = await self.members.get_by_id_and_organization(invitation.organization_member_id, organization.id)
        if invitation.status == "expired":
            current = (
                (await self.invitations.get_current_by_organization_members([membership.id])).get(membership.id)
                if membership is not None and membership.status == "invited"
                else None
            )
            if current is None or current.id != invitation.id:
                raise InvitationClosedError(invitation.status)
        return invitation, membership

    async def reissue_organization_member_invitation_for_user(
        self,
        *,
        user: User,
        invitation_id: uuid.UUID,
        config: GatewayConfig,
        mail_limit: InvitationMailLimit,
        blocked_addresses: BlockedAddresses,
    ) -> InviteOrganizationMemberResultPublic:
        """The old link stops working and the new one gets a full ``invitation_expiry_hours``; under
        ``open_signup`` only a deployment operator is handed it.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        token = secrets.token_urlsafe(32)
        async with self._require_unit_of_work():
            # The lock accept_invitation and revoke take, so a reissue lands wholly before or after
            # either.
            await self.organizations.lock(organization.id)
            invitation, membership = await self._open_invitation(invitation_id, organization)
            if membership is None or membership.status != "invited":
                raise InvitationClosedError("cancelled")
            membership = await self._validate_membership_update(
                actor_membership=actor_membership,
                target_membership=membership,
                update_data={},
                organization_id=organization.id,
            )
            invitee = await self.users.get(membership.user_id)
            if invitee is None or not invitee.is_active:
                raise OrganizationMemberDeactivatedError(invitation.email)
            if await blocked_addresses.blocked_among([invitation.email]):
                raise BlockedEmailError(invitation.email)
            operator = await self.is_deployment_operator(user)
            if not operator:
                await self._refuse_address_at_domain_proven_elsewhere(invitation.email, organization)
            invitation = await self.invitations.update_status(
                invitation,
                {
                    "status": "pending",
                    "token_hash": _hash_invitation_token(token),
                    "expires_at": datetime.now(UTC) + timedelta(hours=config.invitation_expiry_hours),
                    "invited_by_user_id": user.id,
                },
            )

        return await self._mail_invitation(
            mailer=Mailer(config),
            user=user,
            organization=organization,
            invitation=invitation,
            membership=membership,
            token=token,
            config=config,
            mail_limit=mail_limit,
            share_link=_may_share_accept_link(operator=operator, open_signup=config.open_signup),
        )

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
        """A pending invitation on an active or suspended membership is a working link that would
        undo a removal, decline or revoke.
        """
        was_manager = membership.status == "active" and membership.role in MANAGEMENT_ROLES
        if update_data.get("status", membership.status) == ACTIVE_MEMBERSHIP_STATUS:
            update_data = {**update_data, "ended_reason": None}
        updated = await self.members.update_membership(membership, update_data)
        if updated.status != "invited":
            pending = await self.invitations.get_pending_by_organization_members([updated.id])
            for invitation in pending:
                await self.invitations.update_status(invitation, {"status": "cancelled"})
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

    async def _refuse_address_at_domain_proven_elsewhere(self, email: str, organization: Organization) -> None:
        """A proven domain is its organization's to admit from, so no other organization may roster
        one of its addresses.
        """
        domain = email_domain(email)
        if domain is None:
            return
        claim = await self.domains.get_verified_by_domain(domain)
        if claim is None or claim.organization_id == organization.id or claim.proof_expired(now=datetime.now(UTC)):
            return
        raise OrganizationMemberDomainClaimedError(email)

    async def _identity_for_address(self, email: str, organization: Organization) -> User:
        """Created with ``try_create`` and read back on a conflict, so two organizations adding the
        same new address at once land on one identity.
        """
        target = await self.users.get_by_email(email)
        if target is None:
            target = await self.users.try_create(
                email=email, full_name=None, active_organization_id=organization.id
            ) or await self.users.get_by_email(email)
            if target is None:
                raise OrganizationMemberAddressUnresolvedError(email)
        if not target.is_active:
            raise OrganizationMemberDeactivatedError(email)
        return target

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
        invitation = None
        if updated.status == "invited":
            invitation = (await self.invitations.get_current_by_organization_members([updated.id])).get(updated.id)
        return self._to_member_public(updated, target_user, live=live, invitation=invitation, reveal_reason=True)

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
        if target.status != ACTIVE_MEMBERSHIP_STATUS:
            if target.status == "invited":
                raise InvitedMembershipNeedsAcceptanceError
            if target.ended_reason != MEMBERSHIP_REMOVED_BY_ADMIN:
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
        """Suspension, not deletion: the row is what every historical attribution resolves through.
        An invited membership's pending invitation is closed in the same transaction.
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
        invitation: Invitation | None = None,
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
            invitation_id=invitation.id if invitation is not None else None,
            invitation_expires_at=invitation.expires_at if invitation is not None else None,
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
            pending_workspaces=_pending_workspaces(invitation),
            attribution=spend,
        )


def _pending_workspaces(invitation: Invitation | None) -> list[MemberPendingWorkspacePublic]:
    pending: list[MemberPendingWorkspacePublic] = []
    for assignment in invitation.workspace_assignments if invitation is not None else []:
        try:
            workspace_id = uuid.UUID(str(assignment.get("workspace_id")))
        except ValueError:
            continue
        pending.append(MemberPendingWorkspacePublic(workspace_id=workspace_id, role=assignment.get("role", "member")))
    return pending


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
    "InvitationAcceptance",
    "InvitationClaimSettings",
    "OrganizationService",
    "SignupRegistration",
    "SignInDestination",
    "sso_blocks_membership",
    "sso_would_block_membership",
]
