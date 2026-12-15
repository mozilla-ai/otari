"""This module resolves a caller's active organization and manages organizations and their members.

A method that acts for a caller never trusts an organization that the request names.
It acts in the caller's active organization, or in one it reaches through the caller's own membership.
An ID that names another tenant's row answers not-found, so a caller cannot probe which IDs exist.

A deployment can hold more than one organization.
Creating, listing and switching organizations therefore belong here rather than in an overlay.
An organization is deleted only while it holds no usage, because usage history must keep pointing at its organization.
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

# The name first boot gives an organization's workspace, reused so a created
# organization's first workspace is the same thing rather than a near-copy.
# ``provisioning_service`` reaches nothing in this module (its one edge back
# into the tenancy graph is a function-local import), so this direction of the
# dependency is the safe one; ``tests/unit/test_service_module_imports.py``
# pins it.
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
from gateway.types.signup_origin import SignupOrigin


def _shaped_addresses(raw: list[str]) -> set[str]:
    """The addresses in ``raw`` that pass the shape check, normalized; the loop reports the rest."""
    shaped: set[str] = set()
    for value in raw:
        try:
            shaped.add(_validated_email(value))
        except TenancyValidationError:
            continue
    return shaped


def _validated_organization_name(name: str | None) -> str:
    """Reject a name that is blank once trimmed, rather than substituting one.

    ``min_length=1`` on the request admits a single space, and the fallback this
    replaced then stored the literal "Organization", renaming the organization to
    something the caller never asked for. ``workspace_service`` already refuses
    the same input, so the two agree now.
    """
    trimmed = (name or "").strip()
    if not trimmed:
        raise OrganizationNameRequiredError
    if _has_control_characters(trimmed):
        raise OrganizationNameInvalidError
    return trimmed


# Control characters, and the Unicode line and paragraph separators, which break a line without being one.
_LINE_BREAKING_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def _has_control_characters(text: str) -> bool:
    return any(unicodedata.category(character) in _LINE_BREAKING_CATEGORIES for character in text)


def _single_line(text: str) -> str:
    """The text on one line: each control character or separator a space, and runs of spaces collapsed."""
    spaced = "".join(" " if unicodedata.category(c) in _LINE_BREAKING_CATEGORIES else c for c in text)
    return " ".join(spaced.split())


def _ways_in(settings: "InvitationClaimSettings") -> list[InvitationWayIn]:
    """What an invitee whose link may not set a password can do instead, on this deployment."""
    ways: list[InvitationWayIn] = []
    if settings.sign_in_providers:
        ways.append("provider")
    if settings.can_deliver_links:
        ways.append("password_reset")
    return ways


def _invitation_outcome(
    means: SignInMeans, *, may_set_password: bool, settings: "InvitationClaimSettings"
) -> tuple[InvitationNextStep, list[InvitationWayIn]]:
    """What an invitee carrying these credentials does to get in, and the ways in that step names.

    Pairing the two here is what holds the step's promise about them: ``verify_email``
    cannot be answered without ``password_reset`` beside it, because both read
    ``can_deliver_links``.

    NOTE: ``verify_email`` needs a transport that delivers, not merely one that is
    configured, because a verification link the mailbox never saw is no way in.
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
    """The refusal's wording, so it never names a way in the accept page does not offer."""
    phrases: dict[InvitationWayIn, str] = {
        "provider": "sign in with " + " or ".join(settings.sign_in_providers),
        "password_reset": 'choose a password with "Forgot your password?" on the sign-in screen',
    }
    ways = [phrases[way] for way in _ways_in(settings)]
    if not ways:
        return "ask whoever administers this gateway how to sign in"
    return ", or ".join(ways)


def _admin_ended_reason(previous_status: str) -> MembershipEndedReason:
    """The reason an admin's suspension of a membership in this status records.

    A membership its holder had joined is a removal. One still waiting on an
    invitation nobody answered is a withdrawal of that offer, whichever endpoint
    the admin reached it through.
    """
    if previous_status == ACTIVE_MEMBERSHIP_STATUS:
        return MEMBERSHIP_REMOVED_BY_ADMIN
    return MEMBERSHIP_INVITATION_REVOKED


def _may_share_accept_link(*, operator: bool, open_signup: bool) -> bool:
    """Whether the response hands a caller the unsent accept link, which accepts for the invitee when opened.

    Where ``open_signup`` is on, anyone can create an organization, so only a deployment operator may.
    """
    return operator or not open_signup


def _hash_invitation_token(token: str) -> str:
    """SHA-256 hex of an invitation token; only the hash is ever stored.

    Same reasoning as ``dashboard_session_service.hash_session_token``: a
    bearer-style secret sitting in a queryable column is the same risk class
    as a password, so it is hashed at rest and compared by hash.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def _refuse_unproven_address(target: User, membership: OrganizationMember | None, email: str) -> None:
    """Refuse admitting an identity whose address only another organization recorded.

    An identity verified but not proved (``email_proven_at`` is null) carries a password
    its first organization's admins could have chosen, so a second organization admitting
    it would hand them that organization's access. One this organization already holds a
    membership for, in any status, is left alone.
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
    """Report ``count`` committed invitations to ``role``, one per address, when there is somewhere to report them."""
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
    """The dashboard path an accept link points at.

    Made absolute by ``Mailer.link`` when the deployment knows its own address,
    and left relative otherwise: still a valid link an operator can share and a
    browser already on this dashboard can follow, just not one that means
    anything outside a browser, which is why sending it by email is gated on
    ``Mailer.can_deliver_links`` rather than on this.
    """
    return f"/accept-invitation#token={token}"


# Everything a slug may not carry, collapsed to one separator. Lowercase ASCII
# alphanumerics survive; a name written in a script with none of them reduces to
# nothing, which is what ``_SLUG_FALLBACK_STEM`` is for.
_SLUG_SEPARATORS = re.compile(r"[^a-z0-9]+")
# How much of the name the stem keeps. The column holds 255, so this is not a
# storage bound: it keeps a 200-character name from producing a slug nobody can
# read or repeat, and leaves the suffix room.
_SLUG_STEM_LIMIT = 64
_SLUG_FALLBACK_STEM = "organization"


def _generated_slug(name: str) -> str:
    """Derive a unique-by-construction slug from an organization's name.

    The platform's own slug shape, ``{stem}-{suffix}``, and the suffix is what
    makes the *name* free to repeat: two teams on one deployment may both call
    an organization "Research", and a rename deliberately leaves the slug where
    it was, so deriving a slug from the name alone would make the name unique by
    accident and a rename a conflict.

    The suffix also means this can never produce ``default``, the slug
    ``provisioning_service`` adopts on first boot: a created organization is
    therefore never mistaken for the provisioned one.
    """
    stem = _SLUG_SEPARATORS.sub("-", name.lower()).strip("-")[:_SLUG_STEM_LIMIT].strip("-")
    return f"{stem or _SLUG_FALLBACK_STEM}-{secrets.token_hex(4)}"


# What ``_default_organization_name`` wraps its subject in, and how much of the
# column that leaves. ``Organization.name`` holds 255 and both possible subjects
# reach it on their own (``SignupRequest.full_name`` is capped at 255, and so is
# an address), so an untruncated name overflows the column and fails the flush on
# a signup that is otherwise perfectly valid.
_DEFAULT_ORGANIZATION_NAME_SUFFIX = "'s organization"
_DEFAULT_ORGANIZATION_SUBJECT_LIMIT = 255 - len(_DEFAULT_ORGANIZATION_NAME_SUFFIX)


def _default_organization_name(email: str, full_name: str | None) -> str:
    """What to call the organization a self-serve signup lands in.

    The platform's own wording, falling back to the address's local part when no
    name was given, because the alternative is every such organization sharing
    one name in a switcher that shows nothing else about them.

    Truncated to fit the column rather than validated against it: the subject is
    a name somebody typed about themselves, not a value with a contract, so a
    long one is shortened where refusing the signup over it would be absurd. The
    owner can rename the organization afterwards either way.
    """
    who = _single_line(full_name or "") or email.split("@", 1)[0]
    return f"{who[:_DEFAULT_ORGANIZATION_SUBJECT_LIMIT].strip()}{_DEFAULT_ORGANIZATION_NAME_SUFFIX}"


# The most workspaces a switcher seed carries. Above the repository's paging
# default so the common deployment is never truncated, and bounded so one
# unusually large organization cannot make every context read unbounded.
CALLER_WORKSPACE_LIMIT = 1000


# How many invitation emails a bulk invite sends at once.
_BULK_INVITE_MAIL_CONCURRENCY = 5


@dataclass(frozen=True, slots=True)
class InvitationClaimSettings:
    """What this deployment asks of, and offers, an invitee who chooses a first password from an invitation link.

    ``terms_url`` is the terms the deployment publishes, which that invitee accepts as signup's do.
    ``sign_in_providers`` (display names) and ``can_deliver_links`` say which other ways in a refusal can offer.
    """

    terms_url: str | None
    sign_in_providers: tuple[str, ...] = ()
    can_deliver_links: bool = False


@dataclass(frozen=True, slots=True)
class InvitationAcceptance:
    """What accepting an invitation by its link produced, and the identity it claimed, if it set a first password."""

    result: AcceptInvitationResultPublic
    claimed: User | None


@dataclass(frozen=True, slots=True)
class SignupRegistration:
    """Holds the identity a signup resolves to, and whether that signup created it."""

    identity: User
    created: bool


# Roles that may change a workspace's resources, such as minting their own key in
# it: everything but "viewer", which is read-only.
_CONTRIBUTOR_ROLES = frozenset({"owner", "admin", "member"})
_READ_ONLY_DETAIL = "Viewers have read-only access to this workspace"


def _blocks_for(user: User, enforcement: SsoEnforcement) -> Callable[[Organization], Awaitable[bool]]:
    """Bind the enforcement question to one person, for a resolver that walks their organizations."""

    async def blocks(organization: Organization) -> bool:
        return await enforcement.blocks_membership(user=user, organization=organization)

    return blocks


@dataclass(frozen=True)
class SignInDestination:
    """The organization a fresh session acts in, and why it may act in none.

    ``refused_everywhere`` is true only where the account holds a live membership and every one of
    them refused it, which is a refusal to report rather than a dashboard to open.
    """

    organization_id: uuid.UUID | None
    refused_everywhere: bool


# What a default-workspace grant absorbs: a database refusal, contention on the workspace row
# included, and a listener's own not-found, which is a workspace default naming a budget that is
# gone. Neither is a reason to refuse the admission the grant completes.
_GRANT_REFUSALS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, TenancyNotFoundError)


PRIVATE_INFERENCE_OFF_DETAIL = "Private inference is turned off for this organization"
PRIVATE_INFERENCE_GUARDED_DETAIL = (
    "This organization requires guardrails, which cannot run on requests Otari cannot read. "
    "An owner or admin can allow private inference anyway in the organization's settings."
)


class OrganizationService:
    """Business logic for the organization surface."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        membership_listener: MembershipListener | None,
        uow: UnitOfWork | None = None,
        max_api_key_lifetime_days: int | None = None,
    ):
        """Build the service on a session.

        A service that changes workspace membership needs a listener and a Unit of Work over the same session,
        because the listener writes through that Unit of Work's open block. A read-only service needs neither.
        ``max_api_key_lifetime_days`` is the deployment's setting, which the caller's context reports.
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
        self.domains = OrganizationDomainRepository(db)

    # ------------------------------------------------------------------
    # Context resolution and authorization
    # ------------------------------------------------------------------

    def _deployment_access(self) -> "DeploymentAdministrationAccess":
        """Build the reader that says whether a caller operates the whole deployment.

        NOTE: The import is function-local because the identity domain imports this
        package, so a module-scope edge back to it would be a cycle.
        """
        from gateway.services.identity import DeploymentAdministrationAccess  # noqa: PLC0415

        return DeploymentAdministrationAccess(
            self.users, self.members, BootstrapOperatorMarker(BootstrapMarkerRepository(self.db))
        )

    async def bootstrap_operator_id(self) -> uuid.UUID | None:
        """Return the id of the identity first-boot provisioning made the deployment's operator, or None."""
        bootstrap = await load_bootstrap_identity(self.db)
        return None if bootstrap is None else bootstrap.id

    async def sso_refuses_joining(
        self, *, organization_id: uuid.UUID, is_linked: bool, role: OrganizationMemberRole, user: User
    ) -> bool:
        """Whether this organization's SSO enforcement refuses this person joining it as ``role``.

        The same rule as for a membership that exists, asked of somebody who holds none yet.
        ``is_linked`` is whether they hold a sign-in link to this organization's own connection,
        which the identity domain owns and this service cannot read.

        NOTE: The settings are read here. A caller deciding this under a lock resolved the
        organization before taking it, and the instance holds whatever was true then.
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
        """Whether the deployment's own administration admits this caller across every organization.

        Delegated rather than re-derived, so this and the gate on the deployment-wide routers cannot
        come to disagree about who holds that authority.
        """
        return await self._deployment_access().has_administration_access(user)

    async def deployment_operator_ids(self, users: Iterable[User]) -> set[uuid.UUID]:
        """Which of ``users`` the deployment admits across every organization, in one lookup.

        The plural form, for deciding over several accounts without a lookup each.
        """
        return await self._deployment_access().administration_access_ids(users)

    async def require_user_in_organization(self, user_id: str, organization_id: uuid.UUID) -> None:
        """Refuse a write naming ``user_id`` unless it is a live user ``organization_id`` can name.

        Unknown ids are caught before the write: the column is a foreign key, so one
        would otherwise surface as an opaque 500 from the commit. Soft-deleted users
        cannot authenticate, so a row naming one would be dead on arrival. Another
        organization's user gets the same 404, so the write does not report which ids
        another organization holds.
        """
        if await get_active_user(self.db, user_id) is None or not await owned_by_organization(
            self.db, user_id, organization_id
        ):
            raise TenancyNotFoundError(f"User '{user_id}' not found")

    async def get_active_organization_for_user(self, user: User) -> Organization:
        """Return the organization the caller acts in, or a live membership where the pointer is stale.

        The pointer is taken as it stands, because whatever wrote it named an organization that
        admits the caller or named none.

        NOTE: A stale pointer falls back only to an organization that requires nothing of its own,
        because whether an organization requiring its own connection admits this caller is a
        question only the identity domain answers and this read cannot ask one. Somebody whose
        every membership requires one is refused here and resolves a destination at their next
        sign-in, which can ask.

        Reads only, so a page that reads the active organization changes nothing.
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
        """Whether the caller's membership of this organization is live."""
        return await self.members.get_active_by_organization_and_user(organization.id, user.id) is not None

    async def _live_active_organization(
        self,
        user: User,
        *,
        blocked: Callable[[Organization], Awaitable[bool]],
        repair: bool = False,
    ) -> Organization | None:
        """The organization the caller can act in, or ``None`` if there is none.

        The pointer while its membership is live and ``blocked`` admits it, and otherwise the
        caller's oldest live membership that ``blocked`` admits. ``repair`` stages the pointer
        onto whichever organization is returned.
        """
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
        """Where a fresh session acts, and whether every membership refused it.

        Stages the repaired pointer for the caller to commit with the session.

        NOTE: An absent organization has two causes a caller has to tell apart, which is why this
        does not answer with an id alone. An account that belongs to nowhere is refused nothing and
        signs in; an account every one of whose organizations refused it has nowhere to act and is
        better told so than signed in to an empty dashboard.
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
        """Return the caller's membership, refusing unless it may manage the organization."""
        membership = await self._require_active_membership(user, organization)
        self._enforce_management_role(membership)
        return membership

    async def manages_organization(self, *, user: User, organization: Organization) -> bool:
        """Whether the caller is an active owner or admin of the organization."""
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
        """Refuse a write the caller's roles do not allow, holding the workspace's lock unless ``revoking``.

        The lock lasts until the commit, so a removal from the workspace cannot
        land between this check and the write. A commit before the write
        releases it, so call this again after one. ``revoking`` (switching
        something off or deleting it) needs no lock and no active membership.
        """
        if not revoking:
            await self.lock_workspace(workspace_id)
        await self.require_workspace_contributor_access(
            user=user, organization_id=organization_id, workspace_id=workspace_id, membership_required=not revoking
        )

    async def hold_delegated_workspace_access(self, *, user_id: uuid.UUID, workspace_id: uuid.UUID) -> User:
        """Recheck a prior approval against today's identity and membership, independent of the active organization.

        Hold the identity and workspace through key issuance so deactivation or
        membership removal cannot race the delegated write.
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
        """Allow an organization owner/admin, or a caller who is a viewer neither of the organization nor here.

        The more restrictive of the two roles wins. Invitations have given
        organization viewers ``member`` in their workspaces, so letting the
        workspace role override would leave those viewers writable.

        ``membership_required`` also refuses a caller with no active membership
        here. Pass ``False`` only where losing the workspace should not stop
        the write, as when a removed member switches off or deletes their key.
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
        """Whether an identity is an active member of an organization."""
        return await self.members.get_active_by_organization_and_user(organization_id, user_id) is not None

    async def list_app_workspaces(
        self, *, user: User, search: str = "", skip: int = 0, limit: int = 50
    ) -> WorkspacesPublic:
        """List the caller's writable workspaces using the same two-level role rule as app approval."""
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

    async def has_live_membership(self, user_id: uuid.UUID) -> bool:
        """Whether an identity is an active member anywhere, or holds an invitation it can still accept.

        A revoked, declined or lapsed invitation leaves its identity behind, so
        the identity existing is not the same as anyone still wanting it here.

        Locks the memberships that answer until the caller's transaction ends,
        so a removal or revocation cannot land between this check and the write
        it admits. Call it inside that write's Unit of Work block.
        """
        if await self.members.get_first_active_for_user(user_id, lock=True) is not None:
            return True
        return await self.invitations.lock_live_pending_for_user(user_id, now=datetime.now(UTC))

    async def has_organization(self, organization_id: uuid.UUID) -> bool:
        """Return whether an organization with this ID exists."""
        return await self.organizations.get(organization_id) is not None

    async def get_organization_id_for_workspace(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        """Return the ID of the organization that owns a workspace, or None when the workspace does not exist."""
        return await self.workspace_rows.get_organization_id(workspace_id)

    async def billing_user_id(self, user_id: str | None) -> str:
        """Return the id of the billing user ``user_id`` names, creating it, or reviving it, when needed.

        No id names the shared ``default`` user, as a key minted without an owner bills to.
        """
        if user_id is None:
            return (await get_or_create_default_user(self.db)).user_id
        return (await get_or_create_attribution_user(self.db, user_id=user_id, alias=f"User {user_id}")).user_id

    async def lock_workspace(self, workspace_id: uuid.UUID) -> None:
        """Serialize this transaction against every other writer holding the workspace's row lock."""
        await self.workspace_rows.lock(workspace_id)

    async def lock_identity(self, user_id: uuid.UUID) -> None:
        """Serialize this transaction against every other writer holding the identity's row lock.

        Take it before ``has_live_membership``: an invitation accepted with a
        password writes the identity and then the membership, and locking them
        in the other order deadlocks against it.
        """
        await self.users.lock(user_id)

    async def get_organization_id_for_organization_member(
        self,
        organization_member_id: uuid.UUID,
    ) -> uuid.UUID | None:
        """Return the ID of the organization a membership belongs to, or None when the membership does not exist."""
        return await self.members.get_organization_id(organization_member_id)

    async def get_workspace_id_for_workspace_member(self, workspace_member_id: uuid.UUID) -> uuid.UUID | None:
        """Return the ID of the workspace a membership belongs to, or None when the membership does not exist."""
        return await self.workspaces.get_workspace_id(workspace_member_id)

    async def get_membership_ids(
        self, *, workspace_id: uuid.UUID, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> tuple[uuid.UUID | None, uuid.UUID | None]:
        """The IDs of a user's membership of a workspace and of its organization, whatever their status.

        Either is None when the user has no such membership.
        """
        workspace_member = await self.workspaces.get_by_workspace_and_user(workspace_id, user_id)
        organization_member = await self.members.get_by_organization_and_user(organization_id, user_id)
        return (
            None if workspace_member is None else workspace_member.id,
            None if organization_member is None else organization_member.id,
        )

    async def get_own_membership_ids(
        self, *, user: User, organization: Organization
    ) -> tuple[uuid.UUID, list[uuid.UUID]]:
        """The caller's active membership of an organization and of each of its workspaces they are active in.

        Refuses a caller with no active membership of the organization, whatever their role.
        """
        membership = await self._require_active_membership(user, organization)
        workspace_memberships, _ = await self.workspaces.get_workspaces_for_user(
            user_id=user.id, organization_id=organization.id, limit=CALLER_WORKSPACE_LIMIT
        )
        return membership.id, [one.id for one in workspace_memberships]

    async def get_workspace_ids_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """Return the ID of every workspace in an organization."""
        return await self.workspace_rows.get_ids_by_organization(organization_id)

    async def get_organization_member_ids(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """Return the ID of every membership in an organization, whatever its status."""
        return await self.members.get_ids_by_organization(organization_id)

    async def get_workspace_member_ids_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """Return the ID of every membership in an organization's workspaces, whatever its status."""
        return await self.workspaces.get_ids_by_organization(organization_id)

    async def page_active_workspace_member_ids(
        self, workspace_id: uuid.UUID, *, skip: int, limit: int
    ) -> tuple[list[uuid.UUID], int]:
        """Return a page of the IDs of a workspace's active memberships, plus how many there are.

        NOTE: callers must authorize the workspace themselves.
        This applies no organization predicate, so it answers for whichever workspace it is given.
        """
        return await self.workspaces.page_active_ids_for_workspace(workspace_id, skip=skip, limit=limit)

    async def _to_context(
        self,
        *,
        user: User,
        membership: OrganizationMember,
        organization: Organization,
        workspace_memberships: list[CallerWorkspaceMembershipPublic],
    ) -> OrganizationMembershipContextPublic:
        """Assemble the context, including the two facts that are not the tenant's own.

        Asynchronous, and an instance method rather than the static one it was,
        because ``deployment_operator`` is resolved through the same service
        ``/v1/admin/access`` asks rather than re-derived here; see the field's
        note on ``OrganizationMembershipContextPublic``.
        """
        return OrganizationMembershipContextPublic(
            organization_member_id=membership.id,
            role=membership.role,
            status=membership.status,
            organization=OrganizationPublic.model_validate(organization),
            workspace_memberships=workspace_memberships,
            caller=CallerIdentityPublic.of(user, claims_deployment=await password_claims_deployment(self.db, user)),
            deployment_operator=await self._deployment_access().has_administration_access(user),
            provider_key_encryption_available=secret_box_configured(),
            max_api_key_lifetime_days=self._max_api_key_lifetime_days,
        )

    async def _caller_workspace_memberships(
        self,
        *,
        user: User,
        organization: Organization,
    ) -> list[CallerWorkspaceMembershipPublic]:
        """The workspaces the caller belongs to, with the name and their role.

        Two queries rather than a join helper, reusing the repository methods the
        workspace surface already has. Only the caller's own memberships, so a
        shell can pick a default workspace without being handed a directory of
        the organization's workspaces: listing those is a separate, authorized
        read.
        """
        # Explicit limit, because the repository's default is 100 and this is a
        # switcher seed rather than a page: silently dropping the caller's 101st
        # workspace would hide it from every context the shell can select.
        memberships, _ = await self.workspaces.get_workspaces_for_user(
            user_id=user.id,
            organization_id=organization.id,
            limit=CALLER_WORKSPACE_LIMIT,
        )
        if not memberships:
            return []
        names = {
            workspace.id: workspace.name
            for workspace in await self.workspace_rows.get_by_ids([m.workspace_id for m in memberships])
        }
        return [
            CallerWorkspaceMembershipPublic(
                workspace_id=membership.workspace_id,
                name=names[membership.workspace_id],
                role=membership.role,
            )
            for membership in memberships
            if membership.workspace_id in names
        ]

    async def _resolve_active_organization(self, user: User, *, sso_enforcement: SsoEnforcement) -> Organization:
        """Resolve the caller's organization, repairing a stale pointer if it can.

        The reachable stale case is a membership that was suspended after the
        pointer was set: falling back to the caller's oldest live membership that
        admits them keeps the dashboard usable instead of refusing every page. A
        pointer at a *deleted* organization is not reachable, since a deletion
        clears every pointer into it first and the foreign key would refuse
        otherwise; the check survives for a database that arrived by another
        route.

        Unlike the platform this never provisions an organization as a fallback:
        first boot owns that (see `provisioning_service`), and every later
        identity is created inside the one that already exists. A caller with
        no live membership is refused as belonging to no organization, without
        naming the one the pointer still holds.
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
        """Return the caller's organization and their standing in it.

        NOTE: This repairs a stale pointer, so it never points the caller at an organization whose
        own enforcement refuses them.
        """
        organization = await self._resolve_active_organization(user, sso_enforcement=sso_enforcement)
        membership = await self._require_active_membership(user, organization)
        return await self._to_context(
            user=user,
            membership=membership,
            organization=organization,
            workspace_memberships=await self._caller_workspace_memberships(user=user, organization=organization),
        )

    # ------------------------------------------------------------------
    # The organization itself
    # ------------------------------------------------------------------

    async def create_organization_for_user(
        self,
        *,
        user: User,
        request: OrganizationCreateRequest,
        config: GatewayConfig,
    ) -> OrganizationPublic:
        """Create an organization owned by the caller, with a workspace to work in.

        Three rows, and each one answers a question that would otherwise have no
        answer. The **owner membership** is what makes the organization reachable
        at all, since every read here resolves through one; making the creator an
        owner rather than an admin is what ``_validate_membership_update``
        assumes when it refuses to leave an organization without one. The
        **workspace** is provisioned for the reason ``delete_workspace`` refuses
        to remove the last one: an organization without a workspace has no
        surface to hold a key, a budget or a usage row, and nothing else would
        provision one for an organization that already exists. Same name as first
        boot's, so the two are indistinguishable once created.

        Deliberately does **not** switch the caller into it. Creating and
        switching are two decisions (an operator may set up an organization for
        somebody else), and a create that silently moved the caller's active
        organization would change what every other page on their screen is
        looking at.

        No role check, because there is no organization to check a role in yet:
        this is not an action inside a tenant. Where ``open_signup`` is off,
        though, an identity whose every membership has ended (revoked, removed)
        would otherwise make itself a tenant by creating one, so the caller must
        already be an active member somewhere. That membership is locked until the creation commits, so a
        removal cannot land between the check and the new owner row.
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
                # Through the assignment path rather than a bare
                # ``WorkspaceMemberRepository.create``, so this is the same
                # create-member-then-materialize-defaults step every other
                # ``WorkspaceMember``-creating path takes. A no-op materialization on
                # a workspace this fresh, exactly as in
                # ``WorkspaceService.create_workspace``, and called anyway so there
                # is one such path rather than one plus an exception.
                await self._apply_workspace_assignments(
                    user_id=user.id,
                    assignments=[WorkspaceAssignmentRequest(workspace_id=workspace.id, role="owner")],
                )
        except IntegrityError:
            # The slug's unique index is the only one this unit of work can lose
            # to: the membership and the workspace are the first of their kind in
            # an organization that did not exist a statement ago.
            raise OrganizationSlugUnavailableError from None

        return OrganizationPublic.model_validate(organization)

    async def provision_signup_tenancy(self, *, email: str, full_name: str | None) -> SignupRegistration:
        """Create an identity with its own organization and workspace.

        If another registration holds the address first, nothing is created, and the result holds that identity.
        No role check applies, because no organization exists to hold a role until this returns.

        The writes run in a block of this service's Unit of Work, so they join a block the caller already holds.
        Signup holds one, so the registration commits with the password set on it.
        """
        async with self._require_unit_of_work():
            address = _validated_email(email)
            name = _default_organization_name(address, full_name)
            # The organization is created first, because every identity must name one.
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
        """Create an address-less account as a member of one existing organization.

        Unlike ``provision_signup_tenancy``, there is no address to match an existing account against,
        so this always creates a new identity, and it founds no organization of its own. It works in
        the admitting organization's default workspace instead.

        The writes run in a block of this service's Unit of Work, so they join a block the caller
        already holds.
        """
        async with self._require_unit_of_work():
            identity = await self.users.try_create(
                email=None,
                full_name=full_name,
                active_organization_id=organization_id,
            )
            assert identity is not None  # NOTE: a NULL address never conflicts, so this always succeeds.
            await self.members.create_membership(
                organization_id=organization_id,
                user_id=identity.id,
                role=default_role,
                granted_through=MEMBERSHIP_GRANTED_BY_CONNECTION,
            )
            # The request-plane owner, without which this account carries no attribution id and
            # could never be offered as the owner of a key.
            await ensure_attribution_user(self.db, user_id=str(identity.id), alias=full_name)
            await self.grant_default_workspace(user_id=identity.id, organization_id=organization_id, role=default_role)
            return identity

    async def grant_default_workspace(
        self, *, user_id: uuid.UUID, organization_id: uuid.UUID, role: OrganizationDomainRole
    ) -> None:
        """Grant the organization's default workspace to a member admitted without one named.

        A member with no workspace sits where ``delete_workspace`` refuses to leave an
        organization: no surface to hold a key, a budget or a usage row. Provisioning one
        takes the management authority a plain member has not got, so nobody but a manager
        could resolve it.

        Keyed on ``DEFAULT_WORKSPACE_NAME``, the name every path that provisions a workspace gives
        the first one, or else the organization's only workspace, whatever its name. An organization
        with several workspaces, none of that name, is granted nothing. A membership of that
        workspace the user already holds is set to the role named here and made active.

        Owns every failure of its own, the workspace lookup included, rather than passing one
        up, because the admission this completes matters more than the workspace it adds. Both
        statements run in one savepoint, so a refusal is discarded and logged while the
        admission around it still lands, leaving the member exactly where an organization with
        no workspace to grant leaves them. Without that, contending for the workspace row with
        another membership write would refuse the admission, and on the paths that admit
        somebody as they sign in it would refuse the sign-in. The lookup is inside the savepoint
        rather than merely inside the handler because a failed statement leaves the transaction
        around it unusable, so catching one outside a savepoint would trade a refused admission
        for a refused commit.

        NOTE: The caller must have just created an active organization membership, inside the
        open block the membership listener writes through.
        Nothing here proves either.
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
        """Settle the tenancy of an identity whose address is being claimed, before the claim is written.

        It acts only while the address is unproven, so at most once per identity: an address proven
        earlier that later loses its last membership is left without an organization on purpose, since
        a decline or a removal must not found a tenant at the next sign-in.

        ``replaces_unproven`` marks a proof of the mailbox taking over an unverified signup, whose chosen
        name came from whoever signed up rather than the owner.

        The identity is locked and asked again inside the block, so of two claims racing on it only the
        first founds an organization.

        Returns False, having opened no block, when there is nothing to settle. Otherwise True, after a
        block that commits, and so releases the identity's lock, when the caller holds none.
        """
        replaces_unproven = replaces_unproven and identity.email_verified_at is None
        unproven = identity.email_proven_at is None
        if not replaces_unproven and not (open_signup and unproven):
            return False
        assert identity.email is not None  # a claim is always by address
        async with self._require_unit_of_work():
            await self.users.lock(identity.id)
            if replaces_unproven:
                await self._forget_unproven_name(identity, address=identity.email, full_name=full_name)
            if not open_signup or not unproven or await self.has_live_membership(identity.id):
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
        """Stage ``full_name`` on the identity, and rename the organization its signup founded if it is alone there."""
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
        """Make the identity the owner of a fresh organization, with a workspace to work in."""
        await self.organizations.update_organization(organization, {"created_by_user_id": identity.id})
        await self.members.create_membership(
            organization_id=organization.id,
            user_id=identity.id,
            role="owner",
            granted_through=MEMBERSHIP_GRANTED_BY_FOUNDING,
        )
        # The request-plane owner, without which this identity could not hold a
        # key in the organization it owns.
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
        """List the organizations the caller belongs to, for a switcher to render.

        Active memberships only. An ``invited`` one is not somewhere the caller
        may act yet (``switch_active_organization_for_user`` would refuse it),
        and a ``suspended`` one is somewhere they no longer may, so offering
        either as a destination would be offering a refusal. ``blocked`` hides
        an organization whose own SSO enforcement refuses the caller.

        NOTE: ``blocked`` is applied before the page is cut, so ``count`` is the number of
        destinations the caller actually has and a page is short only at the end of the list. That
        is why the caller's own memberships are read in full rather than a page of them: the
        refusal is not a condition the database can express, and counting what it leaves means
        asking it of every membership. The set is the organizations one person belongs to, and
        ``blocked`` answers off the row in hand for any that require nothing of their own.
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
        """Point the caller's identity at another organization they belong to.

        Distinct from ``update_active_organization_for_user``, which renames the
        organization already pointed at. This writes
        ``users.active_organization_id`` and nothing else, which is what makes
        every workspace, key, budget and usage read follow: they all resolve
        their scope from that pointer rather than from the request.

        The membership is checked first and an absent one answers not-found
        rather than forbidden, so an id in another tenant's organization is
        indistinguishable from an id that was never issued. That is the same
        rule ``resolve_visible_workspace`` follows, and it is the whole of the
        tenant boundary on the one endpoint that names an organization.
        ``blocked`` refuses switching into an organization whose own SSO
        enforcement refuses the caller, with the same not-found answer.

        Switching to the organization already active is allowed and is a no-op
        write: a switcher that re-sent the current row should not have to be
        told off for it.
        """
        membership = await self.members.get_active_by_organization_and_user(organization_id, user.id)
        if membership is None:
            raise OrganizationNotFoundError(organization_id)
        organization = await self.organizations.get(organization_id)
        if organization is None:
            # Only reachable if the organization was deleted between the two
            # reads. Reported as the same not-found the membership check gives,
            # since from the caller's side it is the same answer.
            raise OrganizationNotFoundError(organization_id)
        if await blocked(organization):
            raise OrganizationNotFoundError(organization_id)

        await self.users.set_active_organization(user, organization.id)
        await self.db.commit()

        return await self._to_context(
            user=user,
            membership=membership,
            organization=organization,
            workspace_memberships=await self._caller_workspace_memberships(user=user, organization=organization),
        )

    async def update_active_organization_for_user(
        self,
        *,
        user: User,
        organization_name: str,
    ) -> OrganizationMembershipContextPublic:
        """Rename the caller's organization."""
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
            workspace_memberships=await self._caller_workspace_memberships(user=user, organization=updated),
        )

    async def set_private_inference_for_user(
        self,
        *,
        user: User,
        enabled: bool | None,
    ) -> OrganizationMembershipContextPublic:
        """Choose whether the caller's organization lets its members use private inference.

        Owners and admins only. ``None`` returns to the default, which
        allows it unless the organization mandates guardrails.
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
            workspace_memberships=await self._caller_workspace_memberships(user=user, organization=updated),
        )

    async def private_inference_refusal(self, *, organization_id: uuid.UUID, workspace_id: uuid.UUID) -> str | None:
        """Why the workspace may not use private inference, or ``None`` when it may.

        Otari cannot read a private request, so the organization's mandated
        guardrails cannot run on it. Where any is in effect for the workspace,
        private inference is off until an admin turns it on anyway. A mandate
        whose credential will not decrypt still counts, so the answer fails
        closed.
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
        """Delete the caller's organization, if nothing has been recorded against it, and move them out.

        Owners and admins only. Three refusals: the deployment's default
        organization, the caller's only organization, and an organization whose
        workspaces still hold keys, usage, aliases or policies. That last one is
        the database's answer rather than a count, as in ``delete_workspace``:
        those foreign keys are ON DELETE RESTRICT, and the rollback takes every
        write below back with it.

        ``user.active_organization_id`` has no ON DELETE action, so every identity
        pointed here is cleared first rather than moved: whether another
        organization admits each of them is a question this cannot ask, and
        resolving their context answers it under the rule that applies then.

        The caller moves into their oldest other membership that admits them,
        which is not always their oldest, and its context is returned.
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
                # Serializes this against the invariant checks that lock the same
                # row, and each workspace lock against a member joining it after
                # the listener's snapshot (see ``delete_workspace``).
                await self.organizations.lock(organization.id)
                pointed = await self.users.get_ids_by_active_organization(organization.id)
                # App-key issuance holds identity before workspace. Pointer moves
                # write identities too, so acquire those locks in the same order.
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
                # Cleared rather than moved to a chosen organization: nothing here can ask whether
                # one admits each identity, and resolving their context chooses under the rule.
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
            # As a workspace's delete reads it: the constraint PostgreSQL names, or on SQLite a look for stores.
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
            workspace_memberships=await self._caller_workspace_memberships(user=user, organization=destination),
        )

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------

    async def list_active_organization_members_for_user(
        self,
        *,
        user: User,
        skip: int = 0,
        limit: int = 100,
        search: str | None = None,
        ended: MembershipEndedReason | None = None,
    ) -> ActiveOrganizationMembersPublic:
        """List the organization's members. Any active member may read it.

        ``ended`` lists the memberships that ended that way instead of the current
        ones, and is refused to a caller who does not manage the organization, because
        each row says why the membership ended and a reason can name a person who
        refused an invitation.

        ``search`` narrows on name and email so a picker over these members can ask
        the server rather than filtering the page it was given (otari#1380).

        Raises:
            NotAuthorizedError: ``ended`` from a caller who does not manage.
        """
        organization = await self.get_active_organization_for_user(user)
        membership = await self._require_active_membership(user, organization)
        manages = membership.role in MANAGEMENT_ROLES
        if ended is not None:
            self._enforce_management_role(membership)

        rows, count = await self.members.get_by_organization_with_users(
            organization.id, skip=skip, limit=limit, search=search, ended=ended
        )
        # One query for the whole page rather than a lookup per row: this list is
        # the picker the dashboard builds its key-owner list from, so every row
        # needs to say whether it can own a key.
        live = await live_attribution_user_ids(self.db, [str(member_user.id) for _, member_user in rows])
        # Likewise for each invited row's invitation to revoke or reissue, expired
        # or not: one query for the page's invited memberships rather than one per row.
        invitation_by_member = await self.invitations.get_current_by_organization_members(
            membership.id for membership, _ in rows if membership.status == "invited"
        )
        # Where each member is and what they may spend there, for the page and
        # not per workspace: the roster used to fan a read out per workspace and
        # join the results in the browser (otari#1381).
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
        # Deployment-wide, so withheld rather than zeroed from a caller who does
        # not operate the deployment: `/api/v1/users` refuses them, and a zero
        # would read as a member who has spent nothing.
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
        """Refuse the whole request if an assignment names a workspace elsewhere.

        Checked before anything is written, so a foreign or unknown workspace id
        fails the request rather than silently dropping that one grant. A workspace
        in another organization is reported as not found, like everywhere else.
        """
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
        """Keep only the assignments whose workspace still exists in this organization.

        The accept counterpart to `_require_workspaces_in_organization`, and
        deliberately not the same behavior: an assignment parked on an
        invitation can be up to `invitation_expiry_hours` stale (a week by
        default) by the time the recipient follows the link, on a public
        endpoint with no operator present to correct anything. Raising there
        would leave the invitation permanently un-acceptable (nothing retries
        with a smaller set) and would name the missing workspace's id in the
        4xx body `_tenancy_error_handler` passes through verbatim, to a caller
        who has only ever held a token. Dropping the vanished assignment and
        applying the rest instead lands the invitee as a member with one
        grant missing, which an operator can restore from the workspace
        roster once they notice. Invite-time keeps the strict check: that
        caller is present in the same request to fix a bad workspace id.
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
        """Whether the organization's workspaces hold a vector store, read after a refused delete rolled back."""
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
        """Grant each assigned workspace, reviving a suspended membership.

        Deduplicated by workspace first, keeping the first role named for one, and
        every existing membership is resolved in one query, so a body naming N
        workspaces costs one lookup rather than N.
        `_require_workspaces_in_organization` already resolves the same set
        rather than the list.

        An existing membership is updated rather than skipped, as the platform's
        own assignment path does: a suspended row that is left alone would leave
        the member listed in a workspace they were just granted while still
        being refused everything in it. Reviving one is announced exactly as
        creating one is, because a revive is the only signal that the member
        is back. Gated on the row actually having been inactive: re-applying
        the same assignment to an already-active membership (a repeat
        invitation accept, say) is not a join, and announcing it would
        resurrect state an admin deliberately deleted. A role this grant
        changes is announced as the ordinary role edit announces it, so what a
        member holds in the workspace follows the role they now have.

        Every target workspace is locked (`WorkspaceRepository.lock`) before any
        membership is read, same as `WorkspaceService.add_member`, and in a
        stable order (`wanted` is walked sorted by id, not in insertion order)
        so two requests naming the same workspaces in different orders cannot
        deadlock each other. Reading under those locks is what makes the role
        comparison below sound: `WorkspaceService.update_member_role` holds the
        workspace lock alone, so a role edit can commit while this transaction
        holds the organization lock.
        """
        listener = self._require_membership_listener()
        members = WorkspaceMemberRepository(self.db)
        workspaces = WorkspaceRepository(self.db)
        wanted: dict[uuid.UUID, str] = {}
        for assignment in assignments:
            wanted.setdefault(assignment.workspace_id, assignment.role)

        for workspace_id in sorted(wanted, key=str):
            # Serialized against a concurrent `BudgetService.create_member_policy`
            # on this workspace; see `WorkspaceService.add_member`'s identical lock
            # for why.
            await workspaces.lock(workspace_id)
        # One IN query rather than one lookup per assignment: with the ceiling at
        # MAX_WORKSPACE_ASSIGNMENTS that is the difference between one round trip
        # and fifty inside a single request.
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
        """Invite an address to the caller's organization by email.

        The membership lands ``invited`` rather than ``active``: an
        ``Invitation`` row is created alongside it, and only
        ``accept_invitation`` (below) flips the pair to ``active``.
        Workspace assignments are parked on the invitation rather than applied
        now, for the same reason there is nothing yet to grant them to.

        Refuses an address that already holds an active membership, or one
        with a still-unexpired invitation pending: resending on purpose is
        ``reissue_organization_member_invitation_for_user``. An address whose invitation
        has expired unaccepted is not refused, though: this supersedes it
        directly through the same "revive a suspended membership" branch
        below that re-inviting a removed address already goes through, since
        without that a link nobody ever opened would dead-end every future
        invite to the same address with no way through but revoke-then-invite.

        With ``growth``, the invitation is reported as ``MEMBER_INVITED`` once
        it commits.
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
                # Inside the block, so the blocklist lock it holds lasts until the invitation commits.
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
            # Two admins inviting the same address at once: the unique index on
            # (organization, user) decides which racer's insert wins, and the
            # loser reports the conflict rather than a 500. The row lock taken
            # in `_stage_invitation` is what actually decides the
            # invited-vs-suspended-vs-active question this branch answers;
            # `Invitation.organization_member_id` itself carries no uniqueness
            # (see its own comment on the model), since a membership can be
            # invited, revoked, and re-invited more than once over its life.
            # The Unit of Work rolled back on the way out.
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
        """Invite several addresses to the caller's organization at once.

        Each address goes through the same checks as a single invite, inside its
        own savepoint, so one that is refused (already a member, say) is reported
        in ``failed`` and does not stop the rest. The invitations commit together
        and the emails then go out concurrently, so every result still carries
        whether its own email was sent. With ``growth``, each address invited is
        reported as ``MEMBER_INVITED`` once the batch commits.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        assignments = request.workspace_assignments or []
        await self._require_workspaces_in_organization(organization, assignments)
        if actor_membership.role != "owner" and request.role == "owner":
            raise MembershipUpdateError("Only organization owners can grant the owner role")

        # Before the commit, and once, since the emails go out concurrently on one session.
        operator = await self.is_deployment_operator(user)
        share_link = _may_share_accept_link(operator=operator, open_signup=config.open_signup)
        staged: list[tuple[Invitation, OrganizationMember, str]] = []
        failed: list[BulkInvitationFailurePublic] = []
        seen: set[str] = set()
        async with self._require_unit_of_work():
            # One lookup for the whole batch, inside the block, so the blocklist lock lasts until the batch commits.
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
                    # A savepoint, not a rollback: rolling the whole transaction back
                    # would expire every instance loaded so far, the organization
                    # and the caller's membership included.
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
        # Bounded, so a large batch does not open a hundred SMTP connections at once.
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
        """Write one invitation and its ``invited`` membership, uncommitted; return them with the raw token.

        Refuses an address that already holds an active membership, one with
        a still-unexpired invitation pending, and, unless ``operator`` (the caller
        is a deployment operator), one at a domain another organization has proven.
        """
        if not operator:
            await self._refuse_address_at_domain_proven_elsewhere(email, organization)
        target = await self._identity_for_address(email, organization)

        # Locked before the status check that decides create/revive/refuse,
        # not just inside the revive branch below: two concurrent invites to
        # the same suspended membership can otherwise both read "suspended"
        # (nothing has committed yet to see), both fall through to revive
        # it, and both mint their own live pending invitation for the one
        # membership, since organization_member_id carries no uniqueness to
        # catch that as an IntegrityError instead. The second caller through
        # this lock re-reads the membership fresh, so it sees the first
        # caller's write.
        await self.organizations.lock(organization.id)
        membership = await self.members.get_by_organization_and_user(organization.id, target.id)
        if membership is not None and membership.status == "active":
            raise OrganizationMemberAlreadyExistsError(email)
        _refuse_unproven_address(target, membership, email)
        if membership is not None and membership.status == "invited":
            # Expiry is lazy: `_resolve_pending_invitation` only flips a
            # `pending` row to `expired` when someone presents its token,
            # so a link nobody ever opened can sit `pending` in the
            # database indefinitely with its `expires_at` already in the
            # past. Re-checking the timestamp here, not the stored status,
            # is what keeps re-inviting from dead-ending on an
            # unaccepted, unopened, long-expired link forever.
            pending = await self.invitations.get_pending_by_organization_members([membership.id])
            now = datetime.now(UTC)
            if any(invitation.expires_at >= now for invitation in pending):
                raise InvitationAlreadyPendingError(email)
            # Every row here is stale; expire them explicitly so this
            # fresh invite is the only `pending` one for the membership,
            # rather than leaving one whose own timestamp has already
            # passed to fight the new one over which invitation_id the
            # roster shows.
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
            # Reviving a suspended or lapsed membership. The role it offered
            # last time is no longer anyone's, so it does not decide who may
            # offer a new one; the role being granted still does.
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
        """Email a committed invitation's accept link, where links can be mailed, and report whether it went.

        The link is returned to the inviter only when the email did not go out.
        A delivered link then reaches the invitee's mailbox alone, rather than
        also sitting with an admin who could open it as them. An email over
        ``mail_limit`` is held back the same way: the link costs the deployment
        nothing, and its sender's standing is what the limit protects.

        Without ``share_link`` the link is never returned, and the invitee accepts from their pending invitations.
        """
        email = invitation.email
        accept_link = mailer.link(_invitation_accept_path(token))
        mail_sent = False
        mail_limited = False
        # can_deliver_links: the operator shares the link unless an email carrying
        # it reaches the invitee. A relative link means nothing in an inbox, and
        # neither does a message the transport shows the operator instead of
        # sending. This is the degrading branch of the no-mail design; a surface
        # with no such fallback calls mailer.require_can_deliver() instead.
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
        """Look up a still-acceptable invitation by token, with its invitee, or raise why not.

        Shared by the preview and accept paths so the two answer identically:
        an unknown or foreign token collapses into one ``InvitationNotFoundError``
        (see that error's docstring for why), and an invitation past its status
        or its expiry raises the specific reason once here rather than being
        checked twice by two callers. An invitee a deployment operator
        deactivated is refused as a link that is no longer valid, without the
        reason, as inviting that address is.
        """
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
        # A pending row on a membership that has left `invited` is a stale link,
        # and accepting it would undo whatever moved the membership on.
        if membership.status != "invited":
            raise InvitationAlreadyUsedError
        invitee = await self.users.get(membership.user_id)
        if invitee is None or not invitee.is_active:
            raise InvitationAlreadyUsedError
        return invitation, membership, organization, invitee

    async def _invitee_is_claimable(self, invitee: User | None, organization_id: uuid.UUID) -> bool:
        """Whether ``invitee`` is unclaimed and no organization but ``organization_id`` still holds it.

        A password chosen through an accept link is the inviting organization recording
        the address, not proof of the mailbox, because an admin may hold that link. That is
        enough for an identity no other organization knows. One another
        organization has added (as anything, an owner included) is refused, or
        any admin anywhere could create an organization, invite that address and
        claim the account; it can still claim itself through signup, a password
        reset or a provider, each of which proves the address.

        Only a live membership elsewhere counts: an active one, or an invited
        one with an invitation it can still accept. A revoked, declined, lapsed
        or removed one counts for nothing, and counting it would strand an
        invitee on a deployment with no mail and no provider.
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
        """Look up a pending invitation by token, for the accept page. No auth: the token is the proof.

        ``next_step`` tells the token's holder what to do to get in, and
        ``ways_in`` what this deployment offers where that step names them.
        That is only ever said to someone holding this invitation, which
        already names the address, so it widens nothing signup's
        enumeration-safety protects.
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
        origin: SignupOrigin | None = None,
    ) -> InvitationAcceptance:
        """Resolve a pending invitation to an active membership, optionally setting a first password.

        No session is minted (see ``AcceptInvitationResultPublic``): this
        flips the paired membership to ``active`` and applies the parked
        workspace assignments.

        ``password`` is what lets a deployment with no mail let an invitee in:
        signup has to mail a verification link, but the invitation link already
        stands in for what that link would, since it reached the invitee either
        by email or from an admin who holds it. It is accepted
        only where ``_invitee_is_claimable`` allows, so a link can claim
        an unclaimed seat and never take over an account. The address is recorded on the
        organization's authority, which proves nothing about its holder. Where the deployment publishes terms
        (``claims``), a first password needs ``terms_accepted``, as signup and
        a reset claim do. A first password that records that acceptance also
        records ``origin`` on an account that holds none.

        ``full_name`` names an invitee who has none yet and whom this
        organization may claim (``_invitee_is_claimable``), with or without a
        password, and never overwrites a name already recorded.

        ``next_step`` on the result says where this leaves the invitee.
        Accepting never verifies an address: whoever signed up may not be the
        person the invitation reached, so a password waiting on verification is
        still waiting afterwards.
        """
        if password is not None:
            # Before the lookup, so a policy refusal says nothing about the token.
            validate_new_password(password)
            if claims.terms_url is not None and not terms_accepted:
                raise TermsNotAcceptedError
        pending, _, organization, _ = await self._resolve_pending_invitation(token)
        if await blocked_addresses.blocked_among([pending.email]):
            raise BlockedEmailError(pending.email)
        # Locked, then re-resolved, before any write: two concurrent accepts of
        # the same token could otherwise both pass the pending check above
        # (nothing has committed yet to see), both flip the membership, and
        # both reach _apply_workspace_assignments, whose existing-then-create
        # shape lets the second racer's insert violate
        # uq_workspace_member_workspace_user as an uncaught IntegrityError on
        # this public, unauthenticated endpoint. Same pattern as the
        # organization lock in invite_active_organization_member_for_user; the
        # second caller through the lock re-resolves and finds the invitation
        # no longer pending, so it raises InvitationAlreadyUsedError instead.
        await self.organizations.lock(organization.id)
        invitation, membership, organization, invitee = await self._resolve_pending_invitation(token)
        claimed_identity: User | None = None
        if password is not None:
            if not await self._invitee_is_claimable(invitee, organization.id):
                raise InvitationPasswordNotAcceptedError(_way_in_without_the_link(claims))
            if sso_blocks_membership(
                organization=organization,
                membership=membership,
                is_linked=False,
                is_deployment_operator=await self.is_deployment_operator(invitee),
            ):
                raise InvitationPasswordNotAcceptedError("sign in through this organization's own connection")
            now = datetime.now(UTC)
            values: dict[str, str | datetime | None] = {
                "full_name": invitee.full_name or (full_name or "").strip() or None,
                **address_values(AddressAuthority.ORGANIZATION, now=now),
            }
            if terms_accepted:
                values["terms_accepted_at"] = now
                first_acceptance = claims.terms_url is not None and invitee.terms_accepted_at is None
                holds_origin = invitee.signup_ip is not None or invitee.signup_country is not None
                if origin is not None and first_acceptance and not holds_origin:
                    values["signup_ip"] = origin.stored_ip
                    values["signup_country"] = origin.country
            # The check above only gives the common refusal its message: a
            # signup on the same address can pass its own check meanwhile, and
            # this conditional write is what decides between the two. It lands
            # in the same commit as the membership below, so a failed accept
            # never leaves a claimed identity outside its organization.
            claimed = await self.users.claim_first_password(
                invitee.id,
                hashed_password=await hash_password_async(password),
                require_unverified=True,
                values=values,
            )
            if not claimed:
                await self.db.rollback()
                raise InvitationPasswordNotAcceptedError(_way_in_without_the_link(claims))
            # The claim was a conditional UPDATE the session did not see, so this re-reads the row.
            claimed_identity = await self.users.reload(invitee)
        else:
            name = (full_name or "").strip()
            if name and not invitee.full_name and await self._invitee_is_claimable(invitee, organization.id):
                # Signup locks the identity, not the organization, so it can commit a
                # name during the await above. The conditional write decides, and a
                # name it finds already recorded wins.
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
        """Flip a resolved pending invitation and its membership to ``active``, and commit.

        The whole of what accepting does, shared by the two ways to ask for it:
        the emailed token (``accept_invitation``) and the addressee's own inbox
        (``accept_pending_membership_for_user``). Split out so the two cannot
        drift, since the second was added long after the first and every step
        here (the parked assignments, the attribution row) is one an invitee is
        equally entitled to whichever way they arrived.

        Callers resolve the invitation and take the organization's lock first;
        this checks the blocklist again inside the block, so a block cannot
        commit between the check and the activation, then locks every workspace
        in the organization before it writes, as a role change does. An invitation
        can make its holder an organization owner or admin, and a workspace role
        change or removal decides on their organization role under its
        workspace's lock (``WorkspaceService``), so the activation waits for it.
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
            # Re-checked rather than trusted: these ids were validated against the
            # organization at invite time, but acceptance can arrive up to
            # invitation_expiry_hours later (seven days by default), and a
            # workspace named in them may have been deleted since. Dropped rather
            # than refused: see _drop_vanished_workspace_assignments for why a
            # 404 here would be both wrong (it would leak a workspace id to an
            # unauthenticated caller) and worse than useless (it would leave the
            # invitation permanently stuck pending).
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
        """Make this person an active member with this role, granting each workspace that still exists.

        The organization becomes the person's active one, and an attribution row is minted, so the
        member can own API keys. A workspace that has been deleted since the offer was made is
        dropped rather than refused.

        Locks the organization, then the identity, then the workspaces, which is the order the
        membership update path takes.

        Raises:
            MembershipUpdateError: the role offered would leave the organization with no active owner.
            OrganizationMemberAddressUnprovenError: only another organization recorded the address.
            OrganizationMemberDeactivatedError: the account is deactivated, so a membership grants nothing.
            OrganizationNotFoundError: the organization no longer exists.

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
        """List the invitations still awaiting the caller: their own inbox.

        The counterpart to ``list_organization_memberships_for_user``, which
        lists where the caller may already act. An ``invited`` membership is
        deliberately absent from that list (offering it as a switch destination
        would be offering a refusal), which left it reachable only through the
        emailed link; this is where it surfaces instead.

        No token anywhere in this path, unlike ``/v1/invitations/*``. Those
        routes are public because the recipient of an emailed link holds
        nothing else, and the token is their whole proof; here the caller is
        already authenticated as the addressee, and the membership's own
        ``user_id`` is what scopes the query. A token would add no proof the
        session does not already carry.

        Only reachable by an identity that can sign in, which an invited
        address may not be able to yet: an invitation to an address with no
        identity mints a password-less one, and claiming it is
        a sign-up. So this serves the case the emailed link
        serves worst, someone who already has an account and was invited to a
        second organization, rather than replacing that link.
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
        """Look up the caller's own still-acceptable invitation by membership id, or raise why not.

        The session-authenticated analogue of ``_resolve_pending_invitation``,
        addressed by membership rather than by token, and shared by accept and
        decline so the two answer identically.

        A membership that is not the caller's collapses into the same
        ``InvitationNotFoundError`` as one that never existed, which is what
        that error is for: the ids here are another tenant's roster rows, and a
        distinguishable 404 would let a caller probe for which of them exist.
        The caller's own membership in the wrong state collapses into it too,
        since an ``active`` or ``suspended`` one has no invitation to act on.
        """
        membership = await self.members.get_by_id_and_user(organization_member_id, user.id)
        if membership is None or membership.status != "invited":
            raise InvitationNotFoundError(organization_member_id)

        pending = await self.invitations.get_pending_by_organization_members([membership.id])
        if not pending:
            raise InvitationNotFoundError(organization_member_id)

        # At most one is pending per membership by the service-layer invariant
        # `invite_active_organization_member_for_user` keeps, so this normally
        # picks the only row. Newest-first rather than trusting that, for the
        # reason the invite path re-reads timestamps instead of statuses: the
        # invariant is not a database constraint.
        now = datetime.now(UTC)
        live = sorted(
            (invitation for invitation in pending if invitation.expires_at >= now),
            key=lambda invitation: (invitation.created_at, invitation.id),
            reverse=True,
        )
        if not live:
            # Every row here is past its deadline and only ever sat `pending`
            # because expiry is lazy. Recorded now that a caller has asked, so
            # the roster stops offering a revoke for a link that is already
            # dead, the same bookkeeping `_resolve_pending_invitation` does on
            # the token path.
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
        """Accept an invitation addressed to the caller, from their own inbox.

        Does exactly what the emailed link does (see
        ``_resolve_invitation_to_active_membership``, which both call), so an
        invitee who accepts here is not left without the parked workspace
        assignments or the attribution row that arriving by token would have
        given them.

        Takes the organization's lock before the resolve it acts on, the same
        way ``accept_invitation`` does and for the same reason: it serializes
        against a concurrent accept of the same invitation through the other
        route, and against the revoke that would otherwise overwrite this
        accept.

        Idempotent for the caller's own membership: accepting one that is
        already ``active`` answers the success it would have answered rather
        than a 404. Two clicks before the list refreshes is the ordinary way to
        reach that, and reporting "not found" for an action that succeeded is
        worse than saying so twice.

        The branch is any active membership of theirs, not only one that got
        there by accepting. Telling those apart would cost a lookup for an
        answer that reveals nothing: the check is already scoped to the
        caller's own rows, and their role in an organization they are active in
        is what ``GET /me/memberships`` hands them anyway. A foreign or unknown
        id still collapses into ``InvitationNotFoundError``.
        """
        already = await self._accepted_result_if_active(user, organization_member_id)
        if already is not None:
            return already

        # Resolved once to learn which organization to lock, then again under
        # it: the first resolve's answer is not yet safe to write against, and
        # the second is what this acts on. Same two-step as accept_invitation.
        pending, _, organization = await self._resolve_own_pending_invitation(user, organization_member_id)
        if await blocked_addresses.blocked_among([pending.email]):
            raise BlockedEmailError(pending.email)
        await self.organizations.lock(organization.id)
        # Re-asked under the lock, because the check above raced anything that
        # was already in flight: the accept this one duplicates may have
        # committed between them, and without this the loser of that race is
        # the 404 the check exists to avoid.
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
        """The result an accept would have returned, if the caller already holds this membership active.

        ``None`` when there is still something to accept, or when the id names
        nothing the caller holds: it is the accept path's own resolve that
        decides which refusal that is, so this stays silent rather than
        answering for it.
        """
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
        """Decline an invitation addressed to the caller.

        Lands the pair exactly where a revoke does: the invitation
        ``cancelled`` and the membership ``suspended``, not deleted. Suspending
        is what makes the decline stick, rather than tidier bookkeeping. The
        emailed link is a separate credential from this call, and leaving the
        membership ``invited`` would leave that link working, so accepting it
        later would flip the membership to ``active`` and silently undo the
        decline; ``_update_membership`` gives the same reasoning for every
        path that suspends. It is not a dead end either: a later invite to the
        same address revives a suspended membership.

        Deliberately without the ``_validate_membership_update`` rank guard
        that ``revoke_organization_member_invitation_for_user`` runs. That
        guard answers "may this actor outrank this target", which is a question
        about an admin acting on somebody else; here the actor is the target,
        and declining an invitation addressed to you is yours to do whatever
        role it offered.
        """
        _, _, organization = await self._resolve_own_pending_invitation(user, organization_member_id)
        async with self._require_unit_of_work():
            # Locked before the resolve this acts on, matching the accept above:
            # without it a decline and a concurrent accept of the same invitation
            # could both pass their pending check and leave the membership in
            # whichever state committed last, with the other's invitation status
            # written anyway.
            await self.organizations.lock(organization.id)
            _, membership, _ = await self._resolve_own_pending_invitation(user, organization_member_id)

            await self._suspend_membership(membership, {}, reason=MEMBERSHIP_INVITATION_DECLINED)

    async def revoke_organization_member_invitation_for_user(
        self,
        *,
        user: User,
        invitation_id: uuid.UUID,
    ) -> None:
        """Revoke an unaccepted invitation. Organization owners and admins only.

        Cancels the invitation, and suspends its paired membership while that
        membership is still invited, mirroring
        ``remove_active_organization_member_for_user``'s suspend-not-delete
        reasoning: re-inviting the same address later revives it rather than
        starting over. Goes through the same ``_validate_membership_update``
        guard that path uses, too: without it, an admin (who already passes
        the organization-management check above) could suspend a pending
        *owner*-role invitation, which every other membership-status write
        refuses ("only an owner outranks an owner").
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        async with self._require_unit_of_work():
            # Locked before the invitation is read, not only inside
            # _validate_membership_update below: accept_invitation holds this same
            # lock across its own read-then-write, so taking it first here means
            # this call runs entirely before that accept commits or entirely
            # after, never in between. Without this, the read just below could see
            # a still-"pending" invitation, block on the lock while a concurrent
            # accept commits, and then unconditionally overwrite the now-accepted
            # membership back to "suspended" and the invitation back to
            # "cancelled". Re-acquiring the same row lock a few lines later, inside
            # _validate_membership_update, is a no-op within one transaction.
            await self.organizations.lock(organization.id)

            invitation, membership = await self._open_invitation(invitation_id, organization)
            # Only a membership still waiting on this invitation is suspended with it.
            # One that became active another way keeps its access; the stale link goes.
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
        """The organization's invitation an owner or admin may still revoke or reissue, with its membership.

        That is a pending one, or an expired one its membership is still
        waiting on: the roster lists that row as invited, so it is the
        invitation to act on. One that was accepted, revoked or declined, or
        an expired one a newer invitation replaced, is refused in the
        inviter's words.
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
        """Give a pending or expired invitation a new link, and email it where mail can be sent. Owners and admins only.

        The old link stops working, and the new one gets a full
        ``invitation_expiry_hours``. The invitation keeps its id, role and
        workspace assignments; whoever reissues it becomes its inviter. This is
        how a lost link is recovered, including on a deployment with no mail,
        where the new link is returned to share, under ``open_signup`` to a deployment operator only.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        token = secrets.token_urlsafe(32)
        async with self._require_unit_of_work():
            # The lock accept_invitation and revoke take, so a reissue lands
            # wholly before or after either.
            await self.organizations.lock(organization.id)
            invitation, membership = await self._open_invitation(invitation_id, organization)
            if membership is None or membership.status != "invited":
                raise InvitationClosedError("cancelled")
            # The role guard revoke applies: an admin may not act on an owner's invitation.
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
            # A domain proven since the first invitation refuses the new link, as it would a new invitation.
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
        """Switch a membership off, recording the event that ended it.

        Every write of ``suspended`` in this service goes through here, which is
        what makes the reason a required argument rather than a column a caller
        may leave null.

        The recorded reason survives a later invitation, so withdrawing an offer
        made to somebody who had already held the membership leaves the earlier
        removal on record and an admin can still put them back. A refusal by the
        holder replaces whatever is there, because no act of an admin's on the row
        afterwards makes the refusal untrue.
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
        """Stage a membership change, canceling any pending invitation once the membership is not ``invited``.

        Every status write in this service goes through here. A pending
        invitation on a membership that is active or suspended is a working
        link to it: accepting it later would reactivate the membership and
        re-apply the parked workspace grants, undoing a removal, a decline or a
        revoke.

        A status write of ``active`` clears the recorded reason, and nothing else does, so
        a membership that has ended keeps naming why across any number of invitations it
        is offered meanwhile.

        NOTE: Callers must reach ``suspended`` through ``_suspend_membership``,
        which is what names the reason.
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
        """Let the other domains react to a person losing workspaces, in the transaction that takes them.

        Ending a membership takes every workspace of the organization. Losing a
        management role takes the ones the role alone reached, those the person
        is not an active member of. Skipped where this service was built without
        a listener or a Unit of Work, which the read-only builds are.

        Its block joins the caller's outer Unit of Work when one is already open.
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
                # Where they stay a viewer member, the role took them from writing to reading,
                # which is what a workspace's own demotion to viewer does.
                for member in await self.workspaces.get_by_workspaces_and_user(kept, membership.user_id):
                    if member.status == "active" and member.role == "viewer":
                        await self._membership_listener.member_role_changed(member)
            if workspace_ids:
                await self._membership_listener.member_lost_workspaces(membership.user_id, workspace_ids)

    async def _move_off_ended_membership(self, membership: OrganizationMember) -> None:
        """Clear the identity's active organization where it named the membership that ended.

        NOTE: Cleared rather than moved to another membership, because this cannot ask whether one
        admits the identity. Resolving their context chooses the next one, under the rule it holds.
        """
        identity = await self.users.get(membership.user_id)
        if identity is None or identity.active_organization_id != membership.organization_id:
            return
        await self.users.set_active_organization(identity, None)

    async def _refuse_address_at_domain_proven_elsewhere(self, email: str, organization: Organization) -> None:
        """Refuse an address at an email domain another organization holds a current DNS proof for.

        A proven domain is its organization's to admit people from, at sign-in or by
        invitation, so no other organization may put one of its addresses on a roster.
        Checked before the address's identity is looked up, so a refusal creates none.
        """
        domain = email_domain(email)
        if domain is None:
            return
        claim = await self.domains.get_verified_by_domain(domain)
        if claim is None or claim.organization_id == organization.id or claim.proof_expired(now=datetime.now(UTC)):
            return
        raise OrganizationMemberDomainClaimedError(email)

    async def _identity_for_address(self, email: str, organization: Organization) -> User:
        """The identity holding an address, created claimable if none does, refusing a deactivated one.

        Created with ``try_create`` and read back on a conflict, so two
        organizations adding the same new address at once both land on the one
        identity instead of the loser reporting a conflict that is not there.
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
        """Change a member's role.

        Not their status, which is the result of an act rather than a field: removal ends a
        membership, restoring brings one back, and an invited membership becomes
        active when its holder accepts, which is also what grants the workspaces it offers.

        NOTE: A role this organization's own enforcement refuses also ends the member's live
        session, because no later request re-asks and the session was minted while it admitted
        them.
        """
        organization = await self.get_active_organization_for_user(user)
        actor_membership = await self.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        target = await self.members.get_by_id_and_organization(organization_member_id, organization.id)
        if target is None:
            raise OrganizationMemberNotFoundError(organization_member_id)

        # ``exclude_unset`` keeps an explicit ``null``, which a form that clears the field sends,
        # and the column is NOT NULL, so a null means "leave this alone" and is dropped here.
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
            # Inside the block, so the change and the revocation it calls for commit together. Left
            # outside, a revocation that failed would leave the membership changed and the session
            # it no longer admits still acting.
            await sso_enforcement.revoke_refused_sessions(organization=organization)

        live = await live_attribution_user_ids(self.db, [str(target_user.id)])
        invitation = None
        if updated.status == "invited":
            invitation = (await self.invitations.get_current_by_organization_members([updated.id])).get(updated.id)
        # The management check above passed, so this caller may read the reason.
        return self._to_member_public(updated, target_user, live=live, invitation=invitation, reveal_reason=True)

    async def restore_active_organization_member_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
        sso_enforcement: SsoEnforcement,
    ) -> ActiveOrganizationMemberPublic:
        """Restore a membership that an owner or admin removed, and return it.

        Only a removal by an owner or admin is an admin's to undo. A refusal by the holder, or an
        offer withdrawn before anybody answered it, was the other side's act, so inviting the
        address again is the way back from either. An invited membership becomes active when its
        holder accepts, which is also what grants the workspaces the invitation offers, so this
        does not reach one.

        A membership is keyed by the account, so restoring one needs no address and this takes
        none. It adds no workspace of its own, and takes none away: a removal leaves every
        workspace row the holder had, so those apply again with the membership. What granted the
        membership is left as it was, because a restore grants nothing anew. The holder's active
        organization is left where it is, because the holder is not the one asking.

        A membership that has not ended is returned as it stands.

        Raises:
            InvitedMembershipNeedsAcceptanceError: the holder has an invitation still to accept.
            MembershipUpdateError: the caller does not outrank the member.
            OrganizationMemberDeactivatedError: the account is deactivated, so a membership grants nothing.
            OrganizationMemberNotFoundError: the caller's organization holds no such membership.
            SuspendedMembershipNeedsInvitationError: something other than a removal ended it.

        NOTE: A restore can be what this organization's own enforcement refuses, so
        the member's live session ends with it, in the same transaction.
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
        # The validation re-read this row under the organization lock, so its status and reason
        # are the committed ones: a refusal and a restore racing must not both pass.
        if target.status != ACTIVE_MEMBERSHIP_STATUS:
            if target.status == "invited":
                raise InvitedMembershipNeedsAcceptanceError
            if target.ended_reason != MEMBERSHIP_REMOVED_BY_ADMIN:
                raise SuspendedMembershipNeedsInvitationError

        # The validation holds the organization lock on this session, and a block's commit is
        # what ends the transaction it belongs to, so every path that answers opens one: a
        # membership that has not ended writes nothing and must still release the lock.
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
        """Make a membership active again, refusing an account that cannot hold one.

        NOTE: The organization's lock must already be held. This takes the identity lock and then
        the organization's workspace locks, which is the order every membership write here takes.

        NOTE: Callers must have refused every reason that is not an admin's removal before calling
        this, which is what makes the change allowed rather than merely possible.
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
            # Inside the block, so the change and the revocation it calls for commit together. Left
            # outside, a revocation that failed would leave the membership active and a session
            # the organization no longer admits still acting.
            await sso_enforcement.revoke_refused_sessions(organization=organization)
        return updated

    async def remove_active_organization_member_for_user(
        self,
        *,
        user: User,
        organization_member_id: uuid.UUID,
    ) -> None:
        """Remove a member by suspending their membership.

        Suspension rather than deletion, as on the platform: the row is what
        every historical attribution resolves through, so it outlives the access
        it granted. If the membership was `invited`, its pending invitation is
        closed in the same transaction (see ``_update_membership``): the
        dashboard routes an invited row to Revoke instead, which does the same
        thing, but this stays correct for a caller that removes one directly.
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
        """Refuse the membership changes that would break the organization, returning the target as it now stands.

        An admin cannot act on an owner (only an owner outranks an owner), an
        admin cannot *make* an owner either, and the last active owner cannot be
        demoted or deactivated, which would leave the organization with nobody
        able to manage or delete it.

        Both memberships are re-read under the organization lock. The actor must still
        be an active manager there, and the caller writes to the returned target rather
        than the one it resolved before the lock.

        Raises:
            NotAuthorizedError: the actor stopped being an active owner or admin before the lock.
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

        # Deliberately narrower than the platform, whose guard reads the target's
        # *current* role alone: there, an admin may promote anyone, themselves
        # included, to owner, and an owner may not be removed by an admin
        # afterwards. That is privilege escalation with a lock on the door behind
        # it. Unreachable while one bootstrap operator is the only identity that
        # can authenticate, and reachable the day per-identity sign-in lands
        # (otari-ai#1716), which makes this the cheap moment to close it. The
        # narrowing is widenable later; the escalation would not be.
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
        """Refuse a change that would leave the organization with no active owner.

        NOTE: Callers must hold the organization's row lock.
        This counts the active owners and the caller then writes, with no unique index behind the count.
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
        """Render one membership for the wire.

        NOTE: ``reveal_reason`` is the caller's answer to whether they manage the
        organization. Why a membership ended is a manager's to read, so a
        caller that cannot answer must leave it unset rather than pass True.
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
    """The workspace grants an invitation parks until it is accepted, skipping any stored id that is not one."""
    pending: list[MemberPendingWorkspacePublic] = []
    for assignment in invitation.workspace_assignments if invitation is not None else []:
        try:
            workspace_id = uuid.UUID(str(assignment.get("workspace_id")))
        except ValueError:
            continue
        pending.append(MemberPendingWorkspacePublic(workspace_id=workspace_id, role=assignment.get("role", "member")))
    return pending


def _published_reason(stored: str | None) -> MembershipEndedReason | None:
    """Narrow a stored reason to the published vocabulary, or None where it names nothing in it.

    A row written before a reason was retired still reads, as null rather than as a value the
    generated client has no case for.
    """
    return stored if stored in MEMBERSHIP_ENDED_REASONS else None


def sso_blocks_membership(
    *,
    organization: Organization,
    membership: OrganizationMember,
    is_linked: bool,
    is_deployment_operator: bool,
) -> bool:
    """Whether this organization's SSO enforcement refuses this membership's holder from acting in it.

    ``is_linked`` is whether the person holds a sign-in link to this organization's own connection.
    ``is_deployment_operator`` is who may act across the deployment.

    NOTE: Callers must resolve both facts rather than infer them.
    An operator who has set a password holds an address like anybody else, so the absence of one
    identifies nobody.

    NOTE: The break-glass exception holds only while its account is still an active owner, because
    the stored id outlives the role.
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
    """Whether this organization's SSO enforcement would refuse this membership's holder, were it required.

    The rule without the switch, which is what a preflight reports: it has to say who would lose
    access before enforcement is on, and the same rule then decides who does.
    """
    return _sso_would_block(
        is_deployment_operator=is_deployment_operator,
        is_linked=is_linked,
        break_glass=(
            organization.sso_break_glass_user_id == membership.user_id
            and membership.role == OWNER_ROLE
            and membership.status == ACTIVE_MEMBERSHIP_STATUS
        ),
    )


def _sso_would_block_joining(
    *,
    settings: SsoSettings,
    is_deployment_operator: bool,
    is_linked: bool,
    role: str,
    user_id: uuid.UUID,
) -> bool:
    """Whether this organization's SSO enforcement would refuse this person joining it as ``role``.

    The same rule as for a membership that exists, for a person who holds none yet. The membership a
    join creates is active, which is what the break-glass exception needs.
    """
    return _sso_would_block(
        is_deployment_operator=is_deployment_operator,
        is_linked=is_linked,
        break_glass=settings.break_glass_user_id == user_id and role == OWNER_ROLE,
    )


def _sso_would_block(*, is_deployment_operator: bool, is_linked: bool, break_glass: bool) -> bool:
    """Whether SSO refuses somebody: nobody exempt is refused, and everybody else needs a link."""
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
