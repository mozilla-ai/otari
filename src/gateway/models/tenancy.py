"""No ORM ``relationship()`` is declared because async sessions raise ``MissingGreenlet`` on lazy
access; repositories join explicitly.
"""

import uuid
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import ClassVar, Literal, get_args

from pydantic import ConfigDict, field_validator
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlmodel import Field, SQLModel

from gateway.core.change_audit import ScopeKind
from gateway.models.base import Base, CreatedAtMixin, PrimaryKeyMixin, UpdatedAtMixin, UtcDateTime, _timestamp_field

ORGANIZATION_MEMBER_ROLES = {"owner", "admin", "member", "viewer"}
ORGANIZATION_MEMBER_STATUSES = {"active", "invited", "suspended"}
WORKSPACE_MEMBER_ROLES = {"owner", "admin", "member", "viewer"}
WORKSPACE_MEMBER_STATUSES = {"active", "invited", "suspended"}

WorkspaceActivationClassification = Literal["eligible", "internal", "automated", "migrated", "enterprise_assisted"]

# A ``Literal`` puts the allowed values in the OpenAPI schema and generated dashboard client, which
# a ``field_validator`` on ``str`` does not; table columns stay ``str``.
OrganizationMemberRole = Literal["owner", "admin", "member", "viewer"]
WorkspaceMemberRole = Literal["owner", "admin", "member", "viewer"]

MembershipEndedReason = Literal["invitation_declined", "invitation_revoked", "removed_by_admin"]
MEMBERSHIP_INVITATION_DECLINED: MembershipEndedReason = "invitation_declined"
MEMBERSHIP_INVITATION_REVOKED: MembershipEndedReason = "invitation_revoked"
MEMBERSHIP_REMOVED_BY_ADMIN: MembershipEndedReason = "removed_by_admin"
MEMBERSHIP_ENDED_REASONS: tuple[MembershipEndedReason, ...] = get_args(MembershipEndedReason)

MembershipGrant = Literal[
    "email_domain",
    "founding",
    "invitation",
    "organization_connection",
    "provisioning",
    "unknown",
]
MEMBERSHIP_GRANTED_BY_CONNECTION: MembershipGrant = "organization_connection"
MEMBERSHIP_GRANTED_BY_DOMAIN: MembershipGrant = "email_domain"
MEMBERSHIP_GRANTED_BY_FOUNDING: MembershipGrant = "founding"
MEMBERSHIP_GRANTED_BY_INVITATION: MembershipGrant = "invitation"
MEMBERSHIP_GRANTED_BY_PROVISIONING: MembershipGrant = "provisioning"
MEMBERSHIP_GRANT_UNKNOWN: MembershipGrant = "unknown"

MAX_WORKSPACE_ASSIGNMENTS = 50

MAX_BULK_INVITATIONS = 100

# Fixed roles are the settled OSS line; anything finer-grained is overlay depth.
MANAGEMENT_ROLES = frozenset({"owner", "admin"})
OWNER_ROLE = "owner"
ACTIVE_MEMBERSHIP_STATUS = "active"


def _validate_membership(value: str, *, allowed: set[str], kind: str) -> str:
    if value not in allowed:
        msg = f"Invalid {kind}: {value}"
        raise ValueError(msg)
    return value


MAX_FULL_NAME_LENGTH = 255

# Shared by every way in that can carry the consent, so they describe it alike.
IP_CONSENT_FIELD_DESCRIPTION = (
    "Whether the person agreed that the deployment stores the IP address and country of this request, "
    "which the providers in ip_consent_providers need to serve this person. Optional: false stores neither."
)

# How many preset avatar faces the dashboard draws (`FACE_COUNT` in
# `web/src/features/account/avatar/faces.ts`, whose test pins the same number).
# A face is its index, so this is the bound on a stored pick.
AVATAR_FACE_COUNT = 203_896


class SignInMeans(StrEnum):
    """A password on an unverified address cannot complete a sign-in; ``completes_sign_in`` ignores
    ``is_active``, so admission must read it.
    """

    NONE = ("none", False)
    PASSWORD = ("password", True)
    UNVERIFIED_PASSWORD = ("unverified_password", False)
    WITHOUT_PASSWORD = ("without_password", True)

    completes_sign_in: bool

    def __new__(cls, value: str, completes_sign_in: bool) -> "SignInMeans":
        member = str.__new__(cls, value)
        member._value_ = value
        member.completes_sign_in = completes_sign_in
        return member


class UserBase(SQLModel):
    email: str | None = Field(default=None, max_length=255)
    is_active: bool = True
    is_superuser: bool = False
    full_name: str | None = Field(default=None, max_length=MAX_FULL_NAME_LENGTH)


class UserCreate(UserBase):
    """Separate from ``UserBase`` because ``active_organization_id`` has no wire representation."""

    active_organization_id: uuid.UUID | None


class User(UserBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    """``email`` is nullable and unique; PostgreSQL and SQLite both allow repeated NULLs in a unique
    index.
    """

    __tablename__ = "user"

    email: str | None = Field(default=None, unique=True, index=True, max_length=255)
    # Unbounded: password hashes carry their own algorithm and cost parameters.
    hashed_password: str | None = Field(default=None)
    terms_accepted_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    # Nothing writes these: they are a record of signups taken before storing an address needed consent.
    signup_ip: str | None = Field(default=None, max_length=45)
    signup_country: str | None = Field(default=None, max_length=2)
    # Set only by the person's own consent, and cleared with the address when they withdraw it.
    # The country is stored beside the address because a proxy header's answer cannot be found again from it.
    ip_consented_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    consent_ip: str | None = Field(default=None, max_length=45)
    consent_country: str | None = Field(default=None, max_length=2)
    oauth_provider: str | None = Field(default=None, max_length=255)
    email_verification_token: str | None = Field(default=None, unique=True, index=True)
    email_verified_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    # Set beside email_verified_at only when the address was proved by its holder.
    email_proven_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    # SHA-256 token hashes; cleared to NULL on use to enforce single-use.
    email_verification_token_hash: str | None = Field(default=None, unique=True, index=True, max_length=64)
    email_verification_token_expires_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    password_reset_token_hash: str | None = Field(default=None, unique=True, index=True, max_length=64)
    password_reset_token_expires_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    active_organization_id: uuid.UUID | None = Field(
        default=None, foreign_key="organization.id", index=True, nullable=True
    )
    # Provisioned home organization; SET NULL on delete so forfeiting it cannot re-home credits.
    default_organization_id: uuid.UUID | None = Field(
        default=None,
        foreign_key="organization.id",
        ondelete="SET NULL",
        index=True,
    )
    # Stored directly rather than derived from dashboard_sessions, which are pruned on expiry.
    last_sign_in_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    avatar_face: int | None = Field(default=None)

    @property
    def sign_in_means(self) -> SignInMeans:
        """Says nothing about whether the identity is active; a caller that cares reads
        ``is_active`` as well.
        """
        if self.hashed_password is not None:
            if self.email_verified_at is None:
                return SignInMeans.UNVERIFIED_PASSWORD
            return SignInMeans.PASSWORD
        if self.email_verified_at is None:
            return SignInMeans.NONE
        return SignInMeans.WITHOUT_PASSWORD


class DeploymentUserOrganizationPublic(SQLModel):
    """One organization an identity belongs to, as the operator surface lists it."""

    organization_id: uuid.UUID
    name: str
    slug: str
    role: str
    status: str


class DeploymentUserPublic(SQLModel):
    """An identity on this deployment, whatever organization it belongs to.

    Not ``ActiveOrganizationMemberPublic``: that shape is a *membership* joined
    to an identity, scoped to one organization and hiding the suspended rows.
    This one is the identity itself, and its ``organizations`` list carries every
    membership at whatever status, because an account whose only membership is
    suspended is precisely what an operator comes here to find.

    ``is_bootstrap_operator`` and ``is_self`` are the two rows an operator may
    not deactivate or demote, and they travel on the row so the page can disable
    those controls rather than offering ones the server refuses. Neither is an
    authorization: the server refuses either way. ``is_self`` is answered here
    because nothing else the dashboard fetches names the caller's identity, so
    without it the page could not tell which row is the reader's own.
    """

    # No defaults: a schema default would drop the field from the spec's ``required`` list and type
    # it optional in the generated client.
    id: uuid.UUID
    email: str | None
    full_name: str | None
    is_active: bool
    is_superuser: bool
    is_bootstrap_operator: bool
    is_self: bool
    last_sign_in_at: datetime | None
    created_at: datetime
    organizations: list[DeploymentUserOrganizationPublic]


class DeploymentUsersPublic(SQLModel):
    data: list[DeploymentUserPublic]
    count: int


class DeploymentUserUpdateRequest(SQLModel):
    """The two flags the operator surface may flip, each optional.

    Omitting a field leaves it alone, so deactivating an account and changing
    what it may administer stay separate decisions even though one endpoint
    carries both. A body that sets neither is refused rather than treated as a
    no-op: it is a request that meant something and lost it.
    """

    is_active: bool | None = None
    is_superuser: bool | None = None


class DeploymentAdminAccessPublic(SQLModel):
    """Whether the caller may reach the deployment administration surface.

    The one endpoint in that surface that answers 200 for everybody, and
    deliberately: the rest refuse with 404 so they do not confirm they exist,
    which leaves the dashboard nothing to gate its navigation on but a failed
    request. This says the same thing a caller could learn by trying, without
    the try.
    """

    granted: bool
    is_bootstrap_operator: bool = False


class OrganizationBase(SQLModel):
    name: str = Field(max_length=255)
    slug: str = Field(max_length=255)


class OrganizationCreate(OrganizationBase):
    pass


class OrganizationUpdate(SQLModel):
    name: str | None = Field(default=None, max_length=255)
    slug: str | None = Field(default=None, max_length=255)


class OrganizationPublic(OrganizationBase):
    id: uuid.UUID
    created_by_user_id: uuid.UUID | None = None
    private_inference_enabled: bool | None = None
    created_at: datetime
    updated_at: datetime | None = None


class OrganizationsPublic(SQLModel):
    data: list[OrganizationPublic]
    count: int


class Organization(OrganizationBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "organization"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "name",
        "slug",
        "sso_required",
        "private_inference_enabled",
        "sso_break_glass_user_id",
        "sso_break_glass_waived",
    )
    __table_args__ = (UniqueConstraint("slug", name="uq_organization_slug"),)

    # Explicit named column: this FK closes a cycle with ``user.active_organization_id``, and
    # ``drop_all`` fails on PostgreSQL otherwise.
    created_by_user_id: uuid.UUID | None = Field(
        default=None,
        sa_column=Column(
            "created_by_user_id",
            Uuid(),
            ForeignKey(
                "user.id",
                name="fk_organization_created_by_user_id",
                ondelete="SET NULL",
                use_alter=True,
            ),
            nullable=True,
            index=True,
        ),
    )

    sso_required: bool = Field(default=False, sa_column_kwargs={"server_default": false()})
    # Whether members may use private inference, which Otari relays without reading: null follows the
    # default (allowed unless the organization mandates guardrails), true and false are an admin's choice.
    private_inference_enabled: bool | None = Field(default=None)
    # Enabling enforcement requires this or an explicit waiver; a second foreign key to user.id,
    # needing the same named column to stay droppable.
    sso_break_glass_user_id: uuid.UUID | None = Field(
        default=None,
        sa_column=Column(
            "sso_break_glass_user_id",
            Uuid(),
            ForeignKey(
                "user.id",
                name="fk_organization_sso_break_glass_user_id",
                ondelete="SET NULL",
                use_alter=True,
            ),
            nullable=True,
            index=True,
        ),
    )
    sso_break_glass_waived: bool = Field(default=False, sa_column_kwargs={"server_default": false()})


class CallerWorkspaceMembershipPublic(SQLModel):
    """One workspace the caller was added to, and the role they were given in it.

    An organization owner or admin is a member of every workspace, added to it or
    not: ``CallerWorkspacePublic`` lists those.
    """

    workspace_id: uuid.UUID
    name: str
    role: str


class CallerWorkspacePublic(SQLModel):
    """One workspace the caller is a member of, with the role they act with there.

    Carried on the membership context so the shell can populate its workspace
    switcher and choose a default from the first authenticated call.
    """

    workspace_id: uuid.UUID
    name: str
    role: str = Field(
        description=(
            "The caller's role in this workspace. An owner or admin of the organization is at least an admin "
            "in every workspace, whatever role they were added with."
        ),
    )
    inherited: bool = Field(
        description=(
            "True when the caller was not added to this workspace and is a member of it as an owner or admin of "
            "the organization. The workspace's default limit for each person does not apply to them there."
        ),
    )


class CallerIdentityPublic(SQLModel):
    """Who the caller is, as against what they may do.

    The account control at the foot of the dashboard's sidebar draws a person,
    and no authenticated route reported the caller's own name or address, so it
    drew a role for everybody who could reach it: "Operator", which is not a
    name and on a multi-tenant deployment was not even true
    (mozilla-ai/otari#832).

    Carried on the membership context for the reason ``deployment_operator`` is:
    the shell reads that context before it paints, so an identity taken from it
    needs no request of its own and cannot arrive a beat after the chrome it
    names. Publishing it costs nothing either, since it is the caller's own
    identity and they are holding the credential that resolved to it.

    ``email`` and ``full_name`` are nullable for opposite reasons. A local
    operator identity has no address, because first boot provisions it with a
    name and nothing to sign in with but the master key; an invited member has
    no name until they claim the identity and supply one. So a shell has to be
    ready to draw either one alone.
    """

    user_id: uuid.UUID
    email: str | None = None
    full_name: str | None = None
    avatar_face: int | None = Field(
        default=None,
        description="The preset avatar face this identity picked, or null when it has picked none.",
    )
    # Whether a password exists, never its value; Google, GitHub or passkey sign-ins have none.
    has_password: bool = Field(
        description=(
            "Whether this identity holds a dashboard password. False for one that signs in "
            "only through an OAuth provider or a passkey, and for a roster entry nobody has "
            "claimed yet. PUT /api/v1/auth/password requires current_password from a "
            "cookie-authenticated caller exactly while this is true."
        ),
    )
    # Required because a default of False tells the operator that claiming the deployment is an
    # ordinary password change.
    claims_deployment: bool = Field(
        description=(
            "Whether setting this identity's password claims the deployment, which stops the "
            "master key signing in to the dashboard. True for the deployment's operator until it "
            "holds a password, whether or not it already has an address; false for everybody else."
        ),
    )
    signs_in_with_a_provider: bool = Field(
        description=(
            "Whether this identity signs in through Google, GitHub or an organization's own "
            "connection. PUT /api/v1/auth/password refuses a first password while this is true, "
            "because the account signs in through that provider; a password it already holds can "
            "still be replaced. It is the caller's own identity, so this discloses nothing to "
            "anyone else."
        ),
    )
    ip_consented_at: datetime | None = Field(
        default=None,
        description=(
            "When this identity agreed that the deployment stores the IP address it consented from. "
            "Until then, its own keys and sessions are refused the providers in ip_consent_providers. "
            "Null while it has not agreed. PUT /api/v1/auth/profile/ip-consent gives or withdraws it."
        ),
    )

    @classmethod
    def of(cls, identity: User, *, claims_deployment: bool) -> "CallerIdentityPublic":
        """``claims_deployment`` is read from the database, so it is supplied rather than derived
        here.
        """
        return cls(
            user_id=identity.id,
            email=identity.email,
            full_name=identity.full_name,
            avatar_face=identity.avatar_face,
            has_password=identity.hashed_password is not None,
            claims_deployment=claims_deployment,
            signs_in_with_a_provider=identity.oauth_provider is not None,
            ip_consented_at=identity.ip_consented_at,
        )


class OrganizationMembershipContextPublic(SQLModel):
    """An organization plus the caller's standing in it.

    What every tenancy page reads first: which organization it is looking at,
    and what the caller may do there.
    """

    organization_member_id: uuid.UUID
    role: str
    status: str
    organization: OrganizationPublic
    workspace_memberships: list[CallerWorkspaceMembershipPublic] = Field(
        default_factory=list,
        description=(
            "The workspaces the caller was added to, with the role they were given. `workspaces` also has the ones "
            "an organization owner or admin is a member of by that role."
        ),
    )
    workspaces: list[CallerWorkspacePublic] = Field(
        default_factory=list,
        description=(
            "The workspaces the caller is a member of: every workspace of the organization for its owners and "
            "admins, otherwise the ones they were added to. Those they were added to come first, oldest first, "
            "then the rest by name. At most 1000."
        ),
    )
    # Optional, so a shell reading a deployment that predates it names nobody rather than failing to
    # parse the context.
    caller: CallerIdentityPublic | None = None
    # Resolved through ``DeploymentAdministrationAccess.has_administration_access`` like ``GET
    # /v1/admin/access`` so the two cannot disagree.
    deployment_operator: bool = False
    # Whether ``OTARI_SECRET_KEY`` is set; ``GET /v1/settings`` is operator-gated, so a tenant page
    # needs it on this contract.
    provider_key_encryption_available: bool = False
    # Days from creation, None for no limit. On the tenant's contract because ``GET /v1/settings``
    # is operator-gated.
    max_api_key_lifetime_days: int | None = None


class ActiveOrganizationUpdateRequest(SQLModel):
    name: str = Field(min_length=1, max_length=255)


class PrivateInferenceUpdateRequest(SQLModel):
    """Whether the organization's members may use private inference.

    ``null`` returns to the default, which allows it unless the organization
    mandates guardrails: those cannot run on a request Otari cannot read.
    """

    enabled: bool | None


class OrganizationCreateRequest(SQLModel):
    """Create an organization, with the caller as its owner.

    Name only. The slug is derived server-side and never sent, because it is
    unique where the name is not: two organizations may share a name, and a
    rename deliberately does not move the slug.
    """

    name: str = Field(min_length=1, max_length=255)


class SwitchActiveOrganizationRequest(SQLModel):
    """Point the caller's identity at one of the organizations they belong to.

    The one request in this surface that names an organization by id, and it is
    not a hole in the tenant boundary: an id the caller holds no active
    membership in answers 404, so it says nothing about whether the
    organization exists.
    """

    organization_id: uuid.UUID


class CallerOrganizationMembershipPublic(SQLModel):
    """One organization the caller belongs to, and their standing in it.

    What an organization switcher renders. Deliberately not
    ``OrganizationMembershipContextPublic``: that one answers "the organization
    this request is acting in" and carries the caller's workspaces in it, which
    for an organization they are not currently in would be a second read per
    row.
    """

    organization_member_id: uuid.UUID
    organization: OrganizationPublic
    role: str
    status: str
    # Derived from the caller's ``active_organization_id`` so the client need not read the context,
    # where the two answers could disagree mid-switch.
    is_active_organization: bool = False


class CallerOrganizationMembershipsPublic(SQLModel):
    data: list[CallerOrganizationMembershipPublic]
    count: int


class OrganizationMemberBase(SQLModel):
    organization_id: uuid.UUID = Field(foreign_key="organization.id", ondelete="CASCADE", index=True)
    user_id: uuid.UUID = Field(foreign_key="user.id", ondelete="CASCADE", index=True)
    role: str = Field(default="member", max_length=32)
    status: str = Field(default="active", max_length=32)

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        return _validate_membership(value, allowed=ORGANIZATION_MEMBER_ROLES, kind="organization role")

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        return _validate_membership(value, allowed=ORGANIZATION_MEMBER_STATUSES, kind="organization member status")


class OrganizationMemberCreate(OrganizationMemberBase):
    pass


class OrganizationMemberUpdate(SQLModel):
    role: str | None = Field(default=None, max_length=32)

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_membership(value, allowed=ORGANIZATION_MEMBER_ROLES, kind="organization role")


class OrganizationMemberPublic(OrganizationMemberBase):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime | None = None


class OrganizationMembersPublic(SQLModel):
    data: list[OrganizationMemberPublic]
    count: int


class MemberCeilingPublic(SQLModel):
    """The spend ceiling on one workspace membership, as the roster reports it.

    Three fields rather than the whole ``scoped_budgets`` row: the figure the
    roster prints, the budget its editor picks, and the id that edit writes to.
    """

    id: str
    budget_id: str
    max_budget: float | None


class MemberWorkspacePlacementPublic(SQLModel):
    """One workspace a member is in, with their role and ceiling there.

    A ceiling is keyed on the *membership*, not on the person, so a member of two
    workspaces has two of them. The membership id is carried in its own right
    rather than read back off the ceiling, because it is needed precisely when
    there is no ceiling yet and one is about to be created.
    """

    workspace_id: uuid.UUID
    workspace_name: str
    workspace_member_id: uuid.UUID
    role: str
    ceiling: MemberCeilingPublic | None = None


class MemberPendingWorkspacePublic(SQLModel):
    """A workspace an invited member joins on accepting, and the role they get there.

    Not a placement: the grant is parked on the invitation until it is accepted, so
    there is no workspace membership yet to name.
    """

    workspace_id: uuid.UUID
    role: str


class MemberAttributionPublic(SQLModel):
    """What the gateway identity behind a membership has spent, and may reach.

    Deployment-wide facts, so they are withheld from a caller who does not
    operate the deployment rather than zeroed: ``/api/v1/users`` refuses them,
    and a zero here would read as a member who has spent nothing.
    """

    spend: float
    reserved: float
    blocked: bool
    allowed_models: list[str] | None = None
    allowed_tools: list[str] | None = None


class ActiveOrganizationMemberPublic(SQLModel):
    """A member row joined to the identity behind it, as a member list shows it.

    Field-for-field the platform's shape, so the ported member page is not
    rewritten around a new contract, except that ``email`` is nullable here (a
    local operator identity has no sign-in address).

    ``invitation_id`` and ``invitation_expires_at`` name an ``invited`` row's
    current invitation, which may have expired, so a caller can offer to
    revoke or reissue it.

    ``is_sso_account`` records how the account came about, not whether the
    connection still admits it: an organization that repoints or drops its
    connection leaves the account provisioned by one and unable to sign in.

    ``ended_reason`` says why a membership ended, and is null where the caller does
    not manage the organization. Withheld rather than zeroed, because a null would
    otherwise read as a membership nobody removed, and because it says that a named
    person refused an invitation.

    ``attribution_user_id`` is the addition the platform has no counterpart for.
    Keys, budgets, and usage attach to the gateway's string-keyed ``users`` row,
    not to this UUID identity, so this carries the ``user_id`` a caller passes to
    when minting a key for this member. It is null when no usable row
    exists (nobody minted one, or it was soft-deleted through
    soft-deleted), which is the signal not to offer this member as a key
    owner: key creation would refuse. How the two ids converge is the open
    question in otari-ai#1727; this field is the join until it is answered, and
    is what lets either answer land without the dashboard changing.
    """

    organization_member_id: uuid.UUID | None = None
    user_id: uuid.UUID | None = None
    attribution_user_id: str | None = None
    invitation_id: uuid.UUID | None = None
    invitation_expires_at: datetime | None = Field(
        default=None,
        description="When the invitation in invitation_id expires, or expired. Null when there is none.",
    )
    email: str | None = None
    is_sso_account: bool = Field(
        default=False,
        description=(
            "Whether an organization's own OIDC connection provisioned this member's account. "
            "Such an account is created with no sign-in address, so email is null until one is set."
        ),
    )
    full_name: str | None = None
    avatar_face: int | None = Field(
        default=None,
        description="The preset avatar face this member picked, or null when they have picked none.",
    )
    role: str
    status: str
    ended_reason: MembershipEndedReason | None = Field(
        default=None,
        description=(
            "Why this membership grants nothing, for a caller who manages the organization. "
            "Null for a membership that has not ended, and for every caller who does not manage it."
        ),
    )
    created_at: datetime
    updated_at: datetime | None = None
    workspaces: list[MemberWorkspacePlacementPublic] = Field(default_factory=list)
    pending_workspaces: list[MemberPendingWorkspacePublic] = Field(
        default_factory=list,
        description=(
            "The workspaces the invitation in invitation_id grants on acceptance, with the role in each. "
            "Empty when there is no invitation."
        ),
    )
    attribution: MemberAttributionPublic | None = None


class ActiveOrganizationMembersPublic(SQLModel):
    data: list[ActiveOrganizationMemberPublic]
    count: int


class WorkspaceAssignmentRequest(SQLModel):
    """A workspace and the role to grant in it, applied when a member joins."""

    workspace_id: uuid.UUID
    role: WorkspaceMemberRole = "member"


class ActiveOrganizationMemberUpdateRequest(SQLModel):
    """What an owner or admin may change about a member.

    Not their status: a status is the result of an act, so each direction is its
    own request. Removal ends a membership, restoring brings one back, and the
    holder accepts their own invitation.

    NOTE: Extra fields are refused rather than ignored, so a caller still sending a
    status is told rather than answered with a change that did not happen.
    """

    model_config = ConfigDict(extra="forbid")  # type: ignore[assignment]

    role: OrganizationMemberRole | None = None


class OrganizationMember(OrganizationMemberBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    """``ended_reason`` stays set until active again, and every act granting anew must rewrite
    ``granted_through``.
    """

    __tablename__ = "organization_member"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("user_id", "role", "status", "ended_reason")
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "user_id",
            name="uq_organization_member_organization_user",
        ),
    )

    ended_reason: str | None = Field(default=None, max_length=32)
    granted_through: str = Field(default="unknown", max_length=32, sa_column_kwargs={"server_default": "unknown"})


# Owner and admin are absent on purpose: a domain claim proves control of a domain, not a decision
# about a person, and one DNS record must not be enough to mint admins.
ORGANIZATION_DOMAIN_ROLES = {"member", "viewer"}
OrganizationDomainRole = Literal["member", "viewer"]

# The stored token is the secret half; this prefix makes the TXT record recognizable among a
# domain's others.
DOMAIN_VERIFICATION_TXT_PREFIX = "otari-domain-verification="

# Past this the claim admits nobody until an admin re-verifies, which fails closed and keeps a 5s
# outbound lookup off the sign-in path.
DOMAIN_PROOF_TTL = timedelta(days=90)

# Every unverified claim is a name this deployment will run an outbound DNS query against on demand,
# so an uncapped list is an uncapped query relay.
MAX_ORGANIZATION_DOMAINS = 50


class OrganizationDomainBase(SQLModel):
    organization_id: uuid.UUID = Field(foreign_key="organization.id", ondelete="CASCADE", index=True)
    # Not unique: uniqueness applies to proven claims only (partial index below), so two
    # organizations may both hold an unproven claim and the first to prove it gets it.
    domain: str = Field(max_length=255, index=True)
    default_role: str = Field(default="member", max_length=32)
    enabled: bool = Field(default=True)

    # Runs on the request and response schemas because SQLModel skips validation for ``table=True``.
    @field_validator("default_role")
    @classmethod
    def validate_default_role(cls, value: str) -> str:
        return _validate_membership(value, allowed=ORGANIZATION_DOMAIN_ROLES, kind="auto-join role")


class OrganizationDomainCreate(OrganizationDomainBase):
    pass


class OrganizationDomainUpdate(SQLModel):
    default_role: str | None = Field(default=None, max_length=32)
    enabled: bool | None = Field(default=None)

    @field_validator("default_role")
    @classmethod
    def validate_default_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_membership(value, allowed=ORGANIZATION_DOMAIN_ROLES, kind="auto-join role")


class OrganizationDomainPublic(OrganizationDomainBase):
    """A claim as its organization's admins see it.

    Carries ``verification_record`` (the whole string to publish) rather than
    the raw token: the admin never has a use for the token on its own, and one
    field that can be copied verbatim into a DNS panel is harder to get wrong
    than a prefix they must remember to prepend.
    """

    id: uuid.UUID
    verification_record: str
    verified_at: datetime | None = None
    # Computed server-side so a dashboard does not hold a second copy of the TTL.
    proof_expires_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None


class OrganizationDomainsPublic(SQLModel):
    data: list[OrganizationDomainPublic]
    count: int


class OrganizationDomainCreateRequest(SQLModel):
    domain: str = Field(min_length=1, max_length=255)
    default_role: OrganizationDomainRole = "member"
    enabled: bool = True


class OrganizationDomainUpdateRequest(SQLModel):
    default_role: OrganizationDomainRole | None = None
    enabled: bool | None = None


class OrganizationDomain(OrganizationDomainBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    """The unique index is partial over verified rows so an unverified claim cannot lock the real
    owner out.
    """

    __tablename__ = "organization_domain"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("domain", "default_role", "enabled", "verified_at")
    __table_args__ = (
        Index(
            "uq_organization_domain_verified_domain",
            "domain",
            unique=True,
            postgresql_where=text("verified_at IS NOT NULL"),
            sqlite_where=text("verified_at IS NOT NULL"),
        ),
    )

    verification_token: str = Field(max_length=64)
    verified_at: datetime | None = _timestamp_field(default=None, column_kwargs={})

    @property
    def verification_record(self) -> str:
        return f"{DOMAIN_VERIFICATION_TXT_PREFIX}{self.verification_token}"

    def proof_expired(self, *, now: datetime) -> bool:
        return self.verified_at is None or now - self.verified_at > DOMAIN_PROOF_TTL


class WorkspaceBase(SQLModel):
    name: str = Field(max_length=255)
    description: str | None = Field(default=None, max_length=1024)


class WorkspaceCreate(WorkspaceBase):
    pass


class WorkspaceUpdate(SQLModel):
    name: str | None = Field(default=None, max_length=255)
    description: str | None = Field(default=None, max_length=1024)
    trace_content_enabled: bool | None = Field(
        default=None,
        description=(
            "Keep what this workspace's agent sessions were about: the prompts, commands and file paths its agents "
            "report. Only where the deployment keeps content at all."
        ),
    )
    trace_content_tool_output: bool | None = Field(
        default=None,
        description=(
            "Also keep what each tool returned, where this workspace keeps content and the deployment keeps tool "
            "output. Turning it off keeps none from the next request on, whatever the deployment allows."
        ),
    )
    request_mcp_servers_allowed: bool | None = Field(
        default=None,
        description=(
            "Let this workspace's keys name MCP servers by URL in a request (mcp_servers), beside the stored servers "
            "whose access lists the workspace controls."
        ),
    )


class WorkspacePublic(WorkspaceBase):
    id: uuid.UUID
    organization_id: uuid.UUID
    created_by_user_id: uuid.UUID | None = None
    trace_content_enabled: bool = Field(
        default=False, description="Whether this workspace keeps what its agent sessions were about."
    )
    trace_content_tool_output: bool = Field(
        default=True,
        description=(
            "Whether this workspace also keeps what each tool returned, where it keeps content and the deployment "
            "keeps tool output."
        ),
    )
    request_mcp_servers_allowed: bool = Field(
        default=False, description="Whether this workspace's keys may name MCP servers by URL in a request."
    )
    created_at: datetime
    updated_at: datetime | None = None


class WorkspacesPublic(SQLModel):
    data: list[WorkspacePublic]
    count: int


class Workspace(WorkspaceBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "workspace"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "name",
        "description",
        "trace_content_enabled",
        "trace_content_tool_output",
        "request_mcp_servers_allowed",
    )
    __table_args__ = (
        UniqueConstraint("organization_id", "name", name="uq_workspace_organization_name"),
        # The target of composite foreign keys that tie a row's organization to its workspace's.
        Index("uq_workspace_organization_id", "organization_id", "id", unique=True),
        CheckConstraint(
            "activation_classification IN ('eligible', 'internal', 'automated', 'migrated', 'enterprise_assisted')",
            name="check_workspace_activation_classification",
        ),
    )

    organization_id: uuid.UUID = Field(foreign_key="organization.id", ondelete="CASCADE", index=True)
    created_by_user_id: uuid.UUID | None = Field(
        default=None,
        foreign_key="user.id",
        ondelete="SET NULL",
        nullable=True,
        index=True,
    )
    # Nothing in the OSS control plane reads this, but the overlay adds no tables, so the column
    # must exist in the one schema both editions boot.
    activation_classification: str = Field(default="eligible", max_length=32)
    # Read by the OTLP receiver, under the deployment's own ``trace_content_enabled``.
    trace_content_enabled: bool = Field(default=False, sa_column_kwargs={"server_default": false()})
    # A workspace may narrow the deployment's ``trace_content_tool_output``, never widen it, so on by default.
    trace_content_tool_output: bool = Field(default=True, sa_column_kwargs={"server_default": true()})
    # Off for a new workspace so its stored servers' access lists cannot be stepped around by naming
    # a server by URL; existing workspaces were kept on.
    request_mcp_servers_allowed: bool = Field(default=False, sa_column_kwargs={"server_default": false()})


# ``WorkspaceMemberRepository.add`` matches this name on a refused insert to
# tell a vanished workspace (404) from a duplicate membership (409), so it is
# declared rather than left to PostgreSQL to generate.
WORKSPACE_MEMBER_WORKSPACE_FK = "fk_workspace_member_workspace_id"


class WorkspaceMemberBase(SQLModel):
    # Explicit columns because ``Field(foreign_key=...)`` cannot name a constraint.
    workspace_id: uuid.UUID = Field(
        sa_column=Column(
            "workspace_id",
            Uuid(),
            ForeignKey("workspace.id", name=WORKSPACE_MEMBER_WORKSPACE_FK, ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    user_id: uuid.UUID = Field(
        sa_column=Column(
            "user_id",
            Uuid(),
            ForeignKey("user.id", name="fk_workspace_member_user_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    role: str = Field(default="member", max_length=32)
    status: str = Field(default="active", max_length=32)

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        return _validate_membership(value, allowed=WORKSPACE_MEMBER_ROLES, kind="workspace role")

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        return _validate_membership(value, allowed=WORKSPACE_MEMBER_STATUSES, kind="workspace member status")


class WorkspaceMemberCreate(WorkspaceMemberBase):
    pass


class WorkspaceMemberUpdate(SQLModel):
    role: str | None = Field(default=None, max_length=32)
    status: str | None = Field(default=None, max_length=32)

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_membership(value, allowed=WORKSPACE_MEMBER_ROLES, kind="workspace role")

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_membership(value, allowed=WORKSPACE_MEMBER_STATUSES, kind="workspace member status")


class WorkspaceMemberPublic(WorkspaceMemberBase):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime | None = None


class WorkspaceMembersPublic(SQLModel):
    data: list[WorkspaceMemberPublic]
    count: int


class WorkspaceMember(WorkspaceMemberBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "workspace_member"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("user_id", "role", "status")
    __table_args__ = (UniqueConstraint("workspace_id", "user_id", name="uq_workspace_member_workspace_user"),)


class DepartedWorkspaceMember(Base):
    """Adding the same person back gives them this ID again, so what is keyed on the membership,
    such as a spend ceiling and its spend, is theirs again.
    """

    __tablename__ = "departed_workspace_member"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    member_id: Mapped[uuid.UUID] = mapped_column(Uuid, unique=True)
    departed_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


INVITATION_STATUSES = {"pending", "accepted", "cancelled", "expired"}
InvitationStatus = Literal["pending", "accepted", "cancelled", "expired"]


class InvitationBase(SQLModel):
    email: str = Field(max_length=255)
    status: str = Field(default="pending", max_length=32)

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        return _validate_membership(value, allowed=INVITATION_STATUSES, kind="invitation status")


class InvitationCreate(InvitationBase):
    pass


class InvitationUpdate(SQLModel):
    status: str | None = Field(default=None, max_length=32)


InvitationWayIn = Literal["provider", "password_reset"]


class InvitationNextStep(StrEnum):
    """What an invitee does to get in, as Otari decides it.

    The members are exclusive and cover every pending invitation.
    ``set_password`` means accepting may choose this address's first password.
    ``sign_in`` means the address's credentials open a session.
    ``verify_email`` means a password chosen at signup is waiting on a verification link this deployment can deliver.
    ``use_another_way_in`` means none of those hold, and ``ways_in`` says what this deployment offers instead.

    NOTE: ``ways_in`` is filled only for ``use_another_way_in`` and ``verify_email``.
    The other two leave it empty.
    """

    SET_PASSWORD = ("set_password", False)
    SIGN_IN = ("sign_in", False)
    USE_ANOTHER_WAY_IN = ("use_another_way_in", True)
    VERIFY_EMAIL = ("verify_email", True)

    carries_ways_in: bool

    def __new__(cls, value: str, carries_ways_in: bool) -> "InvitationNextStep":
        member = str.__new__(cls, value)
        member._value_ = value
        member.carries_ways_in = carries_ways_in
        return member


class InvitationPreviewPublic(SQLModel):
    """What an unauthenticated visitor sees before committing to accept.

    Deliberately narrow: the address it was sent to, the organization's name,
    the role on offer, and what to do next.
    The token is the caller's only credential here, not a session, so this
    carries nothing that identifies who sent it or any other member.
    """

    email: str
    organization_name: str
    role: str
    expires_at: datetime
    next_step: InvitationNextStep = Field(
        description=(
            "What the invited address does to get in. Accept refuses a password unless this is 'set_password'."
        )
    )
    ways_in: list[InvitationWayIn] = Field(
        description=(
            "What this deployment offers instead, where next_step names them: 'provider' (sign in with Google "
            "or GitHub) and 'password_reset' (choose a password with \"Forgot your password?\"). Empty for the "
            "other steps, and empty where the deployment offers neither, in which case whoever administers it "
            "has to help."
        )
    )


class InviteOrganizationMemberRequest(SQLModel):
    # Not ``EmailStr`` (avoids email-validator for one field); SQLModel's ``schema_extra`` drops
    # unrecognized keys, so the format hint goes under ``json_schema_extra``.
    """Invite an address to the caller's organization, optionally into workspaces at once."""

    email: str = Field(max_length=255, schema_extra={"json_schema_extra": {"format": "email"}})
    role: OrganizationMemberRole = "member"
    workspace_assignments: list[WorkspaceAssignmentRequest] | None = Field(
        default=None,
        max_length=MAX_WORKSPACE_ASSIGNMENTS,
    )


class InviteOrganizationMemberResultPublic(SQLModel):
    """What issuing an invitation produces, and whether the email actually went out."""

    invitation_id: uuid.UUID
    organization_member_id: uuid.UUID
    email: str
    role: str
    status: Literal["invited"] = "invited"
    mail_sent: bool = Field(
        description=(
            "Whether the invitation email was actually dispatched. False when mail is not "
            "configured, the send itself failed, or mail_limited."
        )
    )
    mail_limited: bool = Field(
        default=False,
        description=(
            "Whether the email was held back because the organization or the address reached its invitation "
            "mail limit for the day. Share the link yourself, or reissue the invitation later to email a new one."
        ),
    )
    accept_link: str | None = Field(
        default=None,
        description=(
            "The link to share with the invitee yourself, set only when mail_sent is false. A "
            "delivered link goes to the invitee's mailbox alone, so the inviter cannot open it as them. "
            "Where open_signup is on it is never set for an inviter who is not a deployment operator: the "
            "invitee accepts from their pending invitations once signed in, and one who has no way to "
            "sign in yet can get a password link from a deployment operator."
        ),
    )
    expires_at: datetime
    created_at: datetime


class BulkInviteOrganizationMembersRequest(SQLModel):
    """Invite several addresses at once, all with the same role and workspace assignments."""

    emails: list[str] = Field(min_length=1, max_length=MAX_BULK_INVITATIONS)
    role: OrganizationMemberRole = "member"
    workspace_assignments: list[WorkspaceAssignmentRequest] | None = Field(
        default=None,
        max_length=MAX_WORKSPACE_ASSIGNMENTS,
    )


class BulkInvitationFailurePublic(SQLModel):
    """An address the bulk invite could not invite, and why."""

    email: str
    detail: str
    # The refusal's stable code, where it carries one, so a client maps it rather than matching ``detail``.
    # The same value the single invite answers as the body's ``code`` and as ``Otari-Error-Code``.
    code: str | None = None


class BulkInviteOrganizationMembersResultPublic(SQLModel):
    """What a bulk invite produced: one entry per submitted address, repeats included, in one of the two lists."""

    invited: list[InviteOrganizationMemberResultPublic]
    failed: list[BulkInvitationFailurePublic]


class ValidateInvitationRequest(SQLModel):
    """The preview lookup's body.

    A ``POST`` with the token in the body rather than a ``GET`` with it in the
    URL, matching ``AcceptInvitationRequest``: the token is a bearer-style
    credential (see ``Invitation.token_hash``'s docstring), and a URL is one a
    proxy or an access log routinely retains, which a request body is not.
    """

    token: str


# The same sanity ceiling signup and the password routes use; the policy is
# ``validate_new_password``'s, so its readable refusal survives rather than a 422.
_MAX_SUBMITTED_PASSWORD = 1024


class AcceptInvitationRequest(SQLModel):
    token: str
    password: str | None = Field(
        default=None,
        max_length=_MAX_SUBMITTED_PASSWORD,
        description=(
            "Sets the invited identity's password in the same step, where the preview answered "
            "a next_step of 'set_password'. Needs no mail: the link is the proof, whether it was "
            "emailed or an admin handed it over."
        ),
    )
    full_name: str | None = Field(
        default=None, max_length=MAX_FULL_NAME_LENGTH, description="Filled in only if not already set."
    )
    terms_accepted: bool = Field(default=False, description="Whether the caller accepted this deployment's terms.")
    ip_consent: bool = Field(default=False, description=IP_CONSENT_FIELD_DESCRIPTION)


class AcceptedMembershipPublic(SQLModel):
    """The membership an accepted invitation produced."""

    organization_name: str
    role: str


class AcceptInvitationResultPublic(AcceptedMembershipPublic):
    """What accepting through the link produced, and what it leaves the invitee to do.

    No session and no token: ``next_step`` is the whole of what comes next.
    """

    next_step: InvitationNextStep = Field(description="What the invited address does now that it has accepted.")
    ways_in: list[InvitationWayIn] = Field(
        description="What this deployment offers instead, where next_step names them, as the preview's ways_in says."
    )


class PendingOrganizationInvitationPublic(SQLModel):
    """One invitation waiting on the caller, as their own inbox lists it.

    The authenticated counterpart to ``InvitationPreviewPublic``, and wider
    than it on purpose: that one answers a visitor whose only credential is
    the token, so it carries nothing it does not strictly need, while this one
    answers the addressee's own session and can name the ids its accept and
    decline calls take.

    ``organization_member_id`` is what those two calls address, not
    ``invitation_id``: the membership is the row that outlives a revoke and a
    re-invite (each round mints a fresh ``Invitation`` against the same
    membership), so a client holding a list from a moment ago names something
    still resolvable rather than a token-shaped id that has since been
    superseded. ``invitation_id`` rides along for the roster's sake, since
    ``ActiveOrganizationMemberPublic`` carries the same field.
    """

    organization_member_id: uuid.UUID
    invitation_id: uuid.UUID
    organization_id: uuid.UUID
    organization_name: str
    # Read off the invitation, not the caller's identity: it records where the link was mailed and
    # does not follow a later change of the identity's address.
    email: str
    role: str
    expires_at: datetime
    created_at: datetime


class PendingOrganizationInvitationsPublic(SQLModel):
    data: list[PendingOrganizationInvitationPublic]
    count: int


class Invitation(InvitationBase, PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    """``workspace_assignments`` are parked until ``accept_invitation`` applies them; only the token
    hash is stored.
    """

    __tablename__ = "invitation"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("email", "status", "workspace_assignments", "expires_at")

    organization_id: uuid.UUID = Field(foreign_key="organization.id", ondelete="CASCADE", index=True)
    # Not unique: each re-invite after a revoke mints a fresh row to keep history; at most one
    # ``pending`` per membership is enforced in the service, not by a constraint.
    organization_member_id: uuid.UUID = Field(
        foreign_key="organization_member.id",
        ondelete="CASCADE",
        index=True,
    )
    invited_by_user_id: uuid.UUID | None = Field(
        default=None,
        foreign_key="user.id",
        ondelete="SET NULL",
        index=True,
    )
    token_hash: str = Field(unique=True, index=True, max_length=64)
    workspace_assignments: list[dict[str, str]] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    expires_at: datetime = Field(sa_type=UtcDateTime())


MAX_WEBAUTHN_CREDENTIAL_NAME = 255
WEBAUTHN_CHALLENGE_TTL_SECONDS = 300
# base64url of the 1023 bytes the spec caps a credential ID at, the widest value an authenticator
# may hand back.
MAX_CREDENTIAL_ID_LENGTH = 1364
# No longer, because until it expires the row is a live half of an in-flight sign-in.
OAUTH_STATE_TTL_SECONDS = 600

WebAuthnCeremony = Literal["registration", "authentication"]
WEBAUTHN_CEREMONIES: set[str] = {"registration", "authentication"}


class WebAuthnCredentialBase(SQLModel):
    name: str = Field(max_length=MAX_WEBAUTHN_CREDENTIAL_NAME)


class WebAuthnCredentialUpdate(SQLModel):
    """Renaming a passkey, which is the only thing about one that is editable.

    Everything else on the row is what the authenticator asserted, so there is
    nothing else a person could correct.
    """

    name: str = Field(max_length=MAX_WEBAUTHN_CREDENTIAL_NAME)

    @field_validator("name")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            msg = "A passkey name cannot be blank"
            raise ValueError(msg)
        return stripped


class WebAuthnCredentialPublic(WebAuthnCredentialBase):
    """A passkey as the settings page lists it.

    Carries no key material. ``credential_id`` is here because the browser needs
    it to tell the passkey it just used from the others in the list, and it is
    a public identifier the authenticator hands to any site that asks: it is
    what ``allowCredentials`` publishes to an unauthenticated caller during a
    ceremony.
    """

    id: uuid.UUID
    credential_id: str
    rp_id: str
    # False means the passkey is orphaned: the relying-party ID moved or the deployment is no longer
    # configured for passkeys.
    is_usable: bool
    transports: list[str]
    backed_up: bool
    created_at: datetime
    last_used_at: datetime | None


class WebAuthnCredentialsPublic(SQLModel):
    data: list[WebAuthnCredentialPublic]
    count: int


class WebAuthnCredential(WebAuthnCredentialBase, PrimaryKeyMixin, CreatedAtMixin, table=True):
    """``rp_id`` is stored because authenticators scope passkeys to it; a credential with another
    ``rp_id`` is filtered out (see ``docs/sign-in.md``).
    """

    __tablename__ = "webauthn_credential"
    __table_args__ = (UniqueConstraint("user_id", "name", name="uq_webauthn_credential_user_name"),)

    user_id: uuid.UUID = Field(
        sa_column=Column(Uuid, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    )
    credential_id: str = Field(unique=True, index=True, max_length=MAX_CREDENTIAL_ID_LENGTH)
    # Unbounded, like ``user.hashed_password``: a COSE key carries its own algorithm, and an RSA key
    # is far longer than an EC one.
    public_key: str
    rp_id: str = Field(index=True, max_length=255)
    sign_count: int = Field(default=0)
    transports: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    # What the authenticator said at registration; nothing enforces on it.
    backed_up: bool = Field(default=False)
    aaguid: str | None = Field(default=None, max_length=64)
    last_used_at: datetime | None = _timestamp_field(default=None, column_kwargs={})


class WebAuthnChallenge(SQLModel, table=True):
    """The challenge is its own primary key and deleted on consumption so replays match nothing."""

    __tablename__ = "webauthn_challenge"

    challenge: str = Field(primary_key=True, max_length=255)
    ceremony: str = Field(max_length=32)
    user_id: uuid.UUID | None = Field(
        default=None,
        sa_column=Column(Uuid, ForeignKey("user.id", ondelete="CASCADE"), nullable=True, index=True),
    )
    created_at: datetime = _timestamp_field(
        default_factory=lambda: datetime.now(UTC),
        column_kwargs={"server_default": func.now()},
    )
    expires_at: datetime = Field(sa_type=UtcDateTime(), index=True)

    @field_validator("ceremony")
    @classmethod
    def _known_ceremony(cls, value: str) -> str:
        return _validate_membership(value, allowed=WEBAUTHN_CEREMONIES, kind="WebAuthn ceremony")


class OAuthPendingState(SQLModel, table=True):
    """Keyed by hash since the PKCE ``code_verifier`` is stored under it; deleted on consumption
    (RFC 9700, section 4.7.1).
    """

    __tablename__ = "oauth_pending_state"

    state_hash: str = Field(primary_key=True, max_length=64)
    # Compared after the row is claimed, like ``WebAuthnChallenge.ceremony``, so a state minted for
    # Google and returned to GitHub's callback is refused as such.
    provider: str = Field(max_length=255)
    code_verifier: str | None = Field(default=None, max_length=128)
    # The OpenID nonce the authorization request sent, which the exchange
    # checks the ID token against. Null for GitHub, which is not OpenID.
    nonce: str | None = Field(default=None, max_length=128)
    # Recorded rather than re-derived because the library's state store contract requires every
    # saved field back and configuration may change minutes later.
    openid_requested: bool
    # Kept so the exchange sends the URI the authorization request was built with, even across a
    # ``public_base_url`` change mid-flight.
    redirect_uri: str = Field(max_length=2048)
    created_at: datetime = _timestamp_field(
        default_factory=lambda: datetime.now(UTC),
        column_kwargs={"server_default": func.now()},
    )
    expires_at: datetime = Field(sa_type=UtcDateTime(), index=True)


class DashboardSession(Base):
    """The browser holds only an opaque HttpOnly cookie token and this table its SHA-256 hash;
    ``user_id`` is NOT NULL and CASCADE so deleting an identity revokes its sessions.
    """

    __tablename__ = "dashboard_sessions"

    token_hash: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class WorkspaceActivationState(Base):
    """Whether the workspace has activated is the first successful ``usage_logs`` row, so no second
    copy can disagree with the Activity page.
    """

    __tablename__ = "workspace_activation_state"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    first_presented_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    last_presented_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # Set by Skip and permanent: the guide is a first-run offer, so a workspace that turned it down
    # is not asked again.
    dismissed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # Rotated in place on each presentation so a workspace collects one "Setup guide" key. SET NULL
    # because deleting that key must not take this row or its dismissal with it.
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), default=None, index=True
    )
    # A plain DateTime(timezone=True) reads back naive on SQLite, which the dashboard then shows as
    # local time.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class WorkspaceMemberActivationState(Base):
    """Per person for members who may run requests without managing the workspace."""

    __tablename__ = "workspace_member_activation_state"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    first_presented_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    last_presented_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    dismissed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), default=None, index=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


__all__ = [
    "DeploymentAdminAccessPublic",
    "DeploymentUserOrganizationPublic",
    "DeploymentUserPublic",
    "DeploymentUserUpdateRequest",
    "DeploymentUsersPublic",
    "DOMAIN_PROOF_TTL",
    "DOMAIN_VERIFICATION_TXT_PREFIX",
    "INVITATION_STATUSES",
    "MAX_CREDENTIAL_ID_LENGTH",
    "MAX_WEBAUTHN_CREDENTIAL_NAME",
    "MembershipEndedReason",
    "MembershipGrant",
    "OAUTH_STATE_TTL_SECONDS",
    "MANAGEMENT_ROLES",
    "MAX_ORGANIZATION_DOMAINS",
    "MAX_WORKSPACE_ASSIGNMENTS",
    "MEMBERSHIP_ENDED_REASONS",
    "MEMBERSHIP_GRANTED_BY_CONNECTION",
    "MEMBERSHIP_GRANTED_BY_DOMAIN",
    "MEMBERSHIP_GRANTED_BY_FOUNDING",
    "MEMBERSHIP_GRANTED_BY_INVITATION",
    "MEMBERSHIP_GRANTED_BY_PROVISIONING",
    "MEMBERSHIP_GRANT_UNKNOWN",
    "MEMBERSHIP_INVITATION_DECLINED",
    "MEMBERSHIP_INVITATION_REVOKED",
    "MEMBERSHIP_REMOVED_BY_ADMIN",
    "ORGANIZATION_DOMAIN_ROLES",
    "ORGANIZATION_MEMBER_ROLES",
    "ORGANIZATION_MEMBER_STATUSES",
    "WORKSPACE_MEMBER_ROLES",
    "WEBAUTHN_CEREMONIES",
    "WEBAUTHN_CHALLENGE_TTL_SECONDS",
    "WORKSPACE_MEMBER_STATUSES",
    "AcceptInvitationRequest",
    "AcceptInvitationResultPublic",
    "AcceptedMembershipPublic",
    "ActiveOrganizationMemberPublic",
    "ActiveOrganizationMemberUpdateRequest",
    "ActiveOrganizationMembersPublic",
    "ActiveOrganizationUpdateRequest",
    "PrivateInferenceUpdateRequest",
    "CallerOrganizationMembershipPublic",
    "CallerOrganizationMembershipsPublic",
    "CallerWorkspaceMembershipPublic",
    "DashboardSession",
    "Invitation",
    "InvitationCreate",
    "InvitationNextStep",
    "InvitationPreviewPublic",
    "InvitationStatus",
    "InvitationUpdate",
    "InviteOrganizationMemberRequest",
    "InviteOrganizationMemberResultPublic",
    "OAuthPendingState",
    "Organization",
    "OrganizationCreate",
    "OrganizationCreateRequest",
    "OrganizationDomain",
    "OrganizationDomainCreate",
    "OrganizationDomainCreateRequest",
    "OrganizationDomainPublic",
    "OrganizationDomainRole",
    "OrganizationDomainUpdate",
    "OrganizationDomainUpdateRequest",
    "OrganizationDomainsPublic",
    "OrganizationMember",
    "OrganizationMemberCreate",
    "OrganizationMemberPublic",
    "OrganizationMemberRole",
    "OrganizationMemberUpdate",
    "OrganizationMembersPublic",
    "OrganizationMembershipContextPublic",
    "OrganizationPublic",
    "OrganizationUpdate",
    "OrganizationsPublic",
    "PendingOrganizationInvitationPublic",
    "PendingOrganizationInvitationsPublic",
    "SignInMeans",
    "SwitchActiveOrganizationRequest",
    "User",
    "UserCreate",
    "ValidateInvitationRequest",
    "WebAuthnCeremony",
    "WebAuthnChallenge",
    "WebAuthnCredential",
    "WebAuthnCredentialPublic",
    "WebAuthnCredentialUpdate",
    "WebAuthnCredentialsPublic",
    "Workspace",
    "WorkspaceActivationClassification",
    "WorkspaceActivationState",
    "WorkspaceAssignmentRequest",
    "WorkspaceCreate",
    "WorkspaceMember",
    "WorkspaceMemberActivationState",
    "WorkspaceMemberCreate",
    "WorkspaceMemberPublic",
    "WorkspaceMemberUpdate",
    "WorkspaceMemberRole",
    "WorkspaceMembersPublic",
    "WorkspacePublic",
    "WorkspaceUpdate",
    "WorkspacesPublic",
]
