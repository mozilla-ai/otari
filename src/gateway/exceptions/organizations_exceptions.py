"""Errors the organization and workspace surfaces raise, and the HTTP status each carries."""

from datetime import UTC, datetime
from enum import StrEnum

from fastapi import status

from gateway.core.error_codes import MEMBER_ADDRESS_UNPROVEN
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class OrganizationNotFoundError(TenancyNotFoundError):
    def __init__(self, organization_id: object):
        super().__init__(f"Organization {organization_id} not found")


class NoActiveOrganizationError(TenancyNotFoundError):
    """The caller is an active member of no organization, so there is no organization for them to act in."""

    def __init__(self) -> None:
        super().__init__("You are not an active member of any organization")


class InvitationAddressMismatchError(TenancyForbiddenError):
    """An invitation opened by an account that does not hold the invited address.

    Names the address, because the person reading it holds the link that was sent there.
    """

    def __init__(self, invited_email: object):
        super().__init__(f"This invitation is for {invited_email}. Sign in as that address to accept it.")


class InvitationNeedsSsoSignInError(TenancyForbiddenError):
    """An invitation to an organization whose members sign in through its own connection."""

    def __init__(self, invited_email: object):
        super().__init__(
            f"Sign in through this organization's own connection as {invited_email} to accept this invitation."
        )


class InvitationNoLongerValidError(TenancyNotFoundError):
    """An invitation link cannot be used: it was never one, or it expired, was declined, cancelled or blocked.

    One answer for every case, so the link tells its holder nothing about which.
    """

    def __init__(self) -> None:
        super().__init__("This invitation is no longer valid")


class OrganizationMemberNotFoundError(TenancyNotFoundError):
    def __init__(self, organization_member_id: object):
        super().__init__(f"Organization member {organization_member_id} not found")


class WorkspaceNotFoundError(TenancyNotFoundError):
    def __init__(self, workspace_id: object):
        super().__init__(f"Workspace {workspace_id} not found")


class WorkspaceMemberNotFoundError(TenancyNotFoundError):
    def __init__(self, workspace_id: object, user_id: object):
        super().__init__(f"User {user_id} is not a member of workspace {workspace_id}")


class WorkspaceAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: str):
        super().__init__(f"A workspace named '{name}' already exists in this organization")


class WorkspaceMemberAlreadyExistsError(TenancyConflictError):
    def __init__(self, user_id: object):
        super().__init__(f"User {user_id} is already a member of this workspace")


class NotAuthorizedError(TenancyForbiddenError):
    def __init__(self, message: str = "Not enough privileges to perform this action"):
        super().__init__(message)


class MembershipUpdateError(TenancyValidationError):
    """A membership change the organization's own rules refuse (e.g. the last owner)."""


class AccountDeletionLastOwnerError(TenancyConflictError):
    """An account deletion that would leave an organization with members and no owner."""

    def __init__(self, organization_names: list[str]) -> None:
        super().__init__(
            "Make another member an owner of "
            + ", ".join(organization_names)
            + " before deleting your account, or the organization would have nobody to manage it"
        )


class AccountDeletionMembershipsChangedError(TenancyConflictError):
    """The account gained an organization membership during deletion."""

    def __init__(self) -> None:
        super().__init__("Your organization memberships changed during account deletion. Try again.")


class NotAnOrganizationMemberError(TenancyValidationError):
    def __init__(self, user_id: object):
        super().__init__(f"User {user_id} is not an active member of this organization")


class InvalidRoleError(TenancyValidationError):
    def __init__(self, role: str, allowed: set[str]):
        super().__init__(f"Invalid role '{role}'; expected one of {', '.join(sorted(allowed))}")


class OrganizationMemberAlreadyExistsError(TenancyConflictError):
    def __init__(self, identifier: object):
        super().__init__(f"{identifier} is already an active member of this organization")


class OrganizationMemberDeactivatedError(TenancyConflictError):
    """An address whose account is deactivated, so a membership would grant nothing it could use.

    The message does not say why: on a deployment with many tenants, the admin
    asking is not the one who deactivated the account, and the account's state
    is not theirs to learn.
    """

    def __init__(self, identifier: object):
        super().__init__(f"{identifier} cannot hold a membership in this organization")


class OrganizationMemberAddressUnresolvedError(TenancyConflictError):
    """Another write took and then released an address while it was being invited."""

    def __init__(self, identifier: object):
        super().__init__(f"{identifier} changed while it was being invited. Try again.")


class OrganizationMemberAddressUnprovenError(TenancyConflictError):
    """An address only another organization recorded, invited by a different one.

    A password chosen through an invitation link is the inviting organization's
    word for the address, and that organization's admins held the link. Letting a
    second organization take it as a member would hand them its access.

    The message says what would lift the refusal and nothing about the other
    organization, which is another tenant's business. It names the address rather
    than the caller, because the refusal is about somebody else's account: an
    admin who reads it otherwise tries to reset their own password.
    """

    error_code = MEMBER_ADDRESS_UNPROVEN

    def __init__(self, identifier: object):
        super().__init__(
            f"{identifier} has an account here whose address nobody has proved yet, so this organization "
            "cannot invite it. Nothing about your own account needs to change: ask the person who "
            f'holds {identifier} to sign in with a provider, or to choose a password through "Forgot your '
            'password?", and then invite them again.'
        )


class OrganizationMemberDomainClaimedError(TenancyConflictError):
    """An address at an email domain another organization has proven, invited by a different one.

    The message names neither the other organization nor how to reach it, which
    is another tenant's business.
    """

    def __init__(self, identifier: object):
        super().__init__(
            f"{identifier} is at an email domain another organization has verified, so only that "
            "organization can invite it"
        )


class InvitedMembershipNeedsAcceptanceError(TenancyConflictError):
    """Making active a membership whose holder has an invitation still to accept."""

    def __init__(self) -> None:
        super().__init__(
            "This member has an invitation to accept, and accepting it is what makes the membership active, "
            "together with the workspaces it offers. Reissue the invitation first if it has expired."
        )


class SuspendedMembershipNeedsInvitationError(TenancyConflictError):
    """Making active a suspended membership that an admin did not remove, or whose holder refused since."""

    def __init__(self) -> None:
        super().__init__(
            "A membership is made active again only where an owner or admin removed it and its holder has "
            "not refused an offer since. Invite the address again instead."
        )


class OrganizationDomainNotFoundError(TenancyNotFoundError):
    def __init__(self, organization_domain_id: object):
        super().__init__(f"Organization domain {organization_domain_id} not found")


class OrganizationDomainAlreadyClaimedError(TenancyConflictError):
    """Verifying a claim is refused while another organization's proof is live.

    The message does not name that organization.
    """

    def __init__(self, domain: str):
        super().__init__(f"'{domain}' is already claimed")


class OrganizationDomainClaimedHereError(TenancyConflictError):
    """This organization already holds a claim on the domain.

    Distinct from ``OrganizationDomainAlreadyClaimedError``, which is about
    somebody else's proven claim and deliberately says nothing about who: this
    one is about the caller's own row, which they can already see and act on, so
    it names the situation plainly.
    """

    def __init__(self, domain: str):
        super().__init__(f"'{domain}' is already claimed by this organization")


class TooManyOrganizationDomainsError(TenancyValidationError):
    """The organization is at its claim ceiling.

    A ceiling exists because every unverified claim is a name this deployment
    will run an outbound DNS query against on demand.
    """

    def __init__(self, limit: int):
        super().__init__(f"An organization may claim at most {limit} email domains")


class OrganizationDomainNotVerifiedError(TenancyValidationError):
    """The expected TXT record was not found at the claimed domain."""

    def __init__(self, domain: str):
        super().__init__(
            f"No matching TXT record was found at {domain}. Publish the record shown for this "
            "domain at its apex and try again; DNS changes can take a while to propagate."
        )


class UnregistrableDomainError(TenancyValidationError):
    def __init__(self, value: str):
        super().__init__(f"'{value}' is not a valid email domain")


class PublicEmailDomainError(TenancyValidationError):
    """A free provider cannot be claimed, whoever proves what.

    Separate from ``UnregistrableDomainError`` because the two need different
    things from the admin: one is a typo to correct, the other is a domain that
    will never be allowed however it is spelled.
    """

    def __init__(self, domain: str):
        super().__init__(
            f"'{domain}' is a public email provider and cannot be claimed for auto-join. "
            "Use a domain your organization controls."
        )


class InvitationAlreadyPendingError(TenancyConflictError):
    """The address already has a live, unexpired invitation, so a fresh one is refused rather than piled on.

    Distinct from ``OrganizationMemberAlreadyExistsError``: that message says
    "already an active member", which is false for an address that is only
    ``invited``. Resending is reissuing that invitation, which the message
    says; once the existing invitation's own expiry has passed, a fresh invite
    supersedes it directly instead of raising this.
    """

    def __init__(self, identifier: object):
        super().__init__(f"{identifier} already has a pending invitation. Reissue it to send a new link.")


class WorkspaceNameRequiredError(TenancyValidationError):
    """A workspace name that is absent, null, or blank once trimmed.

    ``Workspace.name`` is NOT NULL and carries no minimum length, and SQLModel
    skips validation when constructing a table instance, so without this a
    ``{"name": null}`` update reaches the column as a NOT NULL violation and a
    ``{"name": ""}`` create stores a nameless workspace.
    """

    def __init__(self) -> None:
        super().__init__("A workspace name is required")


class ForeignTenancyError(TenancyError):
    """The database holds organizations this deployment did not provision.

    A 500 rather than a client error, because nothing the caller sent is wrong:
    the deployment is pointed at a database it cannot serve, and that is an
    operator's problem to fix before any request can succeed.
    """

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class OrganizationNameRequiredError(TenancyValidationError):
    """An organization name that is absent, null, or blank once trimmed.

    The request's ``min_length=1`` admits a single space, so this is what stops a
    whitespace-only rename from reaching the column, in the same way
    ``WorkspaceNameRequiredError`` does for a workspace.
    """

    def __init__(self) -> None:
        super().__init__("An organization name is required")


class OrganizationNameInvalidError(TenancyValidationError):
    """An organization name carrying a control character, such as a line break.

    The name travels into invitation emails, where a line break could start a
    line the inviter wrote rather than the deployment.
    """

    def __init__(self) -> None:
        super().__init__("An organization name cannot contain line breaks or other control characters")


class OrganizationSlugUnavailableError(TenancyConflictError):
    """A created organization's derived slug collided with one already stored.

    The slug is the name reduced to a stem plus four random bytes, so two
    organizations may share a name and a collision needs the same stem *and*
    the same suffix. Reported rather than retried because retrying means
    rolling back the whole unit of work (the organization, the owner
    membership, and the first workspace) to change one column, and the caller
    can simply send the request again.
    """

    def __init__(self) -> None:
        super().__init__("Could not allocate a unique organization slug; retry the request")


class WorkspaceInUseError(TenancyConflictError):
    """A workspace still holds request-plane rows, which are ON DELETE RESTRICT.

    Keys, usage, aliases and policies are restricted rather than cascaded on
    purpose: a workspace is a billing scope, and deleting one should not take
    the record of what was spent in it with it. So this is a real refusal with a
    real reason, not the integrity error escaping as a 500.
    """

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This workspace still holds API keys, usage, aliases or routing policies. "
            "Move or delete those first; they are kept rather than cascaded so a "
            "workspace's spend history survives it."
        )


class WorkspaceHoldsVectorStoresError(TenancyConflictError):
    """A workspace still holds vector stores, which are ON DELETE RESTRICT so their chunks are never lost track of."""

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This workspace still holds vector stores, private ones included. A workspace owner or admin finds "
            "them all at GET /api/v1/workspaces/{workspace_id}/vector-stores and deletes them there, which "
            "removes their chunks from the vector database, or forgets the ones whose database is gone for good."
        )


class LastWorkspaceError(TenancyValidationError):
    """Deleting this workspace would leave the organization without one."""

    def __init__(self) -> None:
        super().__init__("An organization keeps at least one workspace; create another before deleting this one")


class OrganizationInUseError(TenancyConflictError):
    """An organization's workspaces still hold request-plane rows, which are ON DELETE RESTRICT.

    ``WorkspaceInUseError``'s rule one level up: only an organization nothing has
    been recorded against can go.
    """

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "Only an organization with no usage can be deleted. This one still holds usage, "
            "API keys, aliases or routing policies."
        )


class OrganizationHoldsVectorStoresError(TenancyConflictError):
    """An organization's workspaces still hold vector stores, which are ON DELETE RESTRICT."""

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This organization's workspaces still hold vector stores, private ones included. A workspace owner "
            "or admin finds each workspace's at GET /api/v1/workspaces/{workspace_id}/vector-stores and deletes "
            "them there, which removes their chunks from the vector database, or forgets the ones whose "
            "database is gone for good."
        )


class LastOrganizationError(TenancyValidationError):
    """Deleting this organization would leave the caller in none."""

    def __init__(self) -> None:
        super().__init__("Deleting this organization would leave you with no organization to act in")


class DefaultOrganizationDeletionError(TenancyValidationError):
    """The organization first boot provisions is the deployment's own, and stays."""

    def __init__(self) -> None:
        super().__init__("The deployment's default organization cannot be deleted")


class InvitationNotFoundError(TenancyNotFoundError):
    """No invitation matches the token or id given.

    One status for "wrong token", "unknown id", and "someone else's
    invitation", for the same reason ``TenancyNotFoundError`` gives every
    cross-tenant lookup one status: distinguishing them would let a caller
    probe for which is true.
    """

    def __init__(self, identifier: object | None = None) -> None:
        if identifier is None:
            super().__init__(
                "This invitation link is not valid or has already been used. Ask whoever invited you for a new one."
            )
        else:
            super().__init__(f"{identifier} not found or already used")


class InvitationExpiredError(TenancyValidationError):
    """The invitation's ``expires_at`` has passed."""

    def __init__(self) -> None:
        super().__init__("This invitation has expired. Ask whoever invited you for a new one.")


class InvitationAlreadyUsedError(TenancyValidationError):
    """The invitation is not ``pending`` (already accepted, cancelled, or expired)."""

    def __init__(self) -> None:
        super().__init__(
            "This invitation has already been used or is no longer valid. "
            "Ask whoever invited you for a new one if you still need it."
        )


class InvitationClosedError(TenancyValidationError):
    """An owner or admin acting on an invitation that was accepted, revoked, declined or replaced.

    The inviter's counterpart to ``InvitationAlreadyUsedError``, whose message
    speaks to the invitee.
    """

    def __init__(self, status: str) -> None:
        what = {
            "accepted": "was already accepted",
            "cancelled": "was already revoked or declined",
        }.get(status, "has been replaced by a newer one")
        super().__init__(f"This invitation {what}, so it cannot be revoked or reissued.")


class InvitationPasswordNotAcceptedError(TenancyValidationError):
    """A password sent with an accept for an address the link may not claim.

    Either the address already has a way to sign in, or another organization
    knows the identity. Refused rather than applied: the inviter holds the link
    too, so letting it set a credential there would let any admin take over the
    account it names.
    """

    def __init__(self, way_in: str) -> None:
        super().__init__(f"This link cannot set a password for this address. Accept without one, then {way_in}.")


class AddressAlreadyInvitedError(TenancyConflictError):
    """This organization already holds an invitation for the address.

    Raised whether or not the invitee has declined it.
    A decline is recorded quietly, so this refusal must not be how an admin learns one happened.
    """

    def __init__(self, email: str) -> None:
        super().__init__(
            f"{email} already has an invitation to this organization. "
            "Resend it, or cancel it to invite with other terms."
        )


class DuplicateInvitationAddressError(TenancyValidationError):
    """One invitation request named the same address more than once."""

    def __init__(self, email: str) -> None:
        super().__init__(f"{email} is listed more than once")


class InvitationsNeedSsoError(TenancyForbiddenError):
    """The organization requires single sign-on, so its admins do not hand out invitations."""

    def __init__(self) -> None:
        super().__init__(
            "This organization requires single sign-on (SSO). People join it by signing in through its connection."
        )


class InvitationLimitCeiling(StrEnum):
    """Which daily ceiling on inviting an address was reached.

    ADDRESS is the narrower cap on inviting one particular address in a day.
    DAILY is the organization's or the inviting account's overall cap for the day.
    """

    ADDRESS = "address"
    DAILY = "daily"


class InvitationLimitError(TenancyError):
    """An organization, an inviting account, or one address has reached its daily invitation ceiling."""

    status_code = status.HTTP_429_TOO_MANY_REQUESTS

    def __init__(self, ceiling: InvitationLimitCeiling) -> None:
        detail = (
            "This address has already been invited the most times allowed today."
            if ceiling is InvitationLimitCeiling.ADDRESS
            else "Too many invitations were asked for today. Try again tomorrow."
        )
        super().__init__(detail)


class InvitationResendLimitError(TenancyConflictError):
    """An invitation has already been resent the most times the deployment's settings allow."""

    def __init__(self) -> None:
        super().__init__("This invitation has been resent the most times allowed.")


class InvitationResendTooSoonError(TenancyConflictError):
    """A resend was asked for before the deployment's wait since the invitation's last send had passed."""

    def __init__(self, available_at: datetime) -> None:
        shown = available_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
        super().__init__(f"This invitation can be resent at {shown} UTC.")


class InvitationRequestTooLargeError(TenancyValidationError):
    """One invitation request named more addresses or workspaces than it may, or named a workspace twice."""

    @classmethod
    def too_many_addresses(cls, limit: int) -> "InvitationRequestTooLargeError":
        return cls(f"A single request may invite at most {limit} addresses")

    @classmethod
    def too_many_workspaces(cls, limit: int) -> "InvitationRequestTooLargeError":
        return cls(f"A single request may offer at most {limit} workspaces")

    @classmethod
    def duplicate_workspace(cls, workspace_id: object) -> "InvitationRequestTooLargeError":
        return cls(f"Workspace {workspace_id} is offered more than once")


class WorkspaceActivationUnavailableError(TenancyConflictError):
    """The first-request setup guide is not on offer for this workspace.

    The deployment turned it off, the workspace is classified out of it, or
    someone dismissed it. A conflict rather than a 403: the caller is allowed to
    manage this workspace, the flow they are asking to act on is simply retired,
    and the message says which of the three it was.
    """


class WorkspaceActivationSpendIdentityRevokedError(TenancyConflictError):
    """The caller's spend identity was revoked by an operator, so the guide issues them no key.

    ``DELETE /api/v1/users`` soft-deletes it and switches off every key it holds. Issuing a
    key would revive it, so the guide answers as the member key route and the Playground do.
    """

    def __init__(self) -> None:
        super().__init__("Your spend identity has been deactivated on this deployment; ask an operator to restore it.")


class WorkspaceAlreadyActivatedError(TenancyConflictError):
    """A request in this workspace has already succeeded, so the guide is finished.

    Reached by a browser tab left open across the first successful request, which
    is the one caller likely to ask a retired guide for a credential.
    """

    def __init__(self) -> None:
        super().__init__("This workspace has already served a successful request")


class SignupRegistrationUnresolvedError(TenancyError):
    """The identity that took an address during a registration cannot be found."""

    def __init__(self) -> None:
        super().__init__("A signup address was released while it was being registered")


__all__ = [
    "AccountDeletionLastOwnerError",
    "AccountDeletionMembershipsChangedError",
    "AddressAlreadyInvitedError",
    "DefaultOrganizationDeletionError",
    "DuplicateInvitationAddressError",
    "ForeignTenancyError",
    "InvalidRoleError",
    "InvitationAlreadyPendingError",
    "InvitationAlreadyUsedError",
    "InvitationClosedError",
    "InvitationExpiredError",
    "InvitationLimitCeiling",
    "InvitationAddressMismatchError",
    "InvitationLimitError",
    "InvitationNeedsSsoSignInError",
    "InvitationNoLongerValidError",
    "InvitationNotFoundError",
    "InvitationPasswordNotAcceptedError",
    "InvitationRequestTooLargeError",
    "InvitationResendLimitError",
    "InvitationResendTooSoonError",
    "InvitationsNeedSsoError",
    "InvitedMembershipNeedsAcceptanceError",
    "LastOrganizationError",
    "LastWorkspaceError",
    "MembershipUpdateError",
    "NoActiveOrganizationError",
    "NotAnOrganizationMemberError",
    "NotAuthorizedError",
    "OrganizationDomainAlreadyClaimedError",
    "OrganizationDomainClaimedHereError",
    "OrganizationDomainNotFoundError",
    "OrganizationDomainNotVerifiedError",
    "OrganizationInUseError",
    "OrganizationMemberAddressUnprovenError",
    "OrganizationMemberAddressUnresolvedError",
    "OrganizationMemberAlreadyExistsError",
    "OrganizationMemberDeactivatedError",
    "OrganizationMemberDomainClaimedError",
    "OrganizationMemberNotFoundError",
    "OrganizationNameInvalidError",
    "OrganizationNameRequiredError",
    "OrganizationNotFoundError",
    "OrganizationSlugUnavailableError",
    "PublicEmailDomainError",
    "SignupRegistrationUnresolvedError",
    "SuspendedMembershipNeedsInvitationError",
    "TooManyOrganizationDomainsError",
    "UnregistrableDomainError",
    "WorkspaceActivationUnavailableError",
    "WorkspaceAlreadyActivatedError",
    "WorkspaceAlreadyExistsError",
    "WorkspaceInUseError",
    "WorkspaceMemberAlreadyExistsError",
    "WorkspaceMemberNotFoundError",
    "WorkspaceNameRequiredError",
    "WorkspaceNotFoundError",
]
