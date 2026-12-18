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
    def __init__(self) -> None:
        super().__init__("You are not an active member of any organization")


class InvitationAddressMismatchError(TenancyForbiddenError):
    def __init__(self, invited_email: object):
        super().__init__(f"This invitation is for {invited_email}. Sign in as that address to accept it.")


class InvitationNeedsSsoSignInError(TenancyForbiddenError):
    def __init__(self, invited_email: object):
        super().__init__(
            f"Sign in through this organization's own connection as {invited_email} to accept this invitation."
        )


class InvitationNoLongerValidError(TenancyNotFoundError):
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


class MembershipUpdateError(TenancyValidationError): ...


class AccountDeletionLastOwnerError(TenancyConflictError):
    def __init__(self, organization_names: list[str]) -> None:
        super().__init__(
            "Make another member an owner of "
            + ", ".join(organization_names)
            + " before deleting your account, or the organization would have nobody to manage it"
        )


class AccountDeletionMembershipsChangedError(TenancyConflictError):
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
    """The message does not say why: on a multi-tenant deployment the admin asking is not the one
    who deactivated the account, and its state is not theirs to learn.
    """

    def __init__(self, identifier: object):
        super().__init__(f"{identifier} cannot hold a membership in this organization")


class OrganizationMemberAddressUnresolvedError(TenancyConflictError):
    def __init__(self, identifier: object):
        super().__init__(f"{identifier} changed while it was being invited. Try again.")


class OrganizationMemberAddressUnprovenError(TenancyConflictError):
    """A password set through an invitation link is only the inviting organization's word for the
    address, so a second organization must not take it.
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
    """The message names neither the other organization nor how to reach it, which is another
    tenant's business.
    """

    def __init__(self, identifier: object):
        super().__init__(
            f"{identifier} is at an email domain another organization has verified, so only that "
            "organization can invite it"
        )


class InvitedMembershipNeedsAcceptanceError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "This member has an invitation to accept, and accepting it is what makes the membership active, "
            "together with the workspaces it offers. Reissue the invitation first if it has expired."
        )


class SuspendedMembershipNeedsInvitationError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "A membership is made active again only where an owner or admin removed it and its holder has "
            "not refused an offer since. Invite the address again instead."
        )


class OrganizationDomainNotFoundError(TenancyNotFoundError):
    def __init__(self, organization_domain_id: object):
        super().__init__(f"Organization domain {organization_domain_id} not found")


class OrganizationDomainAlreadyClaimedError(TenancyConflictError):
    """The message does not name the other organization."""

    def __init__(self, domain: str):
        super().__init__(f"'{domain}' is already claimed")


class OrganizationDomainClaimedHereError(TenancyConflictError):
    def __init__(self, domain: str):
        super().__init__(f"'{domain}' is already claimed by this organization")


class TooManyOrganizationDomainsError(TenancyValidationError):
    """Every unverified claim is a name this deployment will run an outbound DNS query against on
    demand.
    """

    def __init__(self, limit: int):
        super().__init__(f"An organization may claim at most {limit} email domains")


class OrganizationDomainNotVerifiedError(TenancyValidationError):
    def __init__(self, domain: str):
        super().__init__(
            f"No matching TXT record was found at {domain}. Publish the record shown for this "
            "domain at its apex and try again; DNS changes can take a while to propagate."
        )


class UnregistrableDomainError(TenancyValidationError):
    def __init__(self, value: str):
        super().__init__(f"'{value}' is not a valid email domain")


class PublicEmailDomainError(TenancyValidationError):
    def __init__(self, domain: str):
        super().__init__(
            f"'{domain}' is a public email provider and cannot be claimed for auto-join. "
            "Use a domain your organization controls."
        )


class InvitationAlreadyPendingError(TenancyConflictError):
    def __init__(self, identifier: object):
        super().__init__(f"{identifier} already has a pending invitation. Reissue it to send a new link.")


class WorkspaceNameRequiredError(TenancyValidationError):
    """``Workspace.name`` is NOT NULL with no minimum length and SQLModel skips validation on table
    instances, so ``""`` would store a nameless workspace.
    """

    def __init__(self) -> None:
        super().__init__("A workspace name is required")


class ForeignTenancyError(TenancyError):
    """A 500 rather than a client error: nothing the caller sent is wrong, the deployment is pointed
    at a database it cannot serve.
    """

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class OrganizationNameRequiredError(TenancyValidationError):
    """The request's ``min_length=1`` admits a single space, so this stops a whitespace-only rename
    from reaching the column.
    """

    def __init__(self) -> None:
        super().__init__("An organization name is required")


class OrganizationNameInvalidError(TenancyValidationError):
    """The name travels into invitation emails, where a line break could start a line the inviter
    wrote rather than the deployment.
    """

    def __init__(self) -> None:
        super().__init__("An organization name cannot contain line breaks or other control characters")


class OrganizationSlugUnavailableError(TenancyConflictError):
    """Reported rather than retried: retrying means rolling back the whole unit of work
    (organization, owner membership, first workspace) to change one column.
    """

    def __init__(self) -> None:
        super().__init__("Could not allocate a unique organization slug; retry the request")


class WorkspaceInUseError(TenancyConflictError):
    """Restricted rather than cascaded on purpose: a workspace is a billing scope, and deleting one
    should not take the record of what was spent in it.
    """

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This workspace still holds API keys, usage, aliases or routing policies. "
            "Move or delete those first; they are kept rather than cascaded so a "
            "workspace's spend history survives it."
        )


_ON_THE_DEPLOYMENTS_DATABASE = (
    "One on the deployment's own database cannot be forgotten while that database is configured: if deleting it "
    "fails, the operator follows 'Forgetting a store whose database is gone' in the vector stores documentation."
)


class WorkspaceHoldsVectorStoresError(TenancyConflictError):
    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This workspace still holds vector stores, private ones included. A workspace owner or admin finds "
            "them all at GET /api/v1/workspaces/{workspace_id}/vector-stores and deletes them there, which "
            "removes their chunks from the vector database, or forgets the ones whose database is gone for good. "
            + _ON_THE_DEPLOYMENTS_DATABASE
        )


class LastWorkspaceError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("An organization keeps at least one workspace; create another before deleting this one")


class OrganizationInUseError(TenancyConflictError):
    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "Only an organization with no usage can be deleted. This one still holds usage, "
            "API keys, aliases or routing policies."
        )


class OrganizationHoldsVectorStoresError(TenancyConflictError):
    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "This organization's workspaces still hold vector stores, private ones included. A workspace owner "
            "or admin finds each workspace's at GET /api/v1/workspaces/{workspace_id}/vector-stores and deletes "
            "them there, which removes their chunks from the vector database, or forgets the ones whose "
            "database is gone for good. " + _ON_THE_DEPLOYMENTS_DATABASE
        )


class LastOrganizationError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Deleting this organization would leave you with no organization to act in")


class DefaultOrganizationDeletionError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("The deployment's default organization cannot be deleted")


class InvitationNotFoundError(TenancyNotFoundError):
    """One status for a wrong token, an unknown id and someone else's invitation, so a caller cannot
    probe which is true.
    """

    def __init__(self, identifier: object | None = None) -> None:
        if identifier is None:
            super().__init__(
                "This invitation link is not valid or has already been used. Ask whoever invited you for a new one."
            )
        else:
            super().__init__(f"{identifier} not found or already used")


class InvitationExpiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This invitation has expired. Ask whoever invited you for a new one.")


class InvitationAlreadyUsedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "This invitation has already been used or is no longer valid. "
            "Ask whoever invited you for a new one if you still need it."
        )


class InvitationClosedError(TenancyValidationError):
    def __init__(self, status: str) -> None:
        what = {
            "accepted": "was already accepted",
            "cancelled": "was already revoked or declined",
        }.get(status, "has been replaced by a newer one")
        super().__init__(f"This invitation {what}, so it cannot be revoked or reissued.")


class InvitationPasswordNotAcceptedError(TenancyValidationError):
    """Refused rather than applied: the inviter holds the link too, so letting it set a credential
    would let any admin take over the account it names.
    """

    def __init__(self, way_in: str) -> None:
        super().__init__(f"This link cannot set a password for this address. Accept without one, then {way_in}.")


class AddressAlreadyInvitedError(TenancyConflictError):
    """Raised whether or not the invitee has declined. A decline is recorded quietly, so this
    refusal must not be how an admin learns one happened.
    """

    def __init__(self, email: str) -> None:
        super().__init__(
            f"{email} already has an invitation to this organization. "
            "Resend it, or cancel it to invite with other terms."
        )


class DuplicateInvitationAddressError(TenancyValidationError):
    def __init__(self, email: str) -> None:
        super().__init__(f"{email} is listed more than once")


class InvitationsNeedSsoError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__(
            "This organization requires single sign-on (SSO). People join it by signing in through its connection."
        )


class InvitationLimitCeiling(StrEnum):
    ADDRESS = "address"
    DAILY = "daily"


class InvitationLimitError(TenancyError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS

    def __init__(self, ceiling: InvitationLimitCeiling) -> None:
        detail = (
            "This address has already been invited the most times allowed today."
            if ceiling is InvitationLimitCeiling.ADDRESS
            else "Too many invitations were asked for today. Try again tomorrow."
        )
        super().__init__(detail)


class InvitationResendLimitError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This invitation has been resent the most times allowed.")


class InvitationResendTooSoonError(TenancyConflictError):
    def __init__(self, available_at: datetime) -> None:
        shown = available_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
        super().__init__(f"This invitation can be resent at {shown} UTC.")


class InvitationRequestTooLargeError(TenancyValidationError):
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
    """A conflict rather than a 403: the caller may manage the workspace, the flow they ask to act
    on is simply retired.
    """


class WorkspaceActivationSpendIdentityRevokedError(TenancyConflictError):
    """``DELETE /api/v1/users`` soft-deletes the spend identity and switches off every key it holds,
    and issuing a key would revive it.
    """

    def __init__(self) -> None:
        super().__init__("Your spend identity has been deactivated on this deployment; ask an operator to restore it.")


class WorkspaceAlreadyActivatedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This workspace has already served a successful request")


class SignupRegistrationUnresolvedError(TenancyError):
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
