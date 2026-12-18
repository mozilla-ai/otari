"""Request and response models of the organizations domain."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from gateway.models.tenancy import OrganizationMemberRole, WorkspaceMemberRole
from gateway.types.invitation_entry import InvitationState, ResendRefusal


class OrganizationRefusal(BaseModel):
    """The body of a request the organizations domain refuses."""

    detail: str = Field(description="Why the request was refused.")


class InvitationTokenRequest(BaseModel):
    """The body of every request that names an invitation by its link.

    One shape for reading, accepting and declining, because the token is the
    whole of what each of them takes.

    A ``POST`` with the token in the body rather than a ``GET`` with it in the
    URL: the token is a bearer-style credential, and a URL is one a proxy or an
    access log routinely retains, which a request body is not.
    """

    token: str = Field(description="The token from the invitation link.")


class InvitationWorkspacePublic(BaseModel):
    """One workspace an invitation offers membership in, and the role it grants there."""

    role: WorkspaceMemberRole = Field(description="The role the invitee holds in this workspace once they join.")
    workspace_id: uuid.UUID = Field(description="The workspace the invitee joins.")


class InvitationResendPublic(BaseModel):
    """Whether the caller may resend an invitation, and what stops them where they may not."""

    available_at: datetime | None = Field(
        description="When a resend becomes available. Carried only alongside a refusal of 'too_soon'."
    )
    refusal: ResendRefusal | None = Field(
        description="Why a resend is unavailable to this caller, or null where it is offered."
    )


class InvitationSenderPublic(BaseModel):
    """The account that last sent an invitation. It is named even after leaving the organization."""

    email: str | None = Field(description="The sender's address.")
    full_name: str | None = Field(description="The sender's name, where they gave one.")
    user_id: uuid.UUID = Field(description="The sender's account.")


class OrganizationInvitationPublic(BaseModel):
    """One unanswered invitation, as the organization that sent it sees it."""

    created_at: datetime = Field(description="When the invitation was first issued.")
    email: str = Field(description="The address the invitation was sent to.")
    expires_at: datetime = Field(description="When the invitation stops being acceptable.")
    id: uuid.UUID = Field(description="The invitation, for canceling or resending it.")
    invited_by: InvitationSenderPublic | None = Field(
        description="Who last sent the invitation, or null once their account no longer exists."
    )
    resend: InvitationResendPublic = Field(description="Whether this caller may resend this invitation.")
    role: OrganizationMemberRole = Field(description="The role the invitee holds in the organization once they join.")
    state: InvitationState = Field(description="Whether the invitation is still within its deadline.")
    workspaces: list[InvitationWorkspacePublic] = Field(
        description=(
            "The workspaces the invitation offers. A caller reading as a manager of one workspace sees "
            "that workspace's placement alone."
        )
    )


class OrganizationInvitationsPublic(BaseModel):
    """A page of an organization's unanswered invitations."""

    data: list[OrganizationInvitationPublic] = Field(description="The invitations on this page.")
    count: int = Field(description="How many unanswered invitations the organization has in all.")


class IssuedInvitationPublic(BaseModel):
    """An invitation as it was just issued or sent again."""

    accept_link: str | None = Field(
        description=(
            "The link to hand the invitee, carried only where this deployment cannot send it to them. "
            "Null otherwise, and never an answer to whether a message arrived."
        )
    )
    email: str = Field(description="The address the invitation is for.")
    invitation: OrganizationInvitationPublic = Field(description="The invitation itself, as the list carries it.")


class RefusedAddressPublic(BaseModel):
    """One address a bulk invite did not invite, and why."""

    code: str | None = Field(description="The refusal's stable code, where it has one, to map instead of the text.")
    detail: str = Field(description="Why this address was refused.")
    email: str = Field(description="The address as it was submitted.")


class BulkInvitationsPublic(BaseModel):
    """What inviting several addresses produced: every address submitted, in one of the two lists.

    Both lists keep the order the addresses were given in.
    """

    issued: list[IssuedInvitationPublic] = Field(description="The addresses that were invited.")
    refused: list[RefusedAddressPublic] = Field(description="The addresses that were not, each with its reason.")


class InvitationFactsPublic(BaseModel):
    """What the holder of an invitation link is told before they decide.

    Deliberately narrow: it answers a visitor whose only credential is the token, so it says
    nothing about whether the invited address holds an account anywhere.
    """

    invited_email: str = Field(description="The address this invitation was sent to.")
    inviter_email: str | None = Field(
        description="The address of whoever invited them, where that account is active and has proven it."
    )
    inviter_name: str | None = Field(description="The name of whoever invited them, where their account has one.")
    organization_name: str = Field(description="The organization they are invited to join.")
    proven_domains: tuple[str, ...] = Field(description="The email domains this organization has proven.")
    role: OrganizationMemberRole = Field(description="The role they hold in the organization once they join.")
    workspace_names: tuple[str, ...] = Field(description="The workspaces they join, A to Z.")


class AcceptedInvitationPublic(BaseModel):
    """What an invitee joined, for the page that confirmed it."""

    organization_id: uuid.UUID = Field(description="The organization they joined.")
    organization_name: str = Field(description="Its name.")
    role: OrganizationMemberRole = Field(description="The role they hold in it.")
