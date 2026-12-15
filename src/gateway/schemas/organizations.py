"""Request and response models of the organizations domain."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from gateway.models.tenancy import OrganizationMemberRole, WorkspaceMemberRole
from gateway.types.invitation_entry import InvitationState, ResendRefusal


class OrganizationRefusal(BaseModel):
    """The body of a request the organizations domain refuses."""

    detail: str = Field(description="Why the request was refused.")


class DeclineInvitationRequest(BaseModel):
    """The decline's body.

    A ``POST`` with the token in the body rather than a ``GET`` with it in the
    URL, matching the preview and the acceptance: the token is a bearer-style
    credential, and a URL is one a proxy or an access log routinely retains,
    which a request body is not.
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


class OrganizationInvitationPublic(BaseModel):
    """One unanswered invitation, as the organization that sent it sees it."""

    created_at: datetime = Field(description="When the invitation was first issued.")
    email: str = Field(description="The address the invitation was sent to.")
    expires_at: datetime = Field(description="When the invitation stops being acceptable.")
    id: uuid.UUID = Field(description="The invitation, for canceling or resending it.")
    resend: InvitationResendPublic = Field(description="Whether this caller may resend this invitation.")
    role: OrganizationMemberRole = Field(description="The role the invitee holds in the organization once they join.")
    state: InvitationState = Field(description="Whether the invitation is still within its deadline.")
    workspaces: list[InvitationWorkspacePublic] = Field(description="The workspaces the invitation offers.")


class OrganizationInvitationsPublic(BaseModel):
    """A page of an organization's unanswered invitations."""

    data: list[OrganizationInvitationPublic] = Field(description="The invitations on this page.")
    count: int = Field(description="How many unanswered invitations the organization has in all.")
