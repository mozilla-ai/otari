from typing import Annotated

from pydantic import BaseModel, Field

from gateway.core.settings_view import SettingsGroup, Shown

INVITATION_MAIL_WINDOW_HOURS = 24


class OrganizationSettings(BaseModel):
    invitation_per_address_everywhere_per_day: Annotated[int | None, Shown(SettingsGroup.MAIL)] = Field(
        default=5,
        ge=1,
        description=(
            "Invitations one address may be sent in 24 hours, from every organization together (None "
            "disables this limit). A request over the limit is refused, and no invitation is created. "
            "Counted in rate_limit_store."
        ),
    )
    invitation_per_address_per_day: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=3,
        ge=1,
        description=(
            "Invitations one organization, and one inviting account, may each send to one address in 24 "
            "hours. It does not bound an address across organizations; "
            "invitation_per_address_everywhere_per_day does that. Counted in rate_limit_store."
        ),
    )
    invitation_per_day: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=100,
        ge=1,
        description=(
            "Invitations one organization, and one inviting account, may each ask for in 24 hours. Counted "
            "in rate_limit_store."
        ),
    )
    invitation_resend_limit: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=5,
        ge=1,
        description=(
            "How many times one invitation may be sent again after its first send. A deployment that "
            "also wants to bound how often an address hears from it sets invitation_per_address_per_day, "
            "which is counted over 24 hours rather than over the invitation's life."
        ),
    )
    invitation_resend_wait_minutes: Annotated[int, Shown(SettingsGroup.MAIL)] = Field(
        default=15,
        ge=1,
        description="How long to wait between sends of one invitation, in minutes.",
    )
