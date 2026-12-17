from typing import Annotated

from pydantic import BaseModel, Field

from gateway.core.settings_view import SettingsGroup, Shown


class RemoteSettings(BaseModel):
    remote_enabled: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Offer Otari Remote, which lets a person drive their coding-agent sessions from several clients through "
            "a runner on their own machine. Off removes its routes and its worker. Requires restart."
        ),
    )
    remote_retention_days: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=30,
        ge=1,
        le=3650,
        description="Days a Remote session is kept after its last event, with everything it recorded.",
    )
