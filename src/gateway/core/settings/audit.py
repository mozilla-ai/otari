from typing import Annotated

from pydantic import BaseModel, Field

from gateway.core.settings_view import SettingsGroup, Shown


class AuditSettings(BaseModel):
    audit_retention_days: Annotated[int, Shown(SettingsGroup.GENERAL)] = Field(
        default=400,
        gt=0,
        description="Delete an audit event this many days after the change it records.",
    )
