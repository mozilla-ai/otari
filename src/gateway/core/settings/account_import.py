"""Settings for importing an account from another gateway."""

from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from gateway.core.settings.providers import base_url_problem
from gateway.core.settings_view import SettingsGroup, Shown

DEFAULT_OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"


class AccountImportSettings(BaseModel):
    account_import_enabled: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=True,
        description=(
            "Offer Import from OpenRouter, which reads an OpenRouter account with a key an admin pastes. "
            "Requires restart."
        ),
    )
    account_import_openrouter_api_base: Annotated[str, Shown(SettingsGroup.TOOLS)] = Field(
        default=DEFAULT_OPENROUTER_API_BASE,
        description="Where the importer reads OpenRouter. For tests and local mocks only. Requires restart.",
    )

    @field_validator("account_import_openrouter_api_base")
    @classmethod
    def _api_base_is_safe(cls, value: str) -> str:
        """An https URL, or http on this machine, with no credentials, query or fragment."""
        normalized = value.strip().rstrip("/")
        if (problem := base_url_problem(normalized)) is not None:
            raise ValueError(problem)
        return normalized
