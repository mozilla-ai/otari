"""Settings for identity: how a person signs in, and who their account belongs to."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from gateway.core.oauth_apps import parse_oauth_redirect
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown
from gateway.types.key_scope import DEFAULT_KEY_SCOPES, KeyScope, KeyScopeSet


class OAuthAppConfig(BaseModel):
    """An operator-registered public OAuth client. Only loopback ports may vary."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    redirect_uris: list[str] = Field(min_length=1, max_length=20)
    scopes: list[KeyScope] = Field(
        default_factory=lambda: list(DEFAULT_KEY_SCOPES),
        min_length=1,
        description="The scopes of each key the app is issued. An app key is never a service key.",
    )

    @field_validator("redirect_uris")
    @classmethod
    def validate_redirects(cls, values: list[str]) -> list[str]:
        for value in values:
            if parse_oauth_redirect(value) is None:
                raise ValueError(
                    "OAuth redirects must be valid HTTPS URLs (HTTP loopback allowed), "
                    "without credentials, query or fragment"
                )
        return values

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, values: list[KeyScope]) -> list[KeyScope]:
        return list(KeyScopeSet.checked(values, is_service_key=False))


class IdentitySettings(BaseModel):
    oauth_apps: Annotated[dict[Annotated[str, Field(min_length=1, max_length=128)], OAuthAppConfig], OMITTED] = Field(
        default_factory=dict,
        description="Registered OAuth apps, keyed by public client ID. Empty disables app authorization.",
    )

    oidc_allow_private_hosts: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Let an organization's own OIDC issuer be discovered at a private, loopback or link-local "
            "address, for an identity provider on the deployment's own network. Off by default, because "
            "an organization administrator types the issuer in rather than the operator choosing it."
        ),
    )

    turnstile_site_key: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "The public Cloudflare Turnstile site key. Set together with turnstile_secret_key, signup and "
            "resending a verification link require a solved captcha, and the bootstrap publishes this key so "
            "the dashboard renders the widget. Unset, the default, neither asks for one."
        ),
    )
    turnstile_secret_key: Annotated[SecretStr | None, SECRET] = Field(
        default=None,
        description=(
            "The Cloudflare Turnstile secret key paired with turnstile_site_key, used to verify a token "
            "with Cloudflare. Set both or neither."
        ),
    )

    @field_validator("turnstile_site_key", "turnstile_secret_key", mode="before")
    @classmethod
    def _blank_turnstile_key_is_unset(cls, value: object) -> object:
        """Read a blank key as unset, as ``${VAR}`` interpolation of an unset variable leaves one."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _turnstile_keys_come_in_pairs(self) -> Self:
        """Refuse half a captcha configuration, which would either never check a token or reject every signup."""
        if (self.turnstile_site_key is None) != (self.turnstile_secret_key is None):
            msg = (
                "turnstile_site_key and turnstile_secret_key must be set together: set both to require a "
                "captcha on signup, or neither"
            )
            raise ValueError(msg)
        return self

    @property
    def captcha_required(self) -> bool:
        """Whether signup and resending a verification link require a Turnstile token."""
        return self.turnstile_secret_key is not None
