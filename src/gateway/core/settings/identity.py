"""Settings for identity: how a person signs in, and who their account belongs to."""

from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gateway.core.link_urls import normalize_base_url
from gateway.core.oauth_apps import parse_oauth_redirect
from gateway.core.settings_view import OMITTED, SettingsGroup, Shown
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

    oauth_open_apps: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=False,
        description=(
            "Let an app connect with OAuth without being registered in oauth_apps. Its client ID is "
            "the origin of its HTTPS (or loopback HTTP) callback, the consent screen names that site "
            "as unverified, and its keys hold the default scopes."
        ),
    )

    mcp_server_enabled: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=True,
        description=(
            "Serve Otari's own MCP server at /mcp, where an agent holding a person's access token reads "
            "what that person sees on the dashboard. Read only. Asked once at startup."
        ),
    )

    oidc_allow_private_hosts: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Let an organization's own OIDC issuer be discovered at a private, loopback or link-local "
            "address, for an identity provider on the deployment's own network. Off by default, because "
            "an organization administrator types the issuer in rather than the operator choosing it."
        ),
    )

    organization_oidc_enabled: Annotated[bool, Shown(SettingsGroup.GENERAL)] = Field(
        default=True,
        description=(
            "Offer organizations their own OIDC sign-in connection: the Single sign-on page, and sign-in "
            "through a connection an organization saved. Off removes the page and those routes, so no "
            "organization can configure a connection or sign in through one. A member whose only credential "
            "is such a connection then cannot sign in at all. Stored connections are kept and work again "
            "when it is back on. Requires restart. Also settable via OTARI_ORGANIZATION_OIDC_ENABLED."
        ),
    )

    aws_waf_integration_url: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "AWS WAF application integration URL for the signup page SDK. Must be an absolute https URL "
            "with no credentials. Set together with aws_waf_captcha_api_key, or leave both empty."
        ),
    )

    aws_waf_captcha_api_key: Annotated[str | None, Shown(SettingsGroup.GENERAL)] = Field(
        default=None,
        description=(
            "Public AWS WAF CAPTCHA API key scoped to the frontend token domain. Set together with "
            "aws_waf_integration_url, or leave both empty."
        ),
    )

    @field_validator("aws_waf_integration_url")
    @classmethod
    def _validate_aws_waf_integration_url(cls, value: str | None) -> str | None:
        normalized = normalize_base_url(
            value,
            "aws_waf_integration_url",
            allow_query=False,
            strip_slashes=False,
        )
        if normalized is None:
            return None
        if urlsplit(normalized).scheme != "https":
            msg = "aws_waf_integration_url must use https"
            raise ValueError(msg)
        return normalized

    @field_validator("aws_waf_captcha_api_key")
    @classmethod
    def _validate_aws_waf_captcha_api_key(cls, value: str | None) -> str | None:
        normalized = (value or "").strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_aws_waf_pair(self) -> Self:
        if (self.aws_waf_integration_url is None) != (self.aws_waf_captcha_api_key is None):
            msg = "aws_waf_integration_url and aws_waf_captcha_api_key must both be set or both be empty"
            raise ValueError(msg)
        return self
