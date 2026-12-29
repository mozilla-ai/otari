"""PKCE and state rest on one OAuthPendingState row per flow; a per-flow browser token cookie binds
the callback to its browser (RFC 9700 4.7.1).
"""

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from apron_auth import AuthorizationCallback, ProviderConfig, StoredStateClient
from apron_auth.errors import (
    INVALID_GRANT,
    AuthorizationResponseError,
    ConfigurationError,
    NonceValidationError,
    StateError,
    TokenExchangeError,
)
from apron_auth.models import OAuthPendingState as PendingState
from apron_auth.providers import github as apron_github
from apron_auth.providers import google as apron_google
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import OAUTH_PROVIDERS, GatewayConfig
from gateway.exceptions.identity_exceptions import (
    OAuthExchangeError,
    OAuthNotConfiguredError,
    OAuthProviderUnavailableError,
    OAuthStateError,
)
from gateway.log_config import logger
from gateway.models.identity import (
    EmailAssertion,
    ProviderIdentity,
    is_organization_connection_provider,
)
from gateway.models.tenancy import OAUTH_STATE_TTL_SECONDS
from gateway.repositories.identity.oauth_pending_state_repository import OAuthPendingStateRepository

# Scope sets must cover what the matching apron-auth identity handler reads back at callback:
# Google's userinfo, GitHub's /user and /user/emails.


@dataclass(frozen=True)
class BrowserAuthorization:
    """browser_token belongs in an HttpOnly cookie and nowhere script can read it."""

    url: str
    state: str
    browser_token: str


@dataclass(frozen=True)
class _Provider:
    """email_claim_trusted is true only when no tenant can set what the provider says about an
    address.
    """

    label: str
    scopes: tuple[str, ...]
    email_claim_trusted: bool


_PROVIDERS: dict[str, _Provider] = {
    "google": _Provider(label="Google", scopes=("openid", "email", "profile"), email_claim_trusted=True),
    "github": _Provider(label="GitHub", scopes=("read:user", "user:email"), email_claim_trusted=True),
}
# Asserted at import so a provider added to only one list fails on startup, not on the first request
# naming it.
assert set(_PROVIDERS) == set(OAUTH_PROVIDERS), "OAUTH_PROVIDERS and _PROVIDERS must name the same providers"


def provider_label(provider: str) -> str:
    """The value naming a provider is this deployment's key for an issuer, so no answer carries it."""
    known = _PROVIDERS.get(provider)
    if known is not None:
        return known.label
    if is_organization_connection_provider(provider):
        return "company sign-in"
    return "another sign-in method"


def trusts_email_claim(provider: str) -> bool:
    known = _PROVIDERS.get(provider)
    return known is not None and known.email_claim_trusted


def redirect_uri(config: GatewayConfig, provider: str) -> str:
    """Derived from public_base_url, never the request, so authorization and exchange send the same
    string; gateway.main redirects it to the dashboard.
    """
    return f"{base_url(config)}/auth/{provider}/callback"


def base_url(config: GatewayConfig) -> str:
    """May carry a path prefix (https://example.com/otari), so a root-absolute answer would send the
    callback to the wrong path.
    """
    return (config.public_base_url or "").rstrip("/")


def callback_landing_target(config: GatewayConfig, provider: str, query: str) -> str:
    """Built from effective_ui_base_url because the state is scoped to the origin that minted it,
    and relative to it since proxies may rewrite paths.
    """
    route = f"/sign-in/{quote(provider, safe='')}/callback"
    return config.ui_link(f"{route}?{query}" if query else route)


class DatabaseStateStore:
    """Rows are staged on the caller's transaction and never committed here, so a callback failing
    after consuming a state can roll it back and retry.
    """

    def __init__(self, pending: OAuthPendingStateRepository, provider: str) -> None:
        self._pending = pending
        self._provider = provider

    async def save(self, state: PendingState) -> None:
        if state.context:
            # The row has no column for extra state, so a caller relying on apron-auth's
            # save/consume round trip finds out at the write.
            msg = "A pending sign-in cannot carry state beyond the fields recorded here"
            raise ValueError(msg)
        now = datetime.now(UTC)
        # The sweep rides this write because it is the only one the table takes.
        await self._pending.delete_expired(now)
        await self._pending.stage(
            state_hash=state_hash(state.state),
            provider=self._provider,
            code_verifier=state.code_verifier,
            nonce=state.nonce,
            openid_requested=state.openid_requested,
            redirect_uri=state.redirect_uri,
            expires_at=now + timedelta(seconds=OAUTH_STATE_TTL_SECONDS),
        )

    async def consume(self, state_key: str) -> PendingState | None:
        """Claimed with one conditional DELETE so two replays cannot both find the row; the refusal
        rolls the delete back so the right callback still works.
        """
        claimed = await self._pending.claim(state_hash(state_key))
        if claimed is None:
            return None
        if claimed.provider != self._provider:
            logger.warning("OAuth state minted for %s was returned to %s", claimed.provider, self._provider)
            return None
        if claimed.expires_at <= datetime.now(UTC):
            return None
        if claimed.nonce is None and claimed.openid_requested:
            # The library reports a nonce/flag mismatch as a nonce failure; refusing here as no
            # longer pending tells the person to start again.
            logger.warning("OAuth %s state carried no nonce for an OpenID sign-in", claimed.provider)
            return None
        return PendingState(
            state=state_key,
            redirect_uri=claimed.redirect_uri,
            code_verifier=claimed.code_verifier,
            nonce=claimed.nonce,
            openid_requested=claimed.openid_requested,
            created_at=claimed.created_at.timestamp(),
        )


def state_hash(state: str) -> str:
    """SHA-256 hex of an already unguessable state, so a lookup key; a KDF would add nothing, and
    the table holds only digests.
    """
    return hashlib.sha256(state.encode()).hexdigest()


async def pending_flow_provider(pending: OAuthPendingStateRepository, state: str) -> str | None:
    """Reads without consuming; single use is still enforced by the conditional DELETE in consume,
    so a wrong guess only fails the exchange.
    """
    return await pending.get_provider(state_hash(state))


async def authorization_url(config: GatewayConfig, provider: str, *, db: AsyncSession) -> BrowserAuthorization:
    """Staged, not committed: the caller commits, so an authorization URL is never returned over a
    row that failed to write.
    """
    client = _client(config, provider, db)
    bound = await client.get_authorization_url(redirect_uri=redirect_uri(config, provider))
    return BrowserAuthorization(url=bound.url, state=bound.state, browser_token=bound.browser_token)


async def exchange_code(
    config: GatewayConfig,
    provider: str,
    *,
    code: str,
    state: str,
    browser_token: str | None,
    db: AsyncSession,
) -> ProviderIdentity:
    """The browser token is checked before the row is claimed or the provider called, so a callback
    from elsewhere redeems nothing and leaves the flow live.
    """
    client = _client(config, provider, db)
    try:
        tokens = await client.exchange_code(AuthorizationCallback(code=code, state=state), browser_token=browser_token)
        profile = await client.fetch_identity(tokens)
    except StateError as error:
        # Ahead of the catch-all, which would render a refused state as the provider not completing
        # sign-in.
        if browser_token is None:
            logger.warning(
                "Refused a %s callback the browser presented no flow token for: its cookie did not arrive, "
                "or no longer holds that sign-in",
                provider,
            )
        else:
            logger.warning("Refused a %s callback whose state names no sign-in this deployment is waiting on", provider)
        raise OAuthStateError from error
    except AuthorizationResponseError as error:
        # Also ahead of the catch-all: no code to redeem means nothing was asked of the provider.
        logger.warning("Refused a %s callback that states no authorization code", provider)
        raise OAuthExchangeError(provider_label(provider)) from error
    except NonceValidationError as error:
        # Also ahead of the catch-all: a token response not answering this deployment's request is a
        # refused sign-in, not an outage.
        logger.warning("Refused a %s token response whose ID token did not carry the request's nonce", provider)
        raise OAuthExchangeError(provider_label(provider)) from error
    except Exception as error:
        # Logged with the exception so an operator sees the provider's own error, which the response
        # deliberately omits.
        logger.warning("OAuth code exchange with %s failed", provider, exc_info=True)
        if provider_refused_the_code(error):
            raise OAuthExchangeError(provider_label(provider)) from error
        raise OAuthProviderUnavailableError(provider_label(provider)) from error

    try:
        return ProviderIdentity(
            provider=provider,
            subject=profile.subject or "",
            email=profile.email,
            full_name=profile.name,
            email_verified=EmailAssertion.from_claim(profile.email_verified),
        )
    except ValueError as error:
        logger.warning("Refused a %s identity that the link table cannot hold", provider)
        raise OAuthExchangeError(provider_label(provider)) from error


def provider_refused_the_code(error: Exception) -> bool:
    """Only invalid_grant means the code is invalid, expired or spent; invalid_client and
    unauthorized_client mean the client credentials were refused.
    """
    return isinstance(error, TokenExchangeError) and error.error_code == INVALID_GRANT


def require_configured(config: GatewayConfig, provider: str) -> None:
    client_id, client_secret = _credentials(config, provider)
    try:
        _provider_config(config, provider, client_id, client_secret)
    except ConfigurationError:
        raise OAuthNotConfiguredError.insecure_address(provider) from None


def _credentials(config: GatewayConfig, provider: str) -> tuple[str, str]:
    if provider not in _PROVIDERS:
        raise OAuthNotConfiguredError(provider)
    credentials = config.oauth_client_credentials(provider)
    if credentials is None:
        raise OAuthNotConfiguredError(provider)
    return credentials


def _provider_config(config: GatewayConfig, provider: str, client_id: str, client_secret: str) -> ProviderConfig:
    preset = apron_google.preset if provider == "google" else apron_github.preset
    provider_config = preset(
        client_id=client_id,
        client_secret=client_secret,
        scopes=list(_PROVIDERS[provider].scopes),
        redirect_uri=redirect_uri(config, provider),
    )
    return _as_configured_here(provider_config, provider)


def _client(config: GatewayConfig, provider: str, db: AsyncSession) -> StoredStateClient:
    client_id, client_secret = _credentials(config, provider)
    identity_handler = (
        apron_google.GoogleIdentityHandler() if provider == "google" else apron_github.GitHubIdentityHandler()
    )
    return StoredStateClient(
        _provider_config(config, provider, client_id, client_secret),
        DatabaseStateStore(OAuthPendingStateRepository(db), provider),
        identity_handler=identity_handler,
    )


def _as_configured_here(provider_config: ProviderConfig, provider: str) -> ProviderConfig:
    """Presets merge extra scopes and Google offline access over these; a refresh token here would
    be a durable credential nobody revokes.
    """
    return provider_config.model_copy(update={"scopes": list(_PROVIDERS[provider].scopes), "extra_params": {}})


__all__ = [
    "BrowserAuthorization",
    "DatabaseStateStore",
    "authorization_url",
    "base_url",
    "callback_landing_target",
    "exchange_code",
    "pending_flow_provider",
    "provider_label",
    "provider_refused_the_code",
    "redirect_uri",
    "require_configured",
    "state_hash",
    "trusts_email_claim",
]
