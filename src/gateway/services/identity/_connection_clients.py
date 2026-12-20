"""Config and handler both come from one connection's discovered metadata, so a handler never
answers for a config naming another issuer.
"""

from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime

import httpx
from apron_auth import (
    IdentityHandler,
    ProviderConfig,
    ServerMetadata,
    StoredStateClient,
)
from apron_auth.errors import ConfigurationError
from apron_auth.providers import oidc

from gateway.exceptions.identity_exceptions import SsoNotAddressableError
from gateway.models.identity import OIDCConnection, oidc_flow_provider
from gateway.repositories.identity import OAuthPendingStateRepository
from gateway.services.identity._discovery import DiscoveredProvider
from gateway.services.oauth_service import DatabaseStateStore, pending_flow_provider
from gateway.services.secret_box import decrypt_secret
from gateway.services.web_retrieval_network import (
    MAX_FEDERATION_FETCH_BYTES,
    BoundedFederationTransport,
    CheckedFederationTransport,
)

# Requested beyond openid for the display fields apron-auth's generic OIDC handler fills from the ID
# token and userinfo.
_SIGN_IN_SCOPES = ("email", "profile")

_HANDLER_CACHE_MAX = 256
# Keyed on (resolved_issuer, discovered_at) so connections sharing an issuer share a handler and a
# refreshed discovery is a new entry.
_handler_cache: OrderedDict[tuple[str, datetime], IdentityHandler] = OrderedDict()


def _transport_factory_for(*, allow_private_hosts: bool) -> Callable[[str], httpx.AsyncBaseTransport]:
    """One transport for every URL the library fetches, so the outbound checks and byte ceiling
    apply to token, keys and userinfo alike.
    """

    def factory(_url: str) -> httpx.AsyncBaseTransport:
        return BoundedFederationTransport(
            CheckedFederationTransport(allow_private_hosts=allow_private_hosts),
            max_bytes=MAX_FEDERATION_FETCH_BYTES,
        )

    return factory


def identity_handler_for(metadata: DiscoveredProvider, *, allow_private_hosts: bool) -> IdentityHandler:
    key = (metadata.resolved_issuer, metadata.discovered_at)
    cached = _handler_cache.get(key)
    if cached is not None:
        _handler_cache.move_to_end(key)
        return cached
    handler = oidc.identity_handler(
        ServerMetadata.model_validate(metadata.document),
        transport_factory=_transport_factory_for(allow_private_hosts=allow_private_hosts),
    )
    _handler_cache[key] = handler
    if len(_handler_cache) > _HANDLER_CACHE_MAX:
        _handler_cache.popitem(last=False)
    return handler


def _provider_config_for(
    connection: OIDCConnection, metadata: DiscoveredProvider, *, redirect_uri: str
) -> ProviderConfig:
    """oidc.preset sets issuer and require_iss from the document (RFC 9207), so the mix-up check is
    real rather than a no-op.
    """
    return oidc.preset(
        client_id=connection.client_id,
        client_secret=decrypt_secret(connection.encrypted_client_secret),
        scopes=list(_SIGN_IN_SCOPES),
        redirect_uri=redirect_uri,
        metadata=ServerMetadata.model_validate(metadata.document),
    )


def client_for(
    connection: OIDCConnection,
    metadata: DiscoveredProvider,
    *,
    pending: OAuthPendingStateRepository,
    redirect_uri: str,
    allow_private_hosts: bool,
) -> StoredStateClient:
    """Returns a StoredStateClient because the pending authorization must survive between the
    redirect and a separate callback request.
    """
    try:
        config = _provider_config_for(connection, metadata, redirect_uri=redirect_uri)
    except ConfigurationError as error:
        # RFC 8252: a deployment with no https address of its own cannot be signed in to; the
        # library's refusal is translated, not restated.
        raise SsoNotAddressableError from error
    handler = identity_handler_for(metadata, allow_private_hosts=allow_private_hosts)
    state_store = DatabaseStateStore(pending, oidc_flow_provider(connection.id))
    return StoredStateClient(
        config,
        state_store,
        identity_handler=handler,
        transport_factory=_transport_factory_for(allow_private_hosts=allow_private_hosts),
    )


__all__ = [
    "client_for",
    "identity_handler_for",
    "pending_flow_provider",
]
