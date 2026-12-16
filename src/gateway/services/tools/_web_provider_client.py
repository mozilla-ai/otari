"""One client serves every tenant, so its cookie jar stores nothing; an org key's ``api_base`` goes
through ``web_provider_client_for``.
"""

import httpx

from gateway.services.providers import owned_endpoint_http_client
from gateway.services.web_retrieval_network import NoCookieJar


def build_web_provider_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        cookies=NoCookieJar(),
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
    )


def web_provider_client_for(shared: httpx.AsyncClient | None, *, tenant_endpoint: bool) -> httpx.AsyncClient | None:
    return owned_endpoint_http_client() if tenant_endpoint else shared
