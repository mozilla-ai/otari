"""The proxy the standard environment variables name for an outbound request.

For the clients that call otari.ai and keep ``trust_env=False``, so they never
read a ``.netrc`` credential or a certificate setting: the proxy is the one part
of the environment they take, read the way curl and urllib read it.
"""

import urllib.request
from urllib.parse import urlsplit

from gateway.log_config import logger

_PROXY_SCHEMES = ("http", "https")


def environment_proxy(url: str) -> str | None:
    """The proxy ``HTTPS_PROXY``, ``HTTP_PROXY`` or ``ALL_PROXY`` names for ``url``, or ``None``.

    ``None`` too when ``NO_PROXY`` exempts the host, and for a proxy that is not
    an HTTP one: SOCKS needs a package the gateway does not install.
    """
    parts = urlsplit(url)
    proxies = urllib.request.getproxies_environment()
    if not parts.hostname or urllib.request.proxy_bypass_environment(parts.hostname, proxies):
        return None
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    if not proxy:
        return None
    scheme = urlsplit(proxy).scheme
    if scheme not in _PROXY_SCHEMES:
        # The scheme only: a proxy URL may carry a password.
        logger.warning("Ignoring a %s proxy for an outbound request: only HTTP proxies are supported", scheme or "")
        return None
    return proxy
