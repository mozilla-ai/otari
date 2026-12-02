"""The proxy the standard environment variables name for an outbound request.

For the clients that call otari.ai and keep ``trust_env=False``, so they never
read a ``.netrc`` credential or a certificate setting: the proxy is the one part
of the environment they take.
"""

import ipaddress
import urllib.request
from urllib.parse import urlsplit

import httpx

from gateway.log_config import logger

_PROXY_SCHEMES = ("http", "https")


def environment_proxy(url: str) -> str | None:
    """The proxy ``HTTPS_PROXY``, ``HTTP_PROXY`` or ``ALL_PROXY`` names for ``url``, or ``None``.

    A value without a scheme is an HTTP proxy, as curl reads it. ``None`` too
    when ``NO_PROXY`` exempts the host, and for a proxy that is not an HTTP one
    (SOCKS needs a package the gateway does not install) or does not parse, so
    a bad setting fails the call as unreachable rather than as a server error.
    """
    parts = urlsplit(url)
    proxies = urllib.request.getproxies_environment()
    if not parts.hostname or _exempt(parts.hostname, proxies.get("no", "")):
        return None
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    if not proxy:
        return None
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    try:
        scheme = httpx.URL(proxy).scheme
    except (httpx.InvalidURL, ValueError):
        # Never the value: a proxy URL may carry a password.
        logger.warning("Ignoring a proxy setting for an outbound request that is not a URL")
        return None
    if scheme not in _PROXY_SCHEMES:
        logger.warning("Ignoring a %s proxy for an outbound request: only HTTP proxies are supported", scheme)
        return None
    return proxy


def _exempt(host: str, no_proxy: str) -> bool:
    """Whether ``NO_PROXY`` names ``host``.

    An entry is ``*``, a host or a domain the host is under (with or without a
    leading dot, with or without a port), a bracketed IPv6 address, or an IP
    network in CIDR notation.
    """
    host = host.lower()
    for entry in no_proxy.split(","):
        name = entry.strip().lower()
        if name.startswith("["):
            name = name[1:].partition("]")[0]
        elif name.count(":") == 1:
            name = name.partition(":")[0]
        name = name.lstrip(".")
        if name == "*" or (name and (host == name or host.endswith(f".{name}"))):
            return True
        if "/" in name and _in_network(host, name):
            return True
    return False


def _in_network(host: str, network: str) -> bool:
    try:
        return ipaddress.ip_address(host) in ipaddress.ip_network(network, strict=False)
    except ValueError:
        return False
