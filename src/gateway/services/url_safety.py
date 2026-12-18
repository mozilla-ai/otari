"""A check resolves the host once, so it does not stop DNS rebinding alone: clients that must not be
re-pointed dial the address that was checked.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import ParseResult, parse_qsl, quote, urlencode, urlparse, urlsplit, urlunsplit

from gateway.core.config import parse_bool_env
from gateway.core.env import otari_env
from gateway.core.settings.providers import https_or_loopback_problem
from gateway.core.settings.tools import PrivateHostEntry, canonical_host, parse_mcp_private_hosts


def redact_url_secrets(value: str) -> str:
    """A lone userinfo component is masked whole as likely a bearer token; every query value is
    masked, since no key denylist can be complete.
    """
    try:
        parts = urlsplit(value)
    except ValueError:
        return "***"

    netloc = parts.netloc
    if parts.username is not None or parts.password is not None:
        # Taken as written, not via SplitResult.port, which raises ValueError on a malformed port;
        # this runs on stored URLs and must not raise.
        host_and_port = parts.netloc.rpartition("@")[2]
        if parts.password is not None:
            netloc = f"{parts.username or ''}:***@{host_and_port}"
        else:
            netloc = f"***@{host_and_port}"

    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        # quote_via with '*' left safe keeps the mask readable ('***', not '%2A%2A%2A').
        query = urlencode([(key, "***") for key, _ in pairs], quote_via=quote, safe="*")

    if netloc == parts.netloc and query == parts.query:
        return value
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def redact_chained_url_secrets(value: str) -> str:
    """fsspec chains URLs with ``::`` and each link can carry its own credentials. A ``::`` inside a
    password or a query value splits it across two links, so a chain with a link that does not stand
    alone, or with a query or fragment before its last link, is masked whole.
    """
    links = value.split("::")
    if not all(_is_whole_link(link) for link in links) or any("?" in link or "#" in link for link in links[:-1]):
        return "***"
    return "::".join(redact_url_secrets(link) for link in links)


def _is_whole_link(link: str) -> bool:
    try:
        parts = urlsplit(link)
        _ = parts.port
    except ValueError:
        return False
    return bool(parts.netloc) or "@" not in link.partition("/")[0]


class UnsafeURLError(ValueError): ...


class UnresolvableHostError(UnsafeURLError): ...


def _authority_detail(label: str) -> str:
    return (
        f"{label} URL is not valid: write the host as a name, an IPv4 address, or an IPv6 "
        "address in brackets, for example https://[2400:8901::1]:8787/"
    )


def _parse_safe_url(url: str, *, label: str) -> ParseResult:
    """An unbracketed IPv6 host ends at its first colon, leaving a hostname the caller never wrote
    for a resolver to answer.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        raise UnsafeURLError(_authority_detail(label)) from None

    try:
        # NOTE: The port is validated only when it is read.
        _ = parsed.port
    except ValueError:
        host_and_port = parsed.netloc.rpartition("@")[2]
        # A well-formed unbracketed authority holds one colon at most, so
        # anything beyond that is an IPv6 address written without brackets.
        if "[" not in host_and_port and host_and_port.count(":") > 1:
            raise UnsafeURLError(_authority_detail(label)) from None
        raise UnsafeURLError(f"{label} URL port must be a number from 0 to 65535") from None

    return parsed


_DEFAULT_PORTS = {"http": 80, "https": 443}
# AWS's IPv6 metadata service sits in a ULA range and Alibaba Cloud's in shared space, which no
# range test below calls link-local.
_NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")
_METADATA_ADDRESSES = frozenset({ipaddress.ip_address("fd00:ec2::254"), ipaddress.ip_address("100.100.100.200")})


@dataclass(frozen=True, slots=True)
class PrivateHosts:
    entries: frozenset[PrivateHostEntry]

    def admits(self, host: str | None, port: int | None, scheme: str) -> bool:
        if not host:
            return False
        name = canonical_host(host)
        effective_port = port if port is not None else _DEFAULT_PORTS.get(scheme.lower())
        return (name, None) in self.entries or (name, effective_port) in self.entries


def mcp_private_hosts() -> PrivateHosts:
    return _parsed_private_hosts(otari_env("MCP_PRIVATE_HOSTS", ""))


@lru_cache(maxsize=4)
def _parsed_private_hosts(raw: str) -> PrivateHosts:
    return PrivateHosts(parse_mcp_private_hosts(raw))


def never_admitted_reason(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """An IPv6 address carrying an IPv4 one (IPv4-mapped, 6to4, NAT64) is read as the IPv4 address,
    since a translator delivers it there.
    """
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        elif addr.sixtofour is not None:
            addr = addr.sixtofour
        elif addr in _NAT64_PREFIX:
            addr = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    if addr in _METADATA_ADDRESSES:
        return "a cloud metadata address"
    if addr.is_link_local:
        return "link-local"
    if addr.is_unspecified:
        return "unspecified (0.0.0.0/::)"
    if addr.is_multicast:
        return "multicast"
    return None


async def validate_mcp_url(
    url: str,
    *,
    has_authorization_token: bool,
    label: str = "MCP server",
    private_hosts: PrivateHosts | None = None,
) -> None:
    """A host that does not resolve is refused, since a later lookup could answer with an internal
    address; clients pin the address they connect to.
    """
    parsed = _parse_safe_url(url, label=label)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise UnsafeURLError(f"{label} URL must use http or https, got {scheme!r}")
    if scheme == "http" and has_authorization_token:
        raise UnsafeURLError(f"{label} URL must use https when a credential travels with it")

    host = parsed.hostname
    if not host:
        raise UnsafeURLError(f"{label} URL must include a hostname")
    if host.endswith("."):
        # The pinned transport dials the name without the dot, so a URL written with one never connects.
        raise UnsafeURLError(f"{label} host {host!r} ends with a dot; write the host without it")
    listed = private_hosts is not None and private_hosts.admits(host, parsed.port, scheme)

    try:
        literal = ipaddress.ip_address(host)
        addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [literal]
    except ValueError:
        # Before resolving: platforms read 0177.0.0.1 or 127.1 differently, and single-label or
        # .local names mean something only on the gateway's network.
        problem = None if listed else _host_text_problem(host.rstrip(".").lower())
        if problem is not None:
            raise UnsafeURLError(
                f"{label} {problem}; rejecting to prevent SSRF. The {label} must be on a public address."
            ) from None
        addresses = await _resolve_all_async(host)
        if not addresses:
            raise UnresolvableHostError(
                f"{label} host {host!r} could not be resolved at validation time; "
                "rejecting to avoid DNS-rebinding (a later lookup could resolve to a "
                "private address)."
            )

    for addr in addresses:
        if listed:
            reason = never_admitted_reason(addr)
            if reason is not None:
                raise UnsafeURLError(
                    f"{label} host {host!r} resolves to {addr} which is {reason}, which is refused even for "
                    "a host in mcp_private_hosts."
                )
            continue
        reason = _blocked_reason(addr)
        if reason is not None:
            raise UnsafeURLError(
                f"{label} host {host!r} resolves to {addr} which is {reason}; "
                f"rejecting to prevent SSRF. The {label} must be on a public address."
            )


def _blocked_reason(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    # Order matters: is_private is True for unspecified, loopback and link-local too, so more
    # specific labels go first.
    if addr.is_unspecified:
        return "unspecified (0.0.0.0/::)"
    if addr.is_loopback:
        return "loopback"
    if addr.is_link_local:
        return "link-local"
    if addr.is_multicast:
        return "multicast"
    if addr.is_private:
        return "in a private range (RFC 1918 / ULA)"
    if addr.is_reserved:
        return "in a reserved range"
    # Catches what the tests above miss, such as RFC 6598 shared space (100.64.0.0/10),
    # which CGNAT, Tailscale and some cluster networks use.
    if not addr.is_global:
        return "outside the public address space"
    return None


def _allow_web_search_private_hosts() -> bool:
    return otari_env("WEB_SEARCH_ALLOW_PRIVATE_HOSTS", "false").lower() in {"1", "true", "yes"}


async def _resolve_all_async(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, None)
    except socket.gaierror:
        return []
    out: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for info in infos:
        sockaddr = info[4]
        try:
            out.append(ipaddress.ip_address(sockaddr[0]))
        except ValueError:
            continue
    return out


async def validate_outbound_fetch_url(url: str) -> None:
    """Loopback is blocked because the gateway has no legitimate reason to fetch search results from
    itself.
    """
    parsed = _parse_safe_url(url, label="fetch")
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise UnsafeURLError(f"fetch URL must use http or https, got {scheme!r}")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("fetch URL must include a hostname")

    if _allow_web_search_private_hosts():
        return

    await _reject_internal_host(host, host_label="fetch", override_var="OTARI_WEB_SEARCH_ALLOW_PRIVATE_HOSTS")


async def _reject_internal_host(host: str, *, host_label: str, override_var: str) -> None:
    """An unresolvable host is rejected (DNS-rebinding TOCTOU); validate_mcp_url does not use this
    since no setting relaxes it.
    """
    try:
        literal = ipaddress.ip_address(host)
        addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [literal]
    except ValueError:
        addresses = await _resolve_all_async(host)
        if not addresses:
            raise UnsafeURLError(
                f"{host_label} host {host!r} could not be resolved; rejecting to avoid "
                f"DNS-rebinding. Set {override_var}=true to override."
            ) from None

    for addr in addresses:
        reason = _blocked_reason(addr)
        if reason is not None:
            raise UnsafeURLError(
                f"{host_label} host {host!r} resolves to {addr} which is {reason}; "
                f"rejecting to prevent SSRF. Set {override_var}=true to override."
            )


def _allow_provider_private_hosts() -> bool:
    # Defaults to allow-all, unlike the MCP gates, since home-lab use needs private endpoints; the
    # shared parser makes a spelling like off enable the gate.
    return parse_bool_env(otari_env("PROVIDER_ALLOW_PRIVATE_HOSTS", "true"))


async def validate_provider_api_base(url: str) -> None:
    """Skipped before shape validation so allow-all imposes none on api_base; not a general egress
    control since chat dispatch is not gated.
    """
    if _allow_provider_private_hosts():
        return

    parsed = _parse_safe_url(url, label="provider api_base")
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise UnsafeURLError(f"provider api_base must use http or https, got {scheme!r}")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("provider api_base must include a hostname")

    await _reject_internal_host(host, host_label="provider api_base", override_var="OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS")


async def validate_federation_url(url: str, *, allow_private_hosts: bool = False) -> None:
    """The JWKS location comes from the issuer's discovery document, so it is checked like any URL
    the gateway did not write itself.
    """
    parsed = _parse_safe_url(url, label="federation")
    if parsed.scheme.lower() != "https":
        raise UnsafeURLError("federation URL must use https")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("federation URL must include a hostname")
    if allow_private_hosts:
        return
    await _reject_internal_host(host, host_label="federation", override_var="OTARI_FEDERATION_ALLOW_PRIVATE_HOSTS")


def validate_public_https_url_shape(url: str, *, label: str) -> None:
    """A screen for URLs read in bulk from a public listing, not the SSRF check: whoever dials the
    URL still runs validate_mcp_url.
    """
    parsed = _parse_safe_url(url, label=label)
    if parsed.scheme.lower() != "https":
        raise UnsafeURLError(f"{label} URL must use https")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeURLError(f"{label} URL must not carry credentials")
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise UnsafeURLError(f"{label} URL must include a hostname")
    problem = _host_text_problem(host)
    if problem is not None:
        raise UnsafeURLError(f"{label} {problem}")


def _host_text_problem(host: str) -> str | None:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host or host.endswith((".localhost", ".local", ".internal")):
            return f"host {host!r} is a local name"
        # No top-level domain is a number, so this is an address in a short or non-decimal form (127.1, 0x7f.1).
        if host.rpartition(".")[2].isdigit() or host.rpartition(".")[2].startswith("0x"):
            return f"host {host!r} is an address written as a name"
        return None
    reason = _blocked_reason(literal)
    return None if reason is None else f"host {host!r} is {reason}"


def validate_credential_address(url: str, *, label: str) -> None:
    _parse_safe_url(url, label=label)
    problem = https_or_loopback_problem(url)
    if problem is not None:
        raise UnsafeURLError(f"{label} URL {problem}")
