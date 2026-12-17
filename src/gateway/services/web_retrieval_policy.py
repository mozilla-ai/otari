from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import TypeAlias

import httpx
import idna

IPAddress: TypeAlias = ipaddress.IPv4Address | ipaddress.IPv6Address

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_WEB_URL_LENGTH = 8192
# One allow- or block-list, from a workspace's policy or a request; the same bound the hosted
# WorkspaceWebSearchConfigUpdate uses.
MAX_WEB_SEARCH_DOMAINS = 100
# inet_aton stops at the first space and ignores the rest, so only a whole shorthand is handed to it.
_IPV4_SHORTHAND = re.compile(r"[0-9a-fA-FxX.]+")


class WebURLValidationError(ValueError): ...


class DomainRuleValidationError(ValueError): ...


class DisjointDomainAllowListsError(ValueError): ...


@dataclass(frozen=True, slots=True)
class CanonicalHost:
    value: str
    ip: IPAddress | None = None

    @property
    def is_ip(self) -> bool:
        return self.ip is not None

    @property
    def address(self) -> IPAddress | None:
        """A numeric shorthand stays a name, so stored rules, proxy exclusions and the URL keep its
        spelling, but it still names the address a resolver reads it as.
        """
        return self.ip if self.ip is not None else _ipv4_shorthand(self.value)

    @property
    def url_host(self) -> str:
        if isinstance(self.ip, ipaddress.IPv6Address):
            return f"[{self.value}]"
        return self.value


@dataclass(frozen=True, slots=True)
class CanonicalOrigin:
    scheme: str
    host: CanonicalHost
    port: int

    @property
    def authority(self) -> str:
        default_port = _DEFAULT_PORTS[self.scheme]
        if self.port == default_port:
            return self.host.url_host
        return f"{self.host.url_host}:{self.port}"


@dataclass(frozen=True, slots=True)
class CanonicalWebURL:
    url: httpx.URL
    origin: CanonicalOrigin

    @property
    def redirect_loop_key(self) -> tuple[str, str, int, bytes]:
        return (
            self.origin.scheme,
            self.origin.host.value,
            self.origin.port,
            self.url.raw_path,
        )

    @property
    def display_url(self) -> str:
        return str(self.url.copy_with(query=None, fragment=None))


def _contains_control_character(value: str) -> bool:
    return any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)


def _ipv4_shorthand(value: str) -> ipaddress.IPv4Address | None:
    """The address a resolver reads a numeric name such as ``127.1`` or ``0x7f000001`` as."""
    if not _IPV4_SHORTHAND.fullmatch(value):
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(value))
    except OSError:
        return None


def canonicalize_host(value: str, *, error_type: type[ValueError] = WebURLValidationError) -> CanonicalHost:
    """IPv6 scope identifiers are rejected because they are interface-local and cannot be a portable
    policy identity.
    """
    if not value or _contains_control_character(value):
        raise error_type("hostname is empty or contains a control character")
    if "%" in value and ":" in value:
        raise error_type("scoped IPv6 addresses are not allowed")

    try:
        parsed_ip = ipaddress.ip_address(value)
    except ValueError:
        parsed_ip = None
    if parsed_ip is not None:
        return CanonicalHost(value=parsed_ip.compressed, ip=parsed_ip)

    try:
        ascii_name = idna.encode(value, uts46=True, std3_rules=True).decode("ascii").lower()
    except idna.IDNAError as exc:
        raise error_type("hostname is not valid IDNA") from exc
    if ascii_name.endswith(".."):
        raise error_type("hostname may contain at most one terminal root dot")
    canonical_candidate = ascii_name[:-1] if ascii_name.endswith(".") else ascii_name
    if not canonical_candidate or ".." in canonical_candidate:
        raise error_type("hostname contains an empty label")

    try:
        mapped_ip = ipaddress.ip_address(canonical_candidate)
    except ValueError:
        return CanonicalHost(value=canonical_candidate)
    return CanonicalHost(value=mapped_ip.compressed, ip=mapped_ip)


def canonicalize_web_url(value: str, *, max_length: int = MAX_WEB_URL_LENGTH) -> CanonicalWebURL:
    """HTTPX's serialized path and query are kept byte-for-byte so signed URLs keep their meaning."""
    if not isinstance(value, str) or not value:
        raise WebURLValidationError("URL must be a non-empty string")
    if len(value) > max_length:
        raise WebURLValidationError(f"URL exceeds the {max_length}-character limit")
    if _contains_control_character(value):
        raise WebURLValidationError("URL contains a control character")

    try:
        parsed = httpx.URL(value)
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise WebURLValidationError("URL is malformed") from exc

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise WebURLValidationError("URL must use http or https")
    if not parsed.is_absolute_url or not parsed.host:
        raise WebURLValidationError("URL must be absolute and include a hostname")
    if parsed.userinfo:
        raise WebURLValidationError("URL user information is not allowed")

    host = canonicalize_host(parsed.host)
    try:
        explicit_or_default_port = parsed.port
    except httpx.InvalidURL as exc:
        raise WebURLValidationError("URL has an invalid port") from exc
    effective_port = explicit_or_default_port if explicit_or_default_port is not None else _DEFAULT_PORTS[scheme]
    if not 1 <= effective_port <= 65535:
        raise WebURLValidationError("URL port is outside the valid range")

    normalized_port = None if effective_port == _DEFAULT_PORTS[scheme] else effective_port
    try:
        normalized = parsed.copy_with(
            scheme=scheme,
            host=host.value,
            port=normalized_port,
            fragment=None,
        )
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise WebURLValidationError("URL authority is malformed") from exc

    return CanonicalWebURL(
        url=normalized,
        origin=CanonicalOrigin(scheme=scheme, host=host, port=effective_port),
    )


def resolve_redirect_url(current: CanonicalWebURL, location: str) -> CanonicalWebURL:
    if not location or _contains_control_character(location):
        raise WebURLValidationError("redirect Location is missing or malformed")
    try:
        joined = current.url.join(location)
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise WebURLValidationError("redirect Location is malformed") from exc
    return canonicalize_web_url(str(joined))


def canonicalize_domain_rule(value: str) -> CanonicalHost:
    """IP rules match only the exact canonical address; DNS rules cover the named host and
    subdomains.
    """
    if not isinstance(value, str) or not value:
        raise DomainRuleValidationError("domain rule must be a non-empty string")
    if _contains_control_character(value):
        raise DomainRuleValidationError("domain rule contains a control character")
    if any(character in value for character in "/?#@"):
        raise DomainRuleValidationError("domain rule must not include URL syntax")
    if value.startswith("[") or value.endswith("]"):
        if not (value.startswith("[") and value.endswith("]")):
            raise DomainRuleValidationError("domain rule has malformed IPv6 brackets")
        value = value[1:-1]
    return canonicalize_host(value, error_type=DomainRuleValidationError)


def _canonical_host(raw: str) -> str:
    """A leading dot is stripped, since .example.com has one reading and entries already cover
    subdomains.
    """
    candidate = raw.strip()
    if candidate.startswith("."):
        candidate = candidate[1:]
    return canonicalize_domain_rule(candidate).value


def read_domain_list(value: object) -> tuple[str, ...] | None:
    """A workspace's policy and a request's declaration both read their lists here, so a rule one
    accepts the other accepts too.
    """
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("a domain list must be a list of hostnames")
    if len(value) > MAX_WEB_SEARCH_DOMAINS:
        raise ValueError(f"at most {MAX_WEB_SEARCH_DOMAINS} domains are allowed")
    hosts: dict[str, None] = {}
    for raw in value:
        if not isinstance(raw, str):
            raise ValueError("a domain list must be a list of hostnames")
        try:
            hosts.setdefault(_canonical_host(raw), None)
        except DomainRuleValidationError as exc:
            raise ValueError(
                f"{raw.strip()!r} is not a bare valid hostname; give a domain such as 'example.com', "
                "with no scheme, port or path"
            ) from exc
    return tuple(hosts) or None


def domain_rule_matches(rule: CanonicalHost, host: CanonicalHost) -> bool:
    address = rule.address
    if address is not None and address == host.address:
        return True
    if rule.is_ip or host.is_ip:
        return False
    return host.value == rule.value or host.value.endswith(f".{rule.value}")


def narrower_allow_rule(first: CanonicalHost, second: CanonicalHost) -> CanonicalHost | None:
    """What both rules permit. Two spellings of one address share only that address: a numeric name
    such as ``134744072`` also reaches ``svc.134744072`` as a DNS suffix, which the other never granted.
    """
    if first.value == second.value and first.is_ip == second.is_ip:
        return first
    address = first.address
    if address is not None and address == second.address:
        return CanonicalHost(value=address.compressed, ip=address)
    if domain_rule_matches(first, second):
        return second
    if domain_rule_matches(second, first):
        return first
    return None


def canonicalize_domain_rules(values: list[str] | tuple[str, ...]) -> tuple[CanonicalHost, ...]:
    result: list[CanonicalHost] = []
    seen: set[tuple[str, bool]] = set()
    for value in values:
        rule = canonicalize_domain_rule(value)
        key = (rule.value, rule.is_ip)
        if key not in seen:
            result.append(rule)
            seen.add(key)
    return tuple(result)


def intersect_domain_allow_lists(
    first: tuple[CanonicalHost, ...] | None,
    second: tuple[CanonicalHost, ...] | None,
) -> tuple[CanonicalHost, ...] | None:
    """A disjoint pair fails explicitly rather than returning an empty tuple a caller might mistake
    for unrestricted access.
    """
    if first is None:
        return second
    if second is None:
        return first
    if not first:
        return second
    if not second:
        return first

    result: list[CanonicalHost] = []
    seen: set[tuple[str, bool]] = set()
    for left in first:
        for right in second:
            narrower = narrower_allow_rule(left, right)
            if narrower is not None:
                key = (narrower.value, narrower.is_ip)
                if key not in seen:
                    result.append(narrower)
                    seen.add(key)
    if not result:
        raise DisjointDomainAllowListsError("domain allow-lists do not overlap")
    return tuple(result)


def union_domain_block_lists(
    first: tuple[CanonicalHost, ...] | None,
    second: tuple[CanonicalHost, ...] | None,
) -> tuple[CanonicalHost, ...]:
    result: list[CanonicalHost] = []
    seen: set[tuple[str, bool]] = set()
    for rule in (*([] if first is None else first), *([] if second is None else second)):
        key = (rule.value, rule.is_ip)
        if key not in seen:
            result.append(rule)
            seen.add(key)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DomainPolicy:
    allowed: tuple[CanonicalHost, ...] = ()
    blocked: tuple[CanonicalHost, ...] = ()

    def permits(self, host: CanonicalHost) -> bool:
        if any(domain_rule_matches(rule, host) for rule in self.blocked):
            return False
        return not self.allowed or any(domain_rule_matches(rule, host) for rule in self.allowed)
