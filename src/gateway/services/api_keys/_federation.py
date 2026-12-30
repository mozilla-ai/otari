"""A member rule may name an unlisted issuer, checked only in its own token exchange; a refusal
never echoes the token.
"""

import base64
import binascii
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from apron_auth.errors import (
    ConfigurationError,
    IdentityFetchError,
    TokenExpiredError,
    TokenValidationError,
    TokenValidationReason,
)
from apron_auth.models import WorkloadIssuer
from apron_auth.workload import WorkloadTokenVerifier

from gateway.core.settings.api_keys import FederationIssuer
from gateway.models.api_keys import APIKeyFederationRule
from gateway.services.web_retrieval_network import (
    MAX_FEDERATION_FETCH_BYTES,
    BoundedFederationTransport,
    CheckedFederationTransport,
)

MAX_TOKEN_BYTES = 16 * 1024
# Platform identity tokens last an hour, so a far-off expiry means an issuer minting what is in
# effect a static secret.
MAX_TOKEN_LIFETIME_SECONDS = 24 * 3600
# Members choose these issuers, so the verifier cache is bounded; past it the least recently used is
# dropped.
MAX_MEMBER_ISSUERS = 256


class FederationRefusedError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class FederationUnavailableError(Exception): ...


@dataclass(frozen=True)
class FederatedIdentity:
    """``email`` is set only when the token marks it verified."""

    issuer: str
    audiences: tuple[str, ...]
    subject: str
    email: str | None
    expires_at: int


@dataclass(frozen=True)
class FederationMatch:
    api_key_id: str
    rule_ids: tuple[str, ...]


def _b64_json(segment: str) -> Any:
    padded = segment + "=" * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))


def unverified_issuer(token: str) -> str | None:
    """Read without verification, only to decide which path checks the credential; nothing here is
    trusted.
    """
    if len(token) > MAX_TOKEN_BYTES or token.count(".") != 2:
        return None
    header_segment, payload_segment, _ = token.split(".")
    try:
        header = _b64_json(header_segment)
        payload = _b64_json(payload_segment)
    except (ValueError, binascii.Error, UnicodeError, RecursionError):
        return None
    if not isinstance(header, dict) or not isinstance(payload, dict) or "alg" not in header:
        return None
    issuer = payload.get("iss")
    return issuer if isinstance(issuer, str) else None


TransportFactory = Callable[[str], httpx.AsyncBaseTransport]


def _bounded_transport_factory(factory: TransportFactory) -> TransportFactory:
    return lambda url: BoundedFederationTransport(factory(url), max_bytes=MAX_FEDERATION_FETCH_BYTES)


class FederatedTokenVerifier:
    """Member-chosen issuers' keys are always fetched with private hosts refused, and every fetch is
    capped at ``MAX_FEDERATION_FETCH_BYTES``.
    """

    def __init__(
        self,
        issuers: Sequence[FederationIssuer],
        *,
        audiences: Sequence[str],
        allow_private_hosts: bool = False,
        member_issuers: bool = False,
        transport_factory: TransportFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not audiences:
            msg = "A deployment verifying workload identity tokens must answer to at least one audience"
            raise ValueError(msg)
        self.issuers = tuple(issuers)
        self.audiences = tuple(audiences)
        self.allow_private_hosts = allow_private_hosts
        self.member_issuers = member_issuers
        self._clock = clock
        self._member_factory = _bounded_transport_factory(
            transport_factory or (lambda _url: CheckedFederationTransport(allow_private_hosts=False))
        )
        factory = _bounded_transport_factory(
            transport_factory or (lambda _url: CheckedFederationTransport(allow_private_hosts=allow_private_hosts))
        )
        self._by_issuer: dict[str, WorkloadTokenVerifier | None] = {}
        for entry in self.issuers:
            try:
                verifier = WorkloadTokenVerifier(
                    [WorkloadIssuer(issuer=entry.issuer, jwks_url=entry.jwks_uri)],
                    transport_factory=factory,
                    clock=clock,
                )
            except ConfigurationError:
                # Settings validation admits only https issuers, so only an unfetchable URL lands here.
                verifier = None
            self._by_issuer[entry.issuer] = verifier
        self._by_member_issuer: OrderedDict[str, WorkloadTokenVerifier | None] = OrderedDict()

    def _verifier_for_member_issuer(self, issuer: str) -> WorkloadTokenVerifier | None:
        if issuer in self._by_member_issuer:
            self._by_member_issuer.move_to_end(issuer)
            return self._by_member_issuer[issuer]
        try:
            verifier: WorkloadTokenVerifier | None = WorkloadTokenVerifier(
                [WorkloadIssuer(issuer=issuer)], transport_factory=self._member_factory, clock=self._clock
            )
        except ConfigurationError:
            # A member's rule admits only https issuers, so only an unfetchable URL lands here.
            verifier = None
        self._by_member_issuer[issuer] = verifier
        if len(self._by_member_issuer) > MAX_MEMBER_ISSUERS:
            self._by_member_issuer.popitem(last=False)
        return verifier

    async def verify(self, token: str, *, member_issuer: str | None = None) -> FederatedIdentity:
        """The token must name an audience this deployment answers to; ``member_issuer`` is trusted
        for this token alone.
        """
        issuer = unverified_issuer(token)
        if issuer is None:
            raise FederationRefusedError("federation_invalid_token")
        if issuer in self._by_issuer:
            verifier = self._by_issuer[issuer]
        elif self.member_issuers and member_issuer is not None and issuer == member_issuer:
            verifier = self._verifier_for_member_issuer(issuer)
        else:
            raise FederationRefusedError("federation_unknown_issuer")
        if verifier is None:
            raise FederationUnavailableError
        try:
            identity = await verifier.verify(token, audience=self.audiences)
        except TokenExpiredError as exc:
            raise FederationRefusedError("federation_expired") from exc
        except TokenValidationError as exc:
            if exc.reason is TokenValidationReason.AUDIENCE:
                raise FederationRefusedError("federation_wrong_audience") from exc
            raise FederationRefusedError("federation_invalid_token") from exc
        except IdentityFetchError as exc:
            raise FederationUnavailableError from exc
        if identity.expires_at - time.time() > MAX_TOKEN_LIFETIME_SECONDS:
            raise FederationRefusedError("federation_lifetime_too_long")
        email = identity.email.strip().lower() if identity.email and identity.email.strip() else None
        return FederatedIdentity(
            issuer=identity.issuer,
            audiences=identity.audiences,
            subject=identity.subject,
            email=email,
            expires_at=identity.expires_at,
        )


def rule_matches(rule: APIKeyFederationRule, identity: FederatedIdentity) -> bool:
    if rule.subject is None and rule.email is None:
        return False
    return (
        rule.issuer == identity.issuer
        and rule.audience in identity.audiences
        and (rule.subject is None or rule.subject == identity.subject)
        and (rule.email is None or (identity.email is not None and rule.email == identity.email))
    )


def match_federation_rules(rules: Iterable[APIKeyFederationRule], identity: FederatedIdentity) -> FederationMatch:
    """Rules of two keys matching one token are refused, since the token would then name no one key."""
    matched = [rule for rule in rules if rule_matches(rule, identity)]
    if not matched:
        raise FederationRefusedError("federation_no_rule")
    keys = {rule.api_key_id for rule in matched}
    if len(keys) != 1:
        raise FederationRefusedError("federation_ambiguous_rule")
    return FederationMatch(api_key_id=keys.pop(), rule_ids=tuple(sorted(rule.id for rule in matched)))
