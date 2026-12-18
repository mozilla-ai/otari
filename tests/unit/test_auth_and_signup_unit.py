from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.core.addresses import same_address, stored_address
from gateway.core.link_urls import normalize_link_url
from gateway.models.identity import MAX_OIDC_ISSUER_LENGTH
from gateway.models.tenancy import DOMAIN_PROOF_TTL, InvitationNextStep, OrganizationDomain, SignInMeans
from gateway.schemas.identity import OIDCConnectionRequest
from gateway.services.organizations import InvitationMailLimit
from gateway.services.organizations._claimed_domains import ClaimedDomain, proven_domains
from gateway.services.tenancy.organization_service import InvitationClaimSettings, _invitation_outcome
from gateway.services.tenancy.verification_email import render_verification_email
from gateway.types.client_origin import ClientOrigin

_DEPLOYMENTS = [
    InvitationClaimSettings(terms_url=None, sign_in_providers=providers, can_deliver_links=can_deliver_links)
    for providers in ((), ("Google",))
    for can_deliver_links in (False, True)
]
_OUTCOMES = [
    _invitation_outcome(means, may_set_password=may_set_password, settings=settings)
    for means in SignInMeans
    for may_set_password in (False, True)
    for settings in _DEPLOYMENTS
]
_NOW = datetime(2026, 6, 1, 12, tzinfo=UTC)
_VERIFY_LINK = "https://gw.example.com/verify-email#token=abc"


def _claim(domain: str, *, verified_at: datetime | None) -> ClaimedDomain:
    return ClaimedDomain(domain=domain, verified_at=verified_at, enabled=True)


def _render_verification(**overrides: object) -> tuple[str, str, str]:
    message = render_verification_email(
        **{  # type: ignore[arg-type]
            "verify_link": _VERIFY_LINK,
            "expiry_hours": 48,
            "asset_root": None,
            **overrides,
        }
    )
    return message.subject, message.html, message.text


def _oidc_request(issuer: str) -> OIDCConnectionRequest:
    return OIDCConnectionRequest(
        issuer=issuer,
        client_id="a-client-id",
        client_secret="a-client-secret",
        display_name="Example IdP",
        default_role="member",
    )


def _issuer_of(length: int) -> str:
    prefix = "https://"
    return prefix + "a" * (length - len(prefix))


@pytest.mark.parametrize(
    ("seen", "stored"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:DB8::1", "2001:db8::1"),
        ("testclient", None),
        ("/run/otari.sock", None),
        (None, None),
    ],
)
def test_only_an_ip_address_is_stored(seen: str | None, stored: str | None) -> None:
    assert ClientOrigin(client_ip=seen).stored_ip == stored


@pytest.mark.parametrize(
    "url", ["https://example.com/terms", "http://example.com:8443/terms", "https://example.com:8443/terms"]
)
def test_an_absolute_web_address_is_accepted(url: str) -> None:
    assert normalize_link_url(f" {url} ", "terms_url") == url


@pytest.mark.parametrize(
    "url", ["https://:443/terms", "https://example.com:bad/terms", "javascript:alert(1)", "/terms"]
)
def test_a_link_with_no_usable_host_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match="^terms_url must be an absolute http\\(s\\) URL$"):
        normalize_link_url(url, "terms_url")


def test_a_credential_is_named_ahead_of_a_missing_host() -> None:
    with pytest.raises(ValueError, match="^terms_url must carry no username or password$"):
        normalize_link_url("https://operator:hunter2@:8080/terms", "terms_url")


@pytest.mark.parametrize("url", ["https://user:hunter2@example.com/terms", "https://hunter2@example.com:bad/terms"])
def test_a_link_refusal_never_repeats_the_value(url: str) -> None:
    with pytest.raises(ValueError) as refused:
        normalize_link_url(url, "terms_url")

    assert "hunter2" not in str(refused.value)


def test_invitation_sweep_reaches_every_step() -> None:
    assert {step for step, _ in _OUTCOMES} == set(InvitationNextStep)


def test_verifying_an_address_is_only_offered_where_the_link_can_be_delivered() -> None:
    assert all("password_reset" in ways_in for step, ways_in in _OUTCOMES if step is InvitationNextStep.VERIFY_EMAIL)


def test_a_step_that_names_no_ways_in_carries_none() -> None:
    assert all(ways_in == [] for step, ways_in in _OUTCOMES if not step.carries_ways_in)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("ada@example.com", "ada@example.com"),
        ("ada@example.com", "Ada@Example.com"),
        ("ada@example.com", "  ada@example.com  "),
    ],
)
def test_case_and_surrounding_space_are_the_same_address(first: str, second: str) -> None:
    assert same_address(first, second) is True


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("x@münchen.de", "x@xn--mnchen-3ya.de"),
        ("x@MÜNCHEN.de", "x@xn--mnchen-3ya.de"),
        ("x@ｅxample.test", "x@example.test"),
    ],
)
def test_an_internationalized_domain_and_its_punycode_are_the_same_address(first: str, second: str) -> None:
    assert same_address(first, second) is True
    assert stored_address(first) == stored_address(second)


def test_an_internationalized_domain_is_stored_as_punycode() -> None:
    assert stored_address("x@münchen.de") == "x@xn--mnchen-3ya.de"


def test_a_domain_that_punycodes_to_a_trailing_dot_is_refused() -> None:
    assert stored_address("x@example.com\u3002") is None


def test_two_different_addresses_are_not_the_same_address() -> None:
    assert same_address("ada@example.com", "bob@example.com") is False


@pytest.mark.parametrize(
    "value",
    [
        "not an address",
        "Ada <ada@example.com>",
        "ada@example.com, bob@example.com",
        "",
    ],
)
def test_a_value_that_is_not_an_address_matches_nothing_including_itself(value: str) -> None:
    assert same_address(value, value) is False
    assert same_address(value, "ada@example.com") is False
    assert same_address("ada@example.com", value) is False


def test_proven_domains_keeps_a_proof_exactly_the_ttl_old() -> None:
    claim = _claim("acme.test", verified_at=_NOW - DOMAIN_PROOF_TTL)
    assert proven_domains([claim], now=_NOW) == ("acme.test",)


def test_proven_domains_drops_an_expired_proof() -> None:
    claim = _claim("acme.test", verified_at=_NOW - DOMAIN_PROOF_TTL - timedelta(microseconds=1))
    assert proven_domains([claim], now=_NOW) == ()


def test_proven_domains_drops_a_claim_never_verified() -> None:
    claim = _claim("acme.test", verified_at=None)
    assert proven_domains([claim], now=_NOW) == ()


def test_proven_domains_agrees_with_proof_expired_at_the_boundary() -> None:
    verified_at = _NOW - DOMAIN_PROOF_TTL
    claim = _claim("acme.test", verified_at=verified_at)
    row = OrganizationDomain(
        organization_id=uuid.uuid4(), domain="acme.test", verification_token="token", verified_at=verified_at
    )

    assert proven_domains([claim], now=_NOW) == ("acme.test",)
    assert row.proof_expired(now=_NOW) is False


def test_render_verification_email_fills_every_placeholder() -> None:
    subject, html, text = _render_verification()

    assert "verify" in subject.lower()
    for rendered in (html, text):
        assert _VERIFY_LINK in rendered
        assert "2 days" in rendered
    assert "{{VERIFY_LINK}}" not in html
    assert "{{VALID_PERIOD}}" not in html


def test_render_verification_email_never_overstates_the_expiry() -> None:
    _, html, _ = _render_verification(expiry_hours=12)
    assert "12 hours" in html
    assert "1 day" not in html

    _, exact_two_days_html, _ = _render_verification(expiry_hours=48)
    assert "2 days" in exact_two_days_html


def test_an_oidc_issuer_that_fits_as_a_provider_is_accepted() -> None:
    request = _oidc_request(_issuer_of(MAX_OIDC_ISSUER_LENGTH))
    assert len(request.issuer) == MAX_OIDC_ISSUER_LENGTH


def test_an_oidc_issuer_one_character_too_long_to_name_a_provider_is_refused() -> None:
    with pytest.raises(ValidationError):
        _oidc_request(_issuer_of(MAX_OIDC_ISSUER_LENGTH + 1))


def test_oidc_connection_request_carries_no_sign_in_setting() -> None:
    assert "enabled" not in OIDCConnectionRequest.model_fields


@pytest.mark.asyncio
async def test_invitation_mail_limit_bounds_an_address_across_organizations() -> None:
    limit = InvitationMailLimit(InMemoryRateLimitStore(), per_organization=None, per_address=2)

    assert await limit.admit(uuid.uuid4(), "ada@example.com")
    assert await limit.admit(uuid.uuid4(), "ada@example.com")
    assert not await limit.admit(uuid.uuid4(), "ada@example.com")
    assert await limit.admit(uuid.uuid4(), "bob@example.com")


@pytest.mark.asyncio
async def test_invitation_mail_limit_bounds_an_organization_across_addresses() -> None:
    organization = uuid.uuid4()
    limit = InvitationMailLimit(InMemoryRateLimitStore(), per_organization=2, per_address=None)

    assert await limit.admit(organization, "a@example.com")
    assert await limit.admit(organization, "b@example.com")
    assert not await limit.admit(organization, "c@example.com")
    assert await limit.admit(uuid.uuid4(), "c@example.com")


@pytest.mark.asyncio
async def test_invitation_mail_refusal_by_org_limit_does_not_spend_address() -> None:
    full = uuid.uuid4()
    limit = InvitationMailLimit(InMemoryRateLimitStore(), per_organization=1, per_address=1)
    assert await limit.admit(full, "a@example.com")

    assert not await limit.admit(full, "b@example.com")
    assert await limit.admit(uuid.uuid4(), "b@example.com")


@pytest.mark.asyncio
async def test_invitation_mail_no_store_or_no_limits_admits_everything() -> None:
    organization = uuid.uuid4()
    unbound = InvitationMailLimit(None, per_organization=1, per_address=1)
    disabled = InvitationMailLimit(InMemoryRateLimitStore(), per_organization=None, per_address=None)

    for _ in range(3):
        assert await unbound.admit(organization, "a@example.com")
        assert await disabled.admit(organization, "a@example.com")
