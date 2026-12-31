"""Unit tests for `gateway.services.url_safety`."""

import ipaddress

import pytest

from gateway.services import url_safety
from gateway.services.url_safety import (
    UnsafeURLError,
    redact_url_secrets,
    validate_federation_url,
    validate_mcp_url,
    validate_outbound_fetch_url,
    validate_provider_api_base,
    validate_public_https_url_shape,
)


async def _public(_host: str) -> list[object]:
    return [ipaddress.ip_address("93.184.216.34")]


@pytest.mark.asyncio
async def test_public_https_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(url_safety, "_resolve_all_async", _public)
    await validate_mcp_url("https://example.com/mcp", has_authorization_token=True)


@pytest.mark.asyncio
async def test_public_http_accepted_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(url_safety, "_resolve_all_async", _public)
    await validate_mcp_url("http://example.com/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_public_http_rejected_with_token() -> None:
    with pytest.raises(UnsafeURLError, match="https"):
        await validate_mcp_url("http://example.com/mcp", has_authorization_token=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["http://127.0.0.1:9201/mcp", "http://[::1]:9201/mcp", "http://127.8.9.10/mcp"])
async def test_loopback_rejected(url: str) -> None:
    with pytest.raises(UnsafeURLError, match="loopback"):
        await validate_mcp_url(url, has_authorization_token=False)


@pytest.mark.asyncio
async def test_a_name_resolving_to_loopback_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import ipaddress

    from gateway.services import url_safety

    async def _loopback(_host: str) -> list[object]:
        return [ipaddress.ip_address("127.0.0.1")]

    monkeypatch.setattr(url_safety, "_resolve_all_async", _loopback)
    with pytest.raises(UnsafeURLError, match="loopback"):
        await validate_mcp_url("http://loopback.example.com:8000/mcp", has_authorization_token=False)


# The spellings seen used against a deployment: the gateway's own host, written so a naive check misses it.
LOOPBACK_SPELLINGS = ["127.1", "0177.0.0.1", "[::1]", "0x7f.0.0.1", "2130706433", "localhost", "[::ffff:127.0.0.1]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("host", LOOPBACK_SPELLINGS)
async def test_every_loopback_spelling_is_rejected(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    """Resolved by the system resolver where it is resolved at all, as in production."""
    monkeypatch.setenv("OTARI_MCP_ALLOW_LOOPBACK", "true")
    with pytest.raises(UnsafeURLError, match="loopback|written as a name|local name|private"):
        await validate_mcp_url(f"http://{host}:8000/mcp", has_authorization_token=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["localhost", "gateway", "otel-collector", "api.internal", "printer.local", "127.1"])
async def test_a_local_or_address_shaped_name_is_rejected_before_any_lookup(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    """Such a name means something only on the gateway's own network, or reads differently per platform."""
    from gateway.services import url_safety

    async def _never(_host: str) -> list[object]:
        raise AssertionError("resolved")

    monkeypatch.setattr(url_safety, "_resolve_all_async", _never)
    with pytest.raises(UnsafeURLError, match="local name|written as a name"):
        await validate_mcp_url(f"http://{host}:8000/mcp", has_authorization_token=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:9201/mcp", "https://10.0.0.5/mcp", "https://100.64.0.1/mcp", "https://[fd00::1]/mcp"],
)
async def test_the_retired_mcp_flags_open_nothing(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """A tenant chooses every URL this check sees, so no operator setting relaxes it."""
    monkeypatch.setenv("OTARI_MCP_ALLOW_LOOPBACK", "true")
    monkeypatch.setenv("OTARI_MCP_ALLOW_PRIVATE_HOSTS", "true")
    with pytest.raises(UnsafeURLError, match="public address"):
        await validate_mcp_url(url, has_authorization_token=False)


@pytest.mark.asyncio
async def test_rfc1918_rejected() -> None:
    for ip in ("10.0.0.5", "172.16.5.5", "192.168.1.1"):
        with pytest.raises(UnsafeURLError, match="private"):
            await validate_mcp_url(f"https://{ip}/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_link_local_rejected() -> None:
    with pytest.raises(UnsafeURLError, match="link-local"):
        await validate_mcp_url("https://169.254.169.254/latest/", has_authorization_token=False)


@pytest.mark.asyncio
async def test_ipv6_link_local_rejected() -> None:
    with pytest.raises(UnsafeURLError, match="link-local"):
        await validate_mcp_url("https://[fe80::1]/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_shared_address_space_rejected() -> None:
    for ip in ("100.64.0.1", "100.100.100.200", "100.127.255.254"):
        with pytest.raises(UnsafeURLError, match="public address space"):
            await validate_mcp_url(f"https://{ip}/mcp", has_authorization_token=False)
        with pytest.raises(UnsafeURLError, match="public address space"):
            await validate_outbound_fetch_url(f"https://{ip}/")


@pytest.mark.asyncio
async def test_non_http_scheme_rejected() -> None:
    with pytest.raises(UnsafeURLError, match="http or https"):
        await validate_mcp_url("ftp://example.com/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_no_host_rejected() -> None:
    with pytest.raises(UnsafeURLError, match="hostname"):
        await validate_mcp_url("https:///mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_the_label_names_the_surface_the_url_was_written_for() -> None:
    """A caller that is not an MCP server must not tell its admin about one."""
    with pytest.raises(UnsafeURLError, match="guardrail endpoint host"):
        await validate_mcp_url(
            "https://169.254.169.254/",
            has_authorization_token=False,
            label="guardrail endpoint",
        )


@pytest.mark.asyncio
async def test_the_default_label_leaves_the_mcp_wording_alone() -> None:
    """Pinned because the label is what a future caller is tempted to rename."""
    with pytest.raises(UnsafeURLError, match="MCP server URL must use http or https"):
        await validate_mcp_url("ftp://example.com/mcp", has_authorization_token=False)


@pytest.mark.parametrize(
    "url",
    [
        # An unbracketed IPv6 host ends at its first colon, so the host reads as
        # "2400", which a resolver answers with 0.0.9.96.
        "http://2400:8901::1:8787/mcp",
        "http://2400:8901::1/mcp",
        "http://[::1:8787/mcp",
    ],
)
@pytest.mark.asyncio
async def test_malformed_authority_rejected_for_its_shape(url: str) -> None:
    with pytest.raises(UnsafeURLError, match="IPv6 address in brackets"):
        await validate_mcp_url(url, has_authorization_token=False)


@pytest.mark.asyncio
async def test_bracketed_ipv6_literal_accepted() -> None:
    await validate_mcp_url("http://[2400:8901::1]:8787/mcp", has_authorization_token=False)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:bad/mcp",
        "https://example.com:99999/mcp",
        # The host is written correctly, so only the port is wrong.
        "https://[2400:8901::1]:bad/mcp",
    ],
)
@pytest.mark.asyncio
async def test_port_that_is_not_a_number_rejected(url: str) -> None:
    with pytest.raises(UnsafeURLError, match="port must be a number"):
        await validate_mcp_url(url, has_authorization_token=False)


@pytest.mark.asyncio
async def test_shape_is_validated_before_the_address() -> None:
    """An unbracketed IPv6 host is reported as malformed, not as an address the resolver never saw."""
    with pytest.raises(UnsafeURLError, match="IPv6 address in brackets"):
        await validate_mcp_url("http://2400:8901::1:8787/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_every_validator_refuses_a_malformed_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    # The provider gate is opt-in, and in its default allow-all state it
    # deliberately imposes no shape on an operator's api_base.
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    for check in (
        validate_outbound_fetch_url("http://2400:8901::1:8787/page"),
        validate_provider_api_base("http://2400:8901::1:8787/v1"),
        validate_federation_url("https://2400:8901::1:8787/.well-known/jwks.json"),
    ):
        with pytest.raises(UnsafeURLError, match="IPv6 address in brackets"):
            await check


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["true", "on"])
async def test_web_search_private_override_reads_otari_prefix(monkeypatch: pytest.MonkeyPatch, spelling: str) -> None:
    # Same gate, web-search fetch path: rejected by default, allowed by the env
    # override that the promoted web_search_allow_private_hosts field mirrors.
    monkeypatch.delenv("OTARI_WEB_SEARCH_ALLOW_PRIVATE_HOSTS", raising=False)
    with pytest.raises(UnsafeURLError, match="private"):
        await validate_outbound_fetch_url("https://10.0.0.5/page")

    monkeypatch.setenv("OTARI_WEB_SEARCH_ALLOW_PRIVATE_HOSTS", spelling)
    await validate_outbound_fetch_url("https://10.0.0.5/page")


@pytest.mark.asyncio
async def test_unresolvable_host_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hostnames that fail to resolve are rejected (DNS-rebinding TOCTOU).

    A name that doesn't resolve at validation time could resolve to an internal
    address at fetch time.
    """
    from gateway.services import url_safety

    async def _empty(_host: str) -> list[object]:
        return []

    monkeypatch.setattr(url_safety, "_resolve_all_async", _empty)
    with pytest.raises(UnsafeURLError, match="could not be resolved"):
        await validate_mcp_url("https://does-not-exist.invalid/mcp", has_authorization_token=False)


@pytest.mark.asyncio
async def test_unresolvable_host_rejected_whatever_the_retired_flag_says(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.services import url_safety

    async def _empty(_host: str) -> list[object]:
        return []

    monkeypatch.setenv("OTARI_MCP_ALLOW_PRIVATE_HOSTS", "true")
    monkeypatch.setattr(url_safety, "_resolve_all_async", _empty)
    with pytest.raises(UnsafeURLError, match="could not be resolved"):
        await validate_mcp_url("https://does-not-exist.invalid/mcp", has_authorization_token=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["a..b", "a" * 70 + ".example.com"], ids=["empty label", "long label"])
async def test_a_name_that_cannot_be_encoded_is_refused_not_raised(host: str) -> None:
    """getaddrinfo answers a name it cannot IDNA-encode with UnicodeError, which callers do not catch."""
    with pytest.raises(UnsafeURLError, match="could not be resolved"):
        await validate_mcp_url(f"https://{host}/mcp", has_authorization_token=False)


# --------------------------------------------------------------------------- #
# validate_provider_api_base: opt-in, default allow-all
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_provider_api_base_allows_private_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default is allow-all so the home-lab / self-hosted use case keeps working."""
    monkeypatch.delenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", raising=False)
    for url in ("http://localhost:11434/v1", "http://127.0.0.1:8000/v1", "https://10.0.0.5/v1"):
        await validate_provider_api_base(url)


@pytest.mark.asyncio
async def test_provider_api_base_public_allowed_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    monkeypatch.setattr(url_safety, "_resolve_all_async", _public)
    await validate_provider_api_base("https://api.openai.com/v1")


@pytest.mark.asyncio
async def test_provider_api_base_rfc1918_rejected_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    for ip in ("10.0.0.5", "172.16.5.5", "192.168.1.1"):
        with pytest.raises(UnsafeURLError, match="private"):
            await validate_provider_api_base(f"https://{ip}/v1")


@pytest.mark.asyncio
async def test_provider_api_base_loopback_rejected_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    with pytest.raises(UnsafeURLError, match="loopback"):
        await validate_provider_api_base("http://127.0.0.1:11434/v1")


@pytest.mark.asyncio
async def test_provider_api_base_link_local_rejected_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    with pytest.raises(UnsafeURLError, match="link-local"):
        await validate_provider_api_base("http://169.254.169.254/latest/")


@pytest.mark.asyncio
async def test_provider_api_base_unresolvable_rejected_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.services import url_safety

    async def _empty(_host: str) -> list[object]:
        return []

    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    monkeypatch.setattr(url_safety, "_resolve_all_async", _empty)
    with pytest.raises(UnsafeURLError, match="could not be resolved"):
        await validate_provider_api_base("https://does-not-exist.invalid/v1")


@pytest.mark.asyncio
async def test_provider_api_base_non_http_rejected_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "false")
    with pytest.raises(UnsafeURLError, match="http or https"):
        await validate_provider_api_base("ftp://10.0.0.5/v1")


@pytest.mark.asyncio
async def test_provider_api_base_off_enables_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    # `off` is a common boolean spelling; it must disable allow-all (enable the
    # gate) rather than silently fall open, so it agrees with the config parser.
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "off")
    with pytest.raises(UnsafeURLError, match="private"):
        await validate_provider_api_base("https://10.0.0.5/v1")


@pytest.mark.asyncio
async def test_provider_api_base_on_keeps_allow_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "on")
    await validate_provider_api_base("https://10.0.0.5/v1")


# ---------------------------------------------------------------------------
# redact_url_secrets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # A password is masked and the username kept, so a reader can still see
        # which account the endpoint authenticates as.
        ("https://user:pass@example.com/mcp", "https://user:***@example.com/mcp"),
        # A lone userinfo component is more likely a bearer token than a name.
        ("https://token@example.com/mcp", "https://***@example.com/mcp"),
        # Every query value goes, keys stay: a denylist of credential-looking
        # keys cannot be complete.
        ("https://example.com/mcp?api_key=secret", "https://example.com/mcp?api_key=***"),
        # An IPv6 literal keeps its brackets, or the rebuilt URL is malformed.
        ("https://user:pass@[::1]:8080/mcp", "https://user:***@[::1]:8080/mcp"),
        # A port that is not a number still reaches this function, which masks
        # a URL that is already stored and must not raise on one.
        ("https://svc:token@example.com:bad/mcp", "https://svc:***@example.com:bad/mcp"),
        # Nothing to mask is returned untouched, not rebuilt.
        ("https://example.com/mcp", "https://example.com/mcp"),
        # A URL that cannot be split cannot be checked, so none of it is shown.
        ("sftp://deploy:pass@[bad/path", "***"),
    ],
)
def test_redact_url_secrets_masks_credentials_without_raising(raw: str, expected: str) -> None:
    assert redact_url_secrets(raw) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://mcp.example.com/mcp",
        "https://MCP.Example.com:8443/mcp?x=1",
        "https://8.8.8.8/mcp",
        "https://[2400:8901::1]/",
    ],
)
def test_the_shape_screen_accepts_a_public_https_url(url: str) -> None:
    validate_public_https_url_shape(url, label="catalog")


@pytest.mark.parametrize(
    "url",
    [
        "http://mcp.example.com/mcp",
        "ftp://mcp.example.com/",
        "https:///mcp",
        "https://user@mcp.example.com/mcp",
        "https://user:secret@mcp.example.com/mcp",
        "https://localhost/mcp",
        "https://intranet/mcp",
        "https://db.internal/mcp",
        "https://printer.local/mcp",
        "https://app.localhost./mcp",
        "https://127.0.0.1/mcp",
        "https://10.1.2.3/mcp",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/mcp",
        "https://[fe80::1]/mcp",
        "https://0.0.0.0/mcp",
        "https://127.1/mcp",
        "https://0x7f.0.0.1/mcp",
        "https://example.0x7f000001/mcp",
        "https://mcp.example.com:99999/mcp",
    ],
)
def test_the_shape_screen_refuses_what_its_text_shows_is_unsafe(url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_https_url_shape(url, label="catalog")
