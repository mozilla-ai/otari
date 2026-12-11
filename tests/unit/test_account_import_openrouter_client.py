"""The importer's reads at OpenRouter: what it asks for, how it pages, and how it fails without leaking the key."""

import httpx
import pytest
from pydantic import SecretStr

from _openrouter_support import (
    BASE_URL,
    MANAGEMENT_TOKEN,
    REGULAR_TOKEN,
    WORKSPACE_MANAGEMENT_TOKEN,
    WS_DEFAULT,
    WS_RESEARCH,
    FakeOpenRouter,
    fixture,
)
from gateway.exceptions.account_import_exceptions import (
    ImportSourceKeyRejectedError,
    ImportSourceRateLimitedError,
    ImportSourceUnavailableError,
)
from gateway.services.account_import import OpenRouterClient
from gateway.services.account_import import _openrouter_client as client_module


class _Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _client(fake: FakeOpenRouter, sleeps: _Sleeps | None = None) -> OpenRouterClient:
    return OpenRouterClient(BASE_URL, transport=fake.transport(), sleep=sleeps or _Sleeps())


@pytest.mark.asyncio
async def test_a_regular_key_is_read_with_one_request() -> None:
    fake = FakeOpenRouter()
    snapshot = await _client(fake).read_account(SecretStr(REGULAR_TOKEN))
    assert fake.paths() == ["/key"]
    assert snapshot.scope == "key"
    assert not snapshot.key.is_management
    assert snapshot.key.label == "sk-or-v1-a1b...a1b2"


@pytest.mark.asyncio
async def test_a_management_key_reads_every_workspace_and_pages_its_keys() -> None:
    fake = FakeOpenRouter()
    snapshot = await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))
    paths = fake.paths()
    assert paths[0] == "/key"
    assert paths[1].startswith("/workspaces")
    default_keys = [path for path in paths if path.startswith("/keys") and WS_DEFAULT in path]
    assert len(default_keys) == 2, "a full page of 100 asks for the next one"
    assert "offset=100" in default_keys[1]
    assert all("include_disabled=false" in path and "include_expired=false" in path for path in default_keys)
    assert any(path.startswith("/keys") and WS_RESEARCH in path for path in paths)
    assert [path for path in paths if path.startswith("/byok")] != []
    assert paths[-1] == "/credits"
    assert snapshot.scope == "organization"
    assert len(snapshot.keys) == 100 + 3 + 2
    assert {credential.provider for credential in snapshot.byok} == {"openai", "anthropic", "amazon-bedrock", "baidu"}
    assert snapshot.credits is not None
    assert snapshot.not_read == []


@pytest.mark.asyncio
async def test_a_workspace_scoped_key_lands_its_refusals_in_coverage() -> None:
    fake = FakeOpenRouter()
    snapshot = await _client(fake).read_account(SecretStr(WORKSPACE_MANAGEMENT_TOKEN))
    assert snapshot.scope == "workspace"
    assert ("workspaces", "workspace_scoped_key") in snapshot.not_read
    assert ("credits", "workspace_scoped_key") in snapshot.not_read
    assert all(key.workspace_id == WS_DEFAULT for key in snapshot.keys)
    assert snapshot.credits is None


@pytest.mark.asyncio
async def test_every_request_goes_to_the_configured_base_with_the_bearer() -> None:
    fake = FakeOpenRouter()
    await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))
    for request in fake.requests:
        assert str(request.url).startswith(f"{BASE_URL}/")
        assert request.headers["Authorization"] == f"Bearer {MANAGEMENT_TOKEN}"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_key_is_rejected(status: int) -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(status, json={"error": {"message": "nope"}}))
    with pytest.raises(ImportSourceKeyRejectedError):
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))


@pytest.mark.asyncio
async def test_a_rate_limit_is_retried_after_the_delay_it_names() -> None:
    fake = FakeOpenRouter()
    limited = httpx.Response(429, headers={"Retry-After": "3"}, json={})
    fake.queue("/key", limited, httpx.Response(429, json={}))
    sleeps = _Sleeps()
    snapshot = await _client(fake, sleeps).read_account(SecretStr(REGULAR_TOKEN))
    assert snapshot.key.label
    assert sleeps.delays == [3.0, 4.0]


@pytest.mark.asyncio
async def test_a_long_retry_after_is_capped() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(429, headers={"Retry-After": "3600"}, json={}))
    sleeps = _Sleeps()
    await _client(fake, sleeps).read_account(SecretStr(REGULAR_TOKEN))
    assert sleeps.delays == [client_module.MAX_RETRY_DELAY_SECONDS]


@pytest.mark.asyncio
async def test_a_rate_limit_that_persists_is_reported() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", *[httpx.Response(429, json={}) for _ in range(client_module.RATE_LIMIT_RETRIES + 1)])
    sleeps = _Sleeps()
    with pytest.raises(ImportSourceRateLimitedError):
        await _client(fake, sleeps).read_account(SecretStr(REGULAR_TOKEN))
    assert len(sleeps.delays) == client_module.RATE_LIMIT_RETRIES


@pytest.mark.asyncio
async def test_a_redirect_is_not_followed() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(302, headers={"Location": "https://evil.example/steal"}))
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))
    assert len(fake.requests) == 1


@pytest.mark.asyncio
async def test_a_server_error_does_not_carry_the_body_into_the_message() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(500, text="internal secret detail"))
    with pytest.raises(ImportSourceUnavailableError) as raised:
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))
    assert "internal secret detail" not in raised.value.message
    assert REGULAR_TOKEN not in raised.value.message


@pytest.mark.asyncio
async def test_an_answer_over_the_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "MAX_BODY_BYTES", 64)
    fake = FakeOpenRouter()
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))


@pytest.mark.asyncio
async def test_an_answer_that_is_not_json_is_refused() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(200, text="<html>"))
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))


@pytest.mark.asyncio
async def test_a_network_failure_is_unavailable() -> None:
    def _fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = OpenRouterClient(BASE_URL, transport=httpx.MockTransport(_fail))
    with pytest.raises(ImportSourceUnavailableError):
        await client.read_key(SecretStr(REGULAR_TOKEN))


@pytest.mark.asyncio
async def test_the_read_stops_at_what_one_plan_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "MAX_PLAN_KEYS", 50)
    monkeypatch.setattr(client_module, "MAX_PLAN_PROVIDER_KEYS", 1)
    fake = FakeOpenRouter()
    snapshot = await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))
    assert (len(snapshot.keys), len(snapshot.byok)) == (50, 1)
    assert snapshot.not_read == [("keys", "truncated"), ("provider_keys", "truncated")]
    assert len([path for path in fake.paths() if path.startswith("/keys")]) == 1, "no page is read past the cap"


def _key_row(**fields: object) -> dict[str, object]:
    return {"hash": "a" * 64, "name": "prod", "workspace_id": WS_DEFAULT, **fields}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        {"data": [_key_row(limit=1e30)]},
        {"data": [_key_row(limit=-5)]},
        {"data": [_key_row(usage=1e30)]},
        {"data": [_key_row(expires_at="2030-01-01T00:00:00")]},
        {"data": [_key_row(hash="h" * 200)]},
        {"data": [_key_row(hash=f"{n:064x}") for n in range(client_module.PAGE_SIZE + 1)]},
        {"data": [_key_row(hash="\nEVIL=1\n#<b>")]},
        {"data": [_key_row(hash="a b")]},
        {"data": [_key_row(workspace_id="ws\u202eX")]},
        {"data": [_key_row(expires_at="9999-12-31T23:59:59-14:00")]},
    ],
    ids=[
        "huge-limit",
        "negative-limit",
        "huge-usage",
        "naive-expiry",
        "long-hash",
        "page-too-long",
        "control-in-hash",
        "space-in-hash",
        "bidi-in-workspace",
        "expiry-past-year-9999",
    ],
)
async def test_a_value_out_of_bounds_fails_the_read_as_not_understood(answer: dict[str, object]) -> None:
    fake = FakeOpenRouter()
    fake.queue("/keys", httpx.Response(200, json=answer))
    with pytest.raises(ImportSourceUnavailableError) as raised:
        await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))
    assert raised.value.message.endswith("the answer was not understood")


@pytest.mark.asyncio
async def test_a_body_nested_too_deep_is_refused() -> None:
    fake = FakeOpenRouter()
    fake.queue("/key", httpx.Response(200, content=b"[" * 200_000 + b"]" * 200_000))
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(REGULAR_TOKEN))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        {"id": "ws\nX", "name": "Default"},
        {"id": "w" * 129, "name": "Default"},
    ],
    ids=["control-in-id", "long-id"],
)
async def test_a_workspace_id_out_of_bounds_fails_the_read(row: dict[str, object]) -> None:
    fake = FakeOpenRouter()
    fake.queue("/workspaces", httpx.Response(200, json={"data": [row]}))
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        {"id": "b" * 36, "provider": "<script>x</script>\nprov"},
        {"id": "b" * 36, "provider": "openai", "allowed_models": ["openai/$(id)\nNEWLINE"]},
    ],
    ids=["control-in-provider", "control-in-model"],
)
async def test_a_provider_key_identifier_out_of_bounds_fails_the_read(row: dict[str, object]) -> None:
    fake = FakeOpenRouter()
    fake.queue("/byok", httpx.Response(200, json={"data": [row]}))
    with pytest.raises(ImportSourceUnavailableError):
        await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))


@pytest.mark.asyncio
async def test_a_final_page_that_does_not_fit_is_recorded_as_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    # One workspace of 103 keys, read 100 then 3, with room for 102; and its provider keys with room for all but one.
    monkeypatch.setattr(client_module, "MAX_PLAN_KEYS", 102)
    monkeypatch.setattr(client_module, "MAX_PLAN_PROVIDER_KEYS", len(fixture("byok_default.json")["data"]) - 1)
    snapshot = await _client(FakeOpenRouter()).read_account(SecretStr(WORKSPACE_MANAGEMENT_TOKEN))
    assert len(snapshot.keys) == 102
    assert ("keys", "truncated") in snapshot.not_read
    assert ("provider_keys", "truncated") in snapshot.not_read


@pytest.mark.asyncio
async def test_a_read_that_ends_exactly_at_the_cap_is_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "MAX_PLAN_KEYS", 103)
    snapshot = await _client(FakeOpenRouter()).read_account(SecretStr(WORKSPACE_MANAGEMENT_TOKEN))
    assert len(snapshot.keys) == 103
    assert ("keys", "truncated") not in snapshot.not_read


@pytest.mark.asyncio
async def test_a_total_that_stops_short_ends_the_key_list(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenRouter()
    page = [_key_row(hash=f"{n:064x}") for n in range(client_module.PAGE_SIZE)]
    fake.queue("/keys", httpx.Response(200, json={"data": page, "total_count": len(page)}))
    snapshot = await _client(fake).read_account(SecretStr(WORKSPACE_MANAGEMENT_TOKEN))
    assert len(snapshot.keys) == len(page)
    assert len([path for path in fake.paths() if path.startswith("/keys")]) == 1, "the total says there is no more"


@pytest.mark.asyncio
async def test_a_workspace_list_longer_than_its_total_is_still_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "MAX_PLAN_WORKSPACES", 2)
    rows = [{"id": f"00000000-0000-0000-0000-00000000000{n}", "name": f"ws {n}"} for n in range(3)]
    fake = FakeOpenRouter()
    fake.queue("/workspaces", httpx.Response(200, json={"data": rows, "total_count": 1}))
    snapshot = await _client(fake).read_account(SecretStr(MANAGEMENT_TOKEN))
    assert len(snapshot.workspaces) == 2
    assert ("workspaces", "truncated") in snapshot.not_read
