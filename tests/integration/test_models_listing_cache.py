"""GET /api/v1/models for an API key: one build is shared by its parallel callers and kept briefly."""

import asyncio
import re
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine

from gateway.api.routes import models as models_route
from gateway.core import database
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.services import model_catalog_service as mcs

from .conftest import build_test_client
from .test_chat_otari_tool_calls import _completion

MASTER = {"Authorization": "Bearer test-master-key"}


@pytest.fixture
def client(postgres_url: str, clean_database: None) -> Generator[TestClient]:
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        default_pricing=False,
        model_discovery=False,
        vector_store_ingestion_enabled=False,
    )
    mcs.clear_catalog_cache()
    try:
        for built in build_test_client(config):
            # Kept for good, so no test depends on how long a request takes.
            built.app.state.models_listing = models_route.new_listing_cache(ttl_seconds=3600.0)  # type: ignore[attr-defined]
            yield built
    finally:
        mcs.clear_catalog_cache()


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """One entry per listing built, as opposed to one served from what was kept."""
    built: list[None] = []
    real = models_route._listing

    async def counted(*args: Any, **kwargs: Any) -> Any:
        built.append(None)
        return await real(*args, **kwargs)

    monkeypatch.setattr(models_route, "_listing", counted)
    return built


def _price(client: TestClient, model: str, per_million: float = 1.0) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": model, "input_price_per_million": per_million, "output_price_per_million": 2.0},
        headers=MASTER,
    )
    assert response.status_code == 200, response.text


def _key(client: TestClient, **settings: Any) -> dict[str, Any]:
    response = client.post(f"{API_ROOT}/keys", json={"key_name": "reader", **settings}, headers=MASTER)
    assert response.status_code == 200, response.text
    minted: dict[str, Any] = response.json()
    return minted


def _bearer(key: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {key['key']}"}


def _listed(client: TestClient, headers: dict[str, str], query: str = "") -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/models{query}", headers=headers)
    assert response.status_code == 200, response.text
    return {model["id"]: model for model in response.json()["data"]}


@pytest.fixture
def priced(client: TestClient) -> None:
    for model in ("openai:gpt-4o", "anthropic:claude-sonnet-4-5", "mistral:mistral-small-latest"):
        _price(client, model)


def test_parallel_listings_of_one_key_build_once(client: TestClient, priced: None, builds: list[None]) -> None:
    headers = _bearer(_key(client))

    with ThreadPoolExecutor(max_workers=12) as pool:
        responses = list(pool.map(lambda _: client.get(f"{API_ROOT}/models", headers=headers), range(24)))

    assert {response.status_code for response in responses} == {200}
    assert len({response.content for response in responses}) == 1
    assert len(builds) == 1


def test_a_second_listing_reads_only_the_key_and_its_user(client: TestClient, priced: None) -> None:
    headers = _bearer(_key(client))
    statements: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        _listed(client, headers)
        first = len(statements)
        statements.clear()
        _listed(client, headers)
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert first > 10
    tables = {table for statement in statements for table in re.findall(r"(?:FROM|JOIN)\s+(\w+)", statement)}
    assert tables <= {"api_keys", "users"}


def test_the_cached_body_is_the_one_the_route_would_have_built(client: TestClient, priced: None) -> None:
    key = _key(client)
    cached = client.get(f"{API_ROOT}/models", headers=_bearer(key))
    uncached = client.get(f"{API_ROOT}/models", headers=MASTER)

    assert cached.json() == uncached.json()
    assert cached.headers["content-type"] == "application/json"


def test_a_key_is_shown_only_what_its_own_allow_list_permits(
    client: TestClient, priced: None, builds: list[None]
) -> None:
    wide = _bearer(_key(client))
    narrow = _bearer(_key(client, allowed_models=["openai:gpt-4o"]))
    everything = set(_listed(client, MASTER))
    del builds[:]

    assert set(_listed(client, wide)) == everything
    assert set(_listed(client, narrow)) == {"openai/gpt-4o"}
    assert set(_listed(client, wide)) == everything
    assert len(builds) == 2


def test_a_provider_filter_is_kept_apart_from_the_whole_listing(
    client: TestClient, priced: None, builds: list[None]
) -> None:
    headers = _bearer(_key(client))

    whole = set(_listed(client, headers))
    filtered = set(_listed(client, headers, "?provider=openai"))

    assert filtered == {"openai/gpt-4o"}
    assert filtered < whole
    assert len(builds) == 2


def test_changing_a_key_s_allow_list_shows_at_once(client: TestClient, priced: None) -> None:
    key = _key(client)
    headers = _bearer(key)
    assert len(_listed(client, headers)) == 3

    changed = client.patch(f"{API_ROOT}/keys/{key['id']}", json={"allowed_models": ["openai:gpt-4o"]}, headers=MASTER)
    assert changed.status_code == 200, changed.text

    assert set(_listed(client, headers)) == {"openai/gpt-4o"}


def test_changing_the_default_allow_list_a_key_inherits_shows_at_once(client: TestClient, priced: None) -> None:
    created = client.post(
        f"{API_ROOT}/users", json={"user_id": "reader", "allowed_models": ["openai:gpt-4o"]}, headers=MASTER
    )
    assert created.status_code == 200, created.text
    headers = _bearer(_key(client, user_id="reader"))
    assert set(_listed(client, headers)) == {"openai/gpt-4o"}

    changed = client.patch(f"{API_ROOT}/users/reader", json={"allowed_models": ["anthropic:*"]}, headers=MASTER)
    assert changed.status_code == 200, changed.text

    assert set(_listed(client, headers)) == {"anthropic/claude-sonnet-4-5"}


def test_a_key_that_is_removed_or_switched_off_is_refused_though_its_listing_is_kept(
    client: TestClient, priced: None
) -> None:
    removed = _key(client)
    switched_off = _key(client)
    for key in (removed, switched_off):
        _listed(client, _bearer(key))

    assert client.delete(f"{API_ROOT}/keys/{removed['id']}", headers=MASTER).status_code == 204
    off = client.patch(f"{API_ROOT}/keys/{switched_off['id']}", json={"is_active": False}, headers=MASTER)
    assert off.status_code == 200, off.text

    for key in (removed, switched_off):
        assert client.get(f"{API_ROOT}/models", headers=_bearer(key)).status_code == 401


def test_a_change_to_a_price_may_wait_out_the_keep_time_for_an_api_key_but_not_for_the_master_key(
    client: TestClient, priced: None
) -> None:
    headers = _bearer(_key(client))
    assert _listed(client, headers)["openai/gpt-4o"]["pricing"]["input_price_per_million"] == 1.0

    _price(client, "openai:gpt-4o", per_million=9.0)

    assert _listed(client, headers)["openai/gpt-4o"]["pricing"]["input_price_per_million"] == 1.0
    assert _listed(client, MASTER)["openai/gpt-4o"]["pricing"]["input_price_per_million"] == 9.0


def test_the_master_key_is_never_served_from_what_was_kept(
    client: TestClient, priced: None, builds: list[None]
) -> None:
    _listed(client, MASTER)
    _listed(client, MASTER)

    assert len(builds) == 2


def test_a_failed_build_is_not_kept(client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _bearer(_key(client))
    real = models_route._listing
    attempts = 0

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            msg = "connection dropped"
            raise RuntimeError(msg)
        return await real(*args, **kwargs)

    monkeypatch.setattr(models_route, "_listing", flaky)

    with pytest.raises(RuntimeError, match="connection dropped"):
        client.get(f"{API_ROOT}/models", headers=headers)

    assert len(_listed(client, headers)) == 3
    assert attempts == 2


def test_the_request_s_connection_is_released_before_it_waits_for_a_build(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller waiting on a build that holds a pooled connection would starve the build of its own."""
    headers = _bearer(_key(client))
    order: list[str] = []
    release = database.release_session
    listing = models_route._listing

    async def released(session: Any) -> bool:
        order.append("released")
        return await release(session)

    async def built(*args: Any, **kwargs: Any) -> Any:
        order.append("built")
        return await listing(*args, **kwargs)

    monkeypatch.setattr("gateway.api.routes.models.release_session", released)
    monkeypatch.setattr(models_route, "_listing", built)

    _listed(client, headers)

    assert order == ["released", "built"]


def test_a_model_withdrawn_while_its_listing_is_kept_is_still_refused_when_requested(
    postgres_url: str, clean_database: None
) -> None:
    """Listing may lag by the keep time. Serving reads the price on every request."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=True,
        default_pricing=False,
        model_discovery=False,
        vector_store_ingestion_enabled=False,
        providers={"openai": {"api_key": "sk-test"}},
    )
    mcs.clear_catalog_cache()
    try:
        for strict in build_test_client(config):
            strict.app.state.models_listing = models_route.new_listing_cache(ttl_seconds=3600.0)  # type: ignore[attr-defined]
            _price(strict, "openai:gpt-4o")
            headers = _bearer(_key(strict))
            body = {"model": "openai:gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
            assert "openai/gpt-4o" in _listed(strict, headers)
            with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion(None))):
                served = strict.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)
            assert served.status_code == 200, served.text

            assert strict.delete(f"{API_ROOT}/pricing/openai:gpt-4o", headers=MASTER).status_code == 204

            assert "openai/gpt-4o" in _listed(strict, headers)
            with patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as provider:
                refused = strict.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)
            assert refused.status_code == 402, refused.text
            provider.assert_not_called()
    finally:
        mcs.clear_catalog_cache()


def test_a_burst_of_provider_values_builds_no_more_at_a_time_than_the_limit(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each distinct ?provider= is a build of its own, so the number running at once is what protects the pool."""
    headers = _bearer(_key(client))
    running = 0
    peak = 0
    real = models_route._listing

    async def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        try:
            await asyncio.sleep(0.05)
            return await real(*args, **kwargs)
        finally:
            running -= 1

    monkeypatch.setattr(models_route, "_listing", counted)

    with ThreadPoolExecutor(max_workers=24) as pool:
        responses = list(pool.map(lambda n: client.get(f"{API_ROOT}/models?provider=p{n}", headers=headers), range(24)))

    assert {response.status_code for response in responses} == {200}
    assert peak == models_route.LISTING_MAX_CONCURRENT_BUILDS


def test_a_listing_is_built_with_the_allow_list_its_key_was_made_from(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's default can change between reading it for the key and building; the build must not see it."""
    headers = _bearer(_key(client))
    wide = set(_listed(client, MASTER))
    assert len(wide) == 3

    async def narrow(*_args: Any, **_kwargs: Any) -> list[str]:
        return ["openai:gpt-4o"]

    monkeypatch.setattr(models_route, "resolve_request_allowlist", narrow)

    assert set(_listed(client, headers)) == {"openai/gpt-4o"}


def test_a_failed_release_leaves_the_listing_able_to_build(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rolled-back session expires the key it loaded, so the build may not read the request's objects."""
    headers = _bearer(_key(client))

    async def failing_release(session: Any) -> bool:
        await session.rollback()
        return False

    monkeypatch.setattr("gateway.api.routes.models.release_session", failing_release)

    assert len(_listed(client, headers)) == 3


def test_a_provider_that_is_slow_to_answer_discovery_holds_up_no_other_listing_of_any_key(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a build reads from providers is read before it takes its turn, so one slow dial queues nobody."""
    monkeypatch.setattr(client.app.state.config, "model_discovery", True)  # type: ignore[attr-defined]
    dialing, release, gave_up = threading.Event(), threading.Event(), threading.Event()

    async def dial(config: Any, provider_filter: str | None = None, **_: Any) -> list[Any]:
        if provider_filter == "slow":
            dialing.set()
            # Under the listing's own time limit, which would otherwise answer the slow request first.
            if not await asyncio.to_thread(release.wait, 25):
                gave_up.set()
        return []

    monkeypatch.setattr("gateway.services.merged_catalog_service.discover_all_models", dial)
    slow_key = _bearer(_key(client))
    other_key = _bearer(_key(client))

    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(client.get, f"{API_ROOT}/models?provider=slow", headers=slow_key)
        try:
            assert dialing.wait(20), "the slow listing never dialed its provider"
            for headers in (other_key, slow_key):
                assert client.get(f"{API_ROOT}/models", headers=headers).status_code == 200
                assert not gave_up.is_set(), "the runner took over 25 s to list, so the slow dial was let go"
                # Still held, so neither listing waited for it.
                assert not slow.done()
        finally:
            release.set()
        assert slow.result().status_code == 200


def test_one_key_s_burst_of_provider_values_does_not_queue_every_other_key_behind_it(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    noisy_key = _key(client)
    noisy = _bearer(noisy_key)
    quiet_key = _key(client)
    started: list[str] = []
    first_build_may_end = threading.Event()
    real = models_route._listing

    async def counted(*args: Any, **kwargs: Any) -> Any:
        started.append(args[2][0].id)
        if len(started) == 1:
            while not first_build_may_end.is_set():
                await asyncio.sleep(0.01)
        return await real(*args, **kwargs)

    monkeypatch.setattr(models_route, "_listing", counted)
    cache = client.app.state.models_listing  # type: ignore[attr-defined]

    def admitted(key_id: str) -> int:
        return sum(1 for waiting in list(cache._in_flight) if waiting.key_id == key_id)

    def wait_until(condition: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 30
        while not condition():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    with ThreadPoolExecutor(max_workers=48) as pool:
        burst = [pool.submit(client.get, f"{API_ROOT}/models?provider=p{n}", headers=noisy) for n in range(40)]
        wait_until(lambda: admitted(noisy_key["id"]) == 40)
        quiet = pool.submit(client.get, f"{API_ROOT}/models", headers=_bearer(quiet_key))
        wait_until(lambda: admitted(quiet_key["id"]) == 1)
        before_release = len(started)
        first_build_may_end.set()
        assert quiet.result().status_code == 200
        assert {future.result().status_code for future in burst} == {200}

    # Of the builds that began once the quiet key was waiting, it was the first or second.
    assert quiet_key["id"] in started[before_release : before_release + 2]


def test_a_build_that_never_finishes_answers_503_to_its_callers_and_the_next_one_builds(
    client: TestClient, priced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.app.state.models_listing = models_route.new_listing_cache(  # type: ignore[attr-defined]
        ttl_seconds=3600.0, timeout_seconds=0.5
    )
    headers = _bearer(_key(client))
    real = models_route._listing
    stuck = True

    async def hangs_after_reading(*args: Any, **kwargs: Any) -> Any:
        listed = await real(*args, **kwargs)
        if stuck:
            await asyncio.Event().wait()
        return listed

    monkeypatch.setattr(models_route, "_listing", hangs_after_reading)

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.get(f"{API_ROOT}/models", headers=headers), range(4)))

    assert {response.status_code for response in responses} == {503}
    assert {response.json()["detail"] for response in responses} == {
        "Authentication temporarily unavailable, please retry"
    }
    assert database.pool_stats()[database.REQUEST_POOL].checked_out == 0

    stuck = False
    assert _listed(client, headers)


def test_a_listing_build_gets_the_listing_timeout_not_the_pool_timeout(
    postgres_url: str, clean_database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deployment's short database pool timeout must not cancel a listing build that is still working."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        default_pricing=False,
        model_discovery=False,
        vector_store_ingestion_enabled=False,
        db_pool_timeout=0.05,
    )
    mcs.clear_catalog_cache()
    try:
        for running in build_test_client(config):
            _price(running, "openai:gpt-4o")
            headers = _bearer(_key(running))
            real = models_route._listing

            async def slow(*args: Any, **kwargs: Any) -> Any:
                await asyncio.sleep(0.25)
                return await real(*args, **kwargs)

            monkeypatch.setattr(models_route, "_listing", slow)
            # The fixture installs its own cache; drop it so the route builds the production one.
            del running.app.state.models_listing  # type: ignore[attr-defined]
            response = running.get(f"{API_ROOT}/models", headers=headers)

            assert response.status_code == 200, response.text
    finally:
        mcs.clear_catalog_cache()
