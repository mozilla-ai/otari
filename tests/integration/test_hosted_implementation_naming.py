"""A hold and a settlement price a candidate by the implementation it resolved to, not by its instance name.

An instance's name is what pricing, budgets and the usage log key on, and it is
not always the implementation models.dev lists the model under. A hosted
provider's alternate region (``openai@eu``) and an organization key's slug
(``team-openai``) both name a credential whose upstream is ``openai``: asked by
that name, the catalog finds nothing, so no output limit bounds the caller's
declared ``max_tokens`` and the request is priced at millions of output tokens it
could never write.

These drive the real route. The hosted provider's first region refuses the
caller's country, so its alternate serves, and the dispatch is re-keyed onto a
name no configured instance holds. Hosted discovery, the organization's key and
the provider call are stubbed.
"""

import itertools
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    CompletionUsage,
)
from any_llm.types.model import Model
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.budgets import BudgetReservation
from gateway.models.usage import UsageLog
from gateway.services.model_catalog_service import serve_catalog
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.org_provider_key_service import reset_org_provider_cache
from gateway.types.models_dev import parse_catalog

from .conftest import ALL_KEY_SCOPES, build_test_client

UPSTREAM = "openai"
BARE = "gpt-4o"
# The plan's head, on the same hosted provider, ahead of the candidate that serves.
SECOND = "gpt-4o-mini"
MODEL = f"{UPSTREAM}:{BARE}"
OUTPUT_LIMIT = 4_096
# What the caller asks for, far past what the model writes. The model's own limit is what bounds it.
DECLARED_CAP = 1_000_000
# $1,000 per million tokens either way, so a token is a millidollar and rounding noise is far below it.
RATE = 1_000.0
COUNTRY_HEADER = "CF-IPCountry"
MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
USAGE = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
ORG_KEYS = f"{API_ROOT}/organizations/me/provider-keys"
# The organization key's own endpoint, which is what names its key by a slug rather than by the provider.
PROXY = "https://proxy.example.com/v1"
SLUG = "team-openai"
# The one implementation the catalog describes, and no other, so a price asked by any other name finds nothing.
MODELS_DEV: dict[str, Any] = {
    UPSTREAM: {
        "id": UPSTREAM,
        "name": "OpenAI",
        "models": {
            name: {
                "id": name,
                "name": name,
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": 128_000, "output": OUTPUT_LIMIT},
            }
            for name in (BARE, SECOND)
        },
    }
}
_NAMES = (f"named_candidates_{n}" for n in itertools.count())

# The request's own country is refused by the hosted provider's first region, so its alternate serves. The
# account is in Germany, which is how the gate reads the caller's country without a trusted header.
PROBE_BOOTSTRAP = """
from gateway.container import Container
from gateway.ports.account_country_port import AccountCountryPort


class AccountInGermany:
    def __init__(self, session):
        del session

    async def countries(self, *, organization_id):
        return frozenset({"DE"})


def register(container: Container) -> None:
    container.bind(AccountCountryPort, AccountInGermany)
"""

# A build that funds what the deployment pays for, so a hosted candidate's hold is taken at all. Without one
# every hosted call is admitted for free, and a hold priced by the wrong name never shows.
FUNDED_BOOTSTRAP = """
from gateway.container import Container
from gateway.ports.billing_port import BillingPort


class FundedForever:
    def __init__(self, session):
        del session

    async def apply_due_credit(self, *, organization_id):
        return None

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        return None

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return True

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return None

    async def require_funds_for_invocation(
        self, *, organization_id, billed, invocation, actor_user_id, api_key_id=None
    ):
        return None

    async def hold(self, *, organization_id, amount, hold_id, invocation):
        return None

    async def release_hold(self, *, organization_id, amount, hold_id):
        return None

    async def charge(self, *, organization_id, amount, billed, tools, description=None, actor_user_id=None,
                     api_key_id=None, idempotency_key=None, invocation):
        return None


def register(container: Container) -> None:
    container.bind(BillingPort, FundedForever)
"""


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """No ambient key credentials the ladder, and a secret key is what stores a hosted or an organization one."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "TOGETHER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    reset_org_provider_cache()
    yield
    reset_org_provider_cache()


@pytest.fixture(autouse=True)
def _catalog() -> Generator[None]:
    """models.dev's answer, describing the models under their implementation and under no other name."""
    serve_catalog(parse_catalog(MODELS_DEV), fetched_at=datetime.now(UTC), source="probe")
    yield
    serve_catalog(parse_catalog({}), fetched_at=datetime.now(UTC), source="probe")


@pytest.fixture(autouse=True)
def _discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    async def stub(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name,
            models=[Model(id=name, object="model", created=0, owned_by=UPSTREAM) for name in (BARE, SECOND)],
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", stub)
    # An organization's own key is discovered through its own service, which answers before it serves it.
    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", stub)


def _without_the_reporter(_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Report an unavailable model without the app's background tasks, which its own event loop owns."""
    monkeypatch.setattr("gateway.services.inference.UnavailableModelReporter.report", lambda *_args, **_kwargs: None)


@contextmanager
def _bootstrapped(
    postgres_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bootstrap: str
) -> Generator[TestClient]:
    """A deployment whose container ran ``bootstrap``."""
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(bootstrap)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        import_configured_providers=False,
        client_country_header=COUNTRY_HEADER,
        bootstrap=f"{name}:register",
    )
    try:
        for built in build_test_client(config):
            _without_the_reporter(built, monkeypatch)
            yield built
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def client(postgres_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    """A hosted provider on two regions, the first of which does not serve the caller's account."""
    with _bootstrapped(postgres_url, tmp_path, monkeypatch, PROBE_BOOTSTRAP) as built:
        yield built


@pytest.fixture
def funded_client(postgres_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    """The same deployment, with a billing port that funds what it pays for."""
    with _bootstrapped(postgres_url, tmp_path, monkeypatch, FUNDED_BOOTSTRAP) as built:
        yield built


@pytest.fixture
def slug_client(postgres_url: str, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    """A deployment declaring nothing, so the plan's candidate is served on the organization's own key."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        import_configured_providers=False,
    )
    for built in build_test_client(config):
        _without_the_reporter(built, monkeypatch)
        yield built


def _served_by_the_alternate_region(client: TestClient) -> None:
    """A hosted ``openai`` whose first region serves ``SG`` and whose second, ``openai@eu``, serves the caller.

    The first region is created from the provider's own connection, which carries no country list, so it is
    narrowed here to one the request is not in: that is what sends the request to the alternate.
    """
    assert (
        client.post(
            f"{API_ROOT}/hosted-providers",
            json={"provider": UPSTREAM, "api_key": "sk-hosted", "api_base": "https://hosted.test/v1"},
            headers=MASTER,
        ).status_code
        == 201
    )
    added = client.post(
        f"{API_ROOT}/hosted-providers/{UPSTREAM}/regions",
        json={
            "slug": "eu",
            "label": "Europe",
            "api_key": "sk-region",
            "api_base": "https://eu.test/v1",
            "supported_countries": ["DE"],
            "primary_slug": "us",
            "primary_label": "United States",
        },
        headers=MASTER,
    )
    assert added.status_code == 201, added.text
    narrowed = client.patch(
        f"{API_ROOT}/hosted-providers/{UPSTREAM}/regions/us", json={"supported_countries": ["SG"]}, headers=MASTER
    )
    assert narrowed.status_code == 200, narrowed.text


def _price(client: TestClient, *models: str) -> None:
    for name in models or (MODEL,):
        response = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": name, "input_price_per_million": RATE, "output_price_per_million": RATE},
            headers=MASTER,
        )
        assert response.status_code == 200, response.text


def _key(client: TestClient, *, max_budget: float = 100_000_000.0) -> dict[str, str]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": max_budget}, headers=MASTER)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": "named", "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == 200, user.text
    created = client.post(
        f"{API_ROOT}/keys", json={"scopes": ALL_KEY_SCOPES, "user_id": "named", "key_name": "named"}, headers=MASTER
    )
    assert created.status_code == 200, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}", COUNTRY_HEADER: "DE"}


def _offered(client: TestClient) -> None:
    """The organization's own ``openai`` key, offering the models the hosted deployment prices."""
    created = client.post(
        ORG_KEYS,
        json={"provider": UPSTREAM, "name": "primary", "api_key": "sk-org", "slug": SLUG, "api_base": PROXY},
        headers=MASTER,
    )
    assert created.status_code == 201, created.text
    key_id = created.json()["id"]
    listed = client.get(f"{ORG_KEYS}/{key_id}/models", headers=MASTER)
    assert listed.status_code == 200, listed.text
    for offered in listed.json()["data"]:
        switched = client.patch(f"{ORG_KEYS}/{key_id}/models/{offered['id']}", json={"enabled": True}, headers=MASTER)
        assert switched.status_code == 200, switched.text


def _chat(client: TestClient, headers: dict[str, str], model: str = MODEL, *, stream: bool = False) -> Any:
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": DECLARED_CAP,
            "stream": stream,
        },
        headers=headers,
    )


def _head_fails(**kwargs: Any) -> ChatCompletion:
    """The plan's head is cut by its upstream; anything else answers ``USAGE``."""
    head, _, model = str(kwargs["model"]).rpartition(":")
    if model == SECOND:
        request = httpx.Request("POST", "http://head.invalid/v1")
        raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))
    del head
    return _completion(USAGE)


def _completion(usage: CompletionUsage | None) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-named",
        object="chat.completion",
        created=0,
        model=BARE,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=usage,
    )


def _chunks(usage: CompletionUsage | None) -> list[ChatCompletionChunk]:
    chunks = [
        ChatCompletionChunk(
            id="chunk-1",
            object="chat.completion.chunk",
            created=0,
            model=BARE,
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content="hi"), finish_reason="stop")],
        )
    ]
    if usage is not None:
        chunks.append(
            ChatCompletionChunk(
                id="chunk-1", object="chat.completion.chunk", created=0, model=BARE, choices=[], usage=usage
            )
        )
    return chunks


def _answer(usage: CompletionUsage | None, *, stream: bool) -> Any:
    async def acompletion(**_kwargs: Any) -> Any:
        if not stream:
            return _completion(usage)

        async def chunks() -> Any:
            for chunk in _chunks(usage):
                yield chunk

        return chunks()

    return acompletion


def _row(make_session: Callable[[], Session]) -> UsageLog:
    """The row that settles the request, which a plan writes beside one per candidate it absorbed."""
    with make_session() as db:
        rows = list(db.scalars(select(UsageLog).where(UsageLog.user_id == "named", UsageLog.status != "absorbed")))
        assert len(rows) == 1, rows
        db.expunge(rows[0])
        return rows[0]


def _token_hold(make_session: Callable[[], Session]) -> int:
    """The tokens the request held, as the ledger behind the counters recorded them."""
    with make_session() as db:
        reservation = db.execute(select(BudgetReservation).where(BudgetReservation.user_id == "named")).scalar_one()
        return reservation.token_estimate


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_an_answer_without_usage_on_an_alternate_region_settles_by_its_implementation(
    client: TestClient, db_session_factory: Callable[[], Session], stream: bool
) -> None:
    """The dispatch is re-keyed onto the region's name, and the settlement prices the implementation behind it.

    The model wrote nothing, so a rate asked by a name no catalog describes prices the caller's declared
    million output tokens, and the row is charged for output the model could not write.
    """
    # Priced first, so the provider's roster arrives with the models switched on.
    _price(client)
    _served_by_the_alternate_region(client)
    headers = _key(client)

    with patch("gateway.api.routes.chat.acompletion", new=_answer(None, stream=stream)):
        response = _chat(client, headers, stream=stream)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    # At most the four thousand the model writes, which it did not, at $1,000 per million. Priced by the
    # declared million instead, the same row costs a thousand dollars.
    assert Decimal(str(row.cost)) < Decimal("20")


def test_the_alternate_region_is_held_at_its_implementation(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    """Admission prices the name the caller asked for, and the hosted hold reprices for the region that serves.

    Held by the region's name, the declared million is held in full; held by its implementation, the four
    thousand the model writes bounds the hold.
    """
    _price(client)
    _served_by_the_alternate_region(client)
    headers = _key(client)

    with patch("gateway.api.routes.chat.acompletion", new=_answer(USAGE, stream=False)):
        response = _chat(client, headers)

    assert response.status_code == 200, response.text
    hold = _token_hold(db_session_factory)
    assert OUTPUT_LIMIT < hold < DECLARED_CAP


def test_the_region_that_serves_is_held_at_its_implementation(
    funded_client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    """Funded, the deployment takes a hold for the candidate that serves, and it is priced by its implementation.

    That hold grows the request to what the region it serves on costs. A request whose head and candidate
    both serve on a high implementation limit would be bounded by either name, so the candidate's limit
    alone is what keeps this under the declared cap.
    """
    client = funded_client
    _price(client, f"{UPSTREAM}:{SECOND}", MODEL)
    _served_by_the_alternate_region(client)
    posted = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "heads", "spec": {"select": [{"default": f"{UPSTREAM}:{SECOND}"}], "on_failure": [MODEL]}},
        headers=MASTER,
    )
    assert posted.status_code in (200, 201), posted.text
    headers = _key(client)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_head_fails)):
        response = _chat(client, headers, "heads")

    assert response.status_code == 200, response.text
    hold = _token_hold(db_session_factory)
    assert OUTPUT_LIMIT < hold < DECLARED_CAP


def test_a_request_admitted_on_a_slugs_name_is_held_at_its_implementation(
    slug_client: TestClient, db_session_factory: Callable[[], Session], public_dns: None
) -> None:
    """Admission prices a single-attempt request on the slug the caller asked for, by the implementation behind it.

    Asked by the slug's name the catalog finds no output limit, so the caller's declared million is held in
    full; asked by the implementation the key resolved to, the four thousand the model writes bounds the hold.
    """
    client = slug_client
    _offered(client)
    _price(client, f"{SLUG}:{BARE}")
    headers = _key(client)

    with patch("gateway.api.routes.chat.acompletion", new=_answer(USAGE, stream=False)):
        response = _chat(client, headers, f"{SLUG}:{BARE}")

    assert response.status_code == 200, response.text
    hold = _token_hold(db_session_factory)
    assert OUTPUT_LIMIT < hold < DECLARED_CAP


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
def test_a_plans_answer_without_usage_settles_by_the_candidate_that_served_it(
    client: TestClient, db_session_factory: Callable[[], Session], streamed: bool
) -> None:
    """A plan's head is cut and its candidate answers without usage, on the region every candidate is served by.

    The candidate's dispatch is the one the settlement prices, and it prices the implementation behind the
    region's name. Priced by the region's name, the declared million is charged instead.
    """
    # Priced first, so the provider's roster arrives with the models switched on.
    _price(client, f"{UPSTREAM}:{SECOND}", MODEL)
    _served_by_the_alternate_region(client)
    posted = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "heads", "spec": {"select": [{"default": f"{UPSTREAM}:{SECOND}"}], "on_failure": [MODEL]}},
        headers=MASTER,
    )
    assert posted.status_code in (200, 201), posted.text
    headers = _key(client)

    async def head_fails(**kwargs: Any) -> Any:
        if str(kwargs["model"].rpartition(":")[2]) == SECOND:
            request = httpx.Request("POST", "http://primary.test/v1")
            raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))
        if not streamed:
            return _completion(None)

        async def chunks() -> Any:
            for chunk in _chunks(None):
                yield chunk

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=head_fails)):
        response = _chat(client, headers, "heads", stream=streamed)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    assert row.status == "success"
    # At most the four thousand the model writes, at $1,000 per million. Priced by the declared million, the
    # same row costs a thousand dollars.
    assert Decimal(str(row.cost)) < Decimal("20")


def test_the_candidate_a_plan_serves_on_its_slug_is_held_at_its_implementation(
    slug_client: TestClient, db_session_factory: Callable[[], Session], public_dns: None
) -> None:
    """A plan's candidate is repriced for the credential that serves it, under the slug's implementation.

    The head is cut and the organization key's slug serves a caller who declared a million output tokens.
    The top-up asked by the slug finds no limit, and the hold stays at the head's rather than this model's.
    """
    client = slug_client
    _offered(client)
    _price(client, f"{SLUG}:{BARE}")
    posted = client.post(
        f"{API_ROOT}/routing/policies",
        json={
            "name": "heads",
            "spec": {"select": [{"default": f"{UPSTREAM}:{BARE}"}], "on_failure": [f"{SLUG}:{BARE}"]},
        },
        headers=MASTER,
    )
    assert posted.status_code in (200, 201), posted.text
    headers = _key(client, max_budget=100_000_000.0)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_head_fails)):
        response = _chat(client, headers, "heads")

    assert response.status_code == 200, response.text
    hold = _token_hold(db_session_factory)
    assert OUTPUT_LIMIT < hold < DECLARED_CAP
