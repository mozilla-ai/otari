"""An organization's provider and model maker filters, from the guardrail write to dispatch and the catalog.

Seven hosted providers serve one model, so a catalog id compiles to a plan over
all seven. The provider call is stubbed and nothing leaves the process.
"""

import uuid
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from any_llm.types.model import Model
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.tenancy import DashboardSession, OrganizationMember, User
from gateway.services import catalog as selectors
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.org_provider_key_service import reset_org_provider_cache

from .conftest import build_test_client, shared_test_config

PROVIDERS_PATH = f"{API_ROOT}/hosted-providers"
KEYS_PATH = f"{API_ROOT}/organizations/me/provider-keys"
MODEL = "mistralai/mistral-small-4"
MASTER = {"Authorization": "Bearer test-master-key"}
HOSTS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf")


def _hosted(name: str) -> dict[str, Any]:
    return {"provider": "openai", "api_key": f"sk-{name}", "api_base": f"https://{name}.hosted.example/v1"}


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    return shared_test_config(postgres_url, {}).model_copy(
        update={"hosted_providers": {name: _hosted(name) for name in HOSTS}}
    )


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    reset_org_provider_cache()
    yield
    reset_org_provider_cache()
    selectors.reset_selector_index()


@pytest.fixture(autouse=True)
def _listing(monkeypatch: pytest.MonkeyPatch) -> None:
    pricing = {"input_price_per_million": 0.1, "output_price_per_million": 0.3}

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        model = Model(id=MODEL, object="model", created=0, owned_by="mistralai", pricing=pricing)  # type: ignore[call-arg]
        return ProviderDiscovery(provider=impl_name, models=[model])

    async def _own_key(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="deepseek-flash", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", _stub)
    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _own_key)


@pytest.fixture
def client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(test_config)


@pytest.fixture
def ready(client: TestClient, master_key_header: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Every host serving the model, an API key, and the default workspace's id."""
    for index, name in enumerate(HOSTS):
        refreshed = client.post(f"{PROVIDERS_PATH}/{name}/models/refresh", headers=master_key_header)
        assert refreshed.status_code == 200, refreshed.text
        [row] = client.get(f"{PROVIDERS_PATH}/{name}/models", headers=master_key_header).json()["data"]
        # Cheapest first in host order, so the plan's head is the first host.
        rates = {"input_price_per_million": 0.1 + index / 100, "output_price_per_million": 0.3, "enabled": True}
        priced = client.patch(f"{PROVIDERS_PATH}/{name}/models/{row['id']}", json=rates, headers=master_key_header)
        assert priced.status_code == 200, priced.text
    minted = client.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master_key_header)
    assert minted.status_code == 200, minted.text
    [workspace] = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"]
    return workspace["id"], {API_KEY_HEADER: f"Bearer {minted.json()['key']}"}


def _filters(client: TestClient, headers: dict[str, str], **body: Any) -> Any:
    return client.put(f"{API_ROOT}/organizations/me/provider-filters", json=body, headers=headers)


def _stored_filters(client: TestClient, headers: dict[str, str]) -> Any:
    response = client.get(f"{API_ROOT}/organizations/me/provider-filters", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _completion(model: str) -> ChatCompletion:
    return ChatCompletion(
        id="cmpl-1",
        choices=[Choice(finish_reason="stop", index=0, message=ChatCompletionMessage(role="assistant", content="hi"))],
        created=0,
        model=model,
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _chat(client: TestClient, headers: dict[str, str], model: str = MODEL) -> tuple[Any, AsyncMock]:
    provider = AsyncMock(return_value=_completion(model))
    with patch("gateway.api.routes.chat.acompletion", new=provider):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            headers=headers,
        )
    return response, provider


def _served_by(provider: AsyncMock) -> set[str]:
    """Every host is an OpenAI-compatible upstream, told apart by its base URL."""
    return {call.kwargs["api_base"].split("//", 1)[1].split(".", 1)[0] for call in provider.await_args_list}


def test_the_filters_store_folded_lists_and_a_later_write_keeps_them(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _ = ready
    saved = _filters(
        client,
        master_key_header,
        allowed_providers=[" Alpha", "alpha", "bravo"],
        blocked_providers=["charlie"],
        blocked_vendors=["Meta"],
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["allowed_providers"] == ["alpha", "bravo"]

    later = _filters(client, master_key_header, allowed_vendors=["Mistral AI"])

    assert later.status_code == 200, later.text
    body = later.json()
    assert body["allowed_providers"] == ["alpha", "bravo"]
    assert body["blocked_providers"] == ["charlie"]
    assert body["blocked_vendors"] == ["meta"]
    assert body["allowed_vendors"] == ["mistral ai"]
    assert _stored_filters(client, master_key_header) == body

    cleared = _filters(client, master_key_header, allowed_providers=[])
    assert cleared.json()["allowed_providers"] is None


def test_a_provider_on_both_lists_is_refused_and_nothing_is_saved(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _ = ready
    assert _filters(client, master_key_header, allowed_providers=["alpha"]).status_code == 200

    refused = _filters(client, master_key_header, blocked_providers=["alpha"])

    assert refused.status_code == 400, refused.text
    assert "alpha" in refused.json()["detail"]
    assert _stored_filters(client, master_key_header)["blocked_providers"] == []


def test_concurrent_opposite_edits_cannot_save_overlapping_filters(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _ = ready
    with ThreadPoolExecutor(max_workers=2) as pool:
        allow = pool.submit(_filters, client, master_key_header, allowed_providers=["alpha"])
        block = pool.submit(_filters, client, master_key_header, blocked_providers=["alpha"])
        assert sorted([allow.result().status_code, block.result().status_code]) == [200, 400]

    stored = _stored_filters(client, master_key_header)
    assert bool(stored["allowed_providers"]) != bool(stored["blocked_providers"])


def test_a_blocked_provider_is_never_chosen_and_the_cap_counts_only_allowed_ones(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    """Five blocked offerings fill the five-candidate cap unless the filter runs before it."""
    _, key = ready
    assert _filters(client, master_key_header, blocked_providers=list(HOSTS[:5])).status_code == 200

    for _ in range(4):
        response, provider = _chat(client, key)
        assert response.status_code == 200, response.text
        assert _served_by(provider) <= set(HOSTS[5:])


def test_an_allow_list_serves_only_the_providers_it_names(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, allowed_providers=["golf"]).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 200, response.text
    assert _served_by(provider) == {"golf"}


def test_the_filter_applies_to_every_workspace_in_the_organization(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, allowed_providers=["golf"]).status_code == 200
    other = client.post(f"{API_ROOT}/workspaces", json={"name": "Other"}, headers=master_key_header)
    assert other.status_code == 201, other.text
    minted = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "other", "workspace_id": other.json()["id"]},
        headers=master_key_header,
    )
    assert minted.status_code == 200, minted.text
    other_key = {API_KEY_HEADER: f"Bearer {minted.json()['key']}"}

    for headers in (key, other_key):
        response, provider = _chat(client, headers)
        assert response.status_code == 200, response.text
        assert _served_by(provider) == {"golf"}


def test_a_model_no_allowed_provider_serves_is_refused_before_any_upstream_call(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, blocked_providers=list(HOSTS)).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    assert "Guardrails" in response.text
    provider.assert_not_awaited()


def test_admission_reads_a_committed_block_even_without_a_worker_snapshot(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, blocked_providers=["alpha"]).status_code == 200
    with (
        patch("gateway.services.providers._workspace_hosted_access._org_filters", {}),
        patch("gateway.services.providers._workspace_hosted_access._workspace_orgs", {}),
    ):
        response, provider = _chat(client, key, model=f"alpha:{MODEL}")
    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    provider.assert_not_awaited()


def test_a_pinned_offering_on_a_blocked_provider_is_refused(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, blocked_providers=["alpha"]).status_code == 200

    response, provider = _chat(client, key, model=f"alpha:{MODEL}")

    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    assert "blocks the provider 'alpha'" in response.json()["detail"]
    provider.assert_not_awaited()


def test_a_pinned_offering_off_the_allow_list_names_it_and_not_the_allowed_provider(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, allowed_providers=["alpha"]).status_code == 200

    response, provider = _chat(client, key, model=f"bravo:{MODEL}")

    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert "'bravo' is not on this organization's allowed providers" in detail
    assert "alpha" not in detail
    provider.assert_not_awaited()


def test_a_blocked_maker_is_refused_on_every_provider(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, blocked_vendors=["Mistral AI"]).status_code == 200

    response, provider = _chat(client, key)
    pinned, _ = _chat(client, key, model=f"alpha:{MODEL}")

    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    # The maker rule is named, never a provider and never the provider lists.
    for refused, selector in ((response, MODEL), (pinned, f"alpha:{MODEL}")):
        detail = refused.json()["detail"].replace(selector, "")
        assert "blocks models made by Mistral AI" in detail, detail
        assert "Guardrails" in detail
        assert not any(host in detail for host in HOSTS)
    provider.assert_not_awaited()


def test_a_maker_rule_is_named_even_where_a_provider_rule_also_refuses(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    lists = {"blocked_providers": ["alpha"], "blocked_vendors": ["Mistral AI"]}
    assert _filters(client, master_key_header, **lists).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 403, response.text
    assert "blocks models made by Mistral AI" in response.json()["detail"]
    provider.assert_not_awaited()


def test_a_maker_off_the_allowed_makers_is_named_in_the_refusal(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, allowed_vendors=["OpenAI"]).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 403, response.text
    assert "is made by Mistral AI" in response.json()["detail"]
    provider.assert_not_awaited()


def test_an_allowed_maker_list_leaves_its_makers_models_served(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    assert _filters(client, master_key_header, allowed_vendors=["Mistral AI"]).status_code == 200

    response, _ = _chat(client, key)

    assert response.status_code == 200, response.text


def test_a_blocked_provider_stops_the_organizations_own_key(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    created = client.post(
        KEYS_PATH,
        json={"provider": "deepseek", "name": "DeepSeek", "api_key": "sk-ds-1234"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    assert client.get(f"{KEYS_PATH}/{created.json()['id']}/models", headers=master_key_header).status_code == 200
    assert client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=master_key_header).status_code == 200
    served, _ = _chat(client, key, model="deepseek:deepseek-flash")
    assert served.status_code == 200, served.text

    assert _filters(client, master_key_header, blocked_providers=["deepseek"]).status_code == 200
    response, provider = _chat(client, key, model="deepseek:deepseek-flash")

    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    provider.assert_not_awaited()
    listed = {model["id"] for model in client.get(f"{API_ROOT}/models", headers=key).json()["data"]}
    assert not any("deepseek" in model for model in listed)


def _own_keys(client: TestClient, headers: dict[str, str], *names: str) -> dict[str, str]:
    """DeepSeek keys on custom endpoints, so each is reached by its own slug; returns slug by name."""
    slugs: dict[str, str] = {}
    for name in names:
        created = client.post(
            KEYS_PATH,
            json={
                "provider": "deepseek",
                "name": name,
                "api_key": f"sk-{name.lower()}-1234",
                "api_base": f"https://{name.lower()}.keys.example/v1",
            },
            headers=headers,
        )
        assert created.status_code == 201, created.text
        assert client.get(f"{KEYS_PATH}/{created.json()['id']}/models", headers=headers).status_code == 200
        slugs[name] = created.json()["slug"]
    assert client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=headers).status_code == 200
    return slugs


@pytest.mark.usefixtures("public_dns")
def test_a_list_names_one_key_by_its_slug_or_every_key_by_its_provider(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    slugs = _own_keys(client, master_key_header, "Team", "Sandbox")
    team, sandbox = f"{slugs['Team']}:deepseek-flash", f"{slugs['Sandbox']}:deepseek-flash"

    assert _filters(client, master_key_header, blocked_providers=[slugs["Sandbox"]]).status_code == 200
    assert _chat(client, key, model=team)[0].status_code == 200
    refused, provider = _chat(client, key, model=sandbox)
    assert refused.status_code == 403, refused.text
    assert f"blocks the provider '{slugs['Sandbox']}'" in refused.json()["detail"]
    provider.assert_not_awaited()

    assert _filters(client, master_key_header, blocked_providers=["deepseek"]).status_code == 200
    assert {_chat(client, key, model=model)[0].status_code for model in (team, sandbox)} == {403}

    allow_team = {"blocked_providers": [], "allowed_providers": [slugs["Team"]]}
    assert _filters(client, master_key_header, **allow_team).status_code == 200
    assert _chat(client, key, model=team)[0].status_code == 200
    off_list = _chat(client, key, model=sandbox)[0]
    assert off_list.status_code == 403
    assert slugs["Team"] not in off_list.json()["detail"]


def test_the_catalog_lists_only_allowed_offerings(
    client: TestClient, ready: tuple[str, dict[str, str]], master_key_header: dict[str, str]
) -> None:
    _, key = ready
    before = client.get(f"{API_ROOT}/catalog/models", headers=key).json()["models"]
    [entry] = [model for model in before if model["id"] == MODEL]
    assert set(entry["providers"]) == set(HOSTS)

    assert _filters(client, master_key_header, allowed_providers=["alpha", "bravo"]).status_code == 200
    after = client.get(f"{API_ROOT}/catalog/models", headers=key).json()["models"]

    [entry] = [model for model in after if model["id"] == MODEL]
    assert set(entry["providers"]) == {"alpha", "bravo"}


@pytest.fixture
def signed_in(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> Iterator[str]:
    """A dashboard session for an admin of the default workspace's organization; yields the workspace id."""
    workspace_id, _ = ready
    [workspace] = client.get(f"{API_ROOT}/workspaces", headers=MASTER).json()["data"]
    organization_id = uuid.UUID(workspace["organization_id"])
    session = db_session_factory()
    try:
        user = User(email="admin@filters.test", full_name="Admin", active_organization_id=organization_id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(OrganizationMember(organization_id=organization_id, user_id=user.id, role="admin", status="active"))
        session.add(
            DashboardSession(
                token_hash=hash_session_token("otari-sess-filters"),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
    finally:
        session.close()
    client.cookies.set(SESSION_COOKIE_NAME, "otari-sess-filters")
    yield workspace_id
    client.cookies.clear()


def _catalog(client: TestClient, workspace_id: str, **params: Any) -> Any:
    response = client.get(f"{API_ROOT}/catalog/models", params={"workspace_id": workspace_id, **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_dashboard_catalog_counts_and_lists_what_the_filters_hide(client: TestClient, signed_in: str) -> None:
    assert _catalog(client, signed_in)["hidden_by_provider_filters"] == 0

    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200

    shown = _catalog(client, signed_in)
    assert MODEL not in {model["id"] for model in shown["models"]}
    assert shown["hidden_by_provider_filters"] == 1
    hidden = _catalog(client, signed_in, provider_filters="hidden")
    assert [model["id"] for model in hidden["models"]] == [MODEL]


def test_the_organization_catalog_without_a_workspace_applies_the_filter(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha", "bravo"]).status_code == 200

    response = client.get(f"{API_ROOT}/catalog/models")

    assert response.status_code == 200, response.text
    body = response.json()
    [entry] = [model for model in body["models"] if model["id"] == MODEL]
    assert set(entry["providers"]) == set(HOSTS) - {"alpha", "bravo"}


def test_model_detail_prices_allowed_offerings_and_marks_the_filtered_ones(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha", "bravo"]).status_code == 200

    response = client.get(
        f"{API_ROOT}/catalog/models/{MODEL}", params={"workspace_id": signed_in, "include_filtered": True}
    )

    assert response.status_code == 200, response.text
    detail = response.json()
    marks = {offering["provider"]: offering["provider_filtered"] for offering in detail["offerings"]}
    assert marks == {name: name in ("alpha", "bravo") for name in HOSTS}
    # alpha is the cheapest offering, so the headline moves to charlie's rate.
    assert detail["min_input_price_per_million"] == pytest.approx(0.12)
    assert detail["offering_count"] == 5
    assert detail["hidden_by_provider_filters"] is False


def test_model_detail_still_answers_when_every_offering_is_filtered(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200

    response = client.get(
        f"{API_ROOT}/catalog/models/{MODEL}", params={"workspace_id": signed_in, "include_filtered": True}
    )

    assert response.status_code == 200, response.text
    assert response.json()["hidden_by_provider_filters"] is True
    assert all(offering["provider_filtered"] for offering in response.json()["offerings"])


def test_the_preview_counts_what_unsaved_filters_keep(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    preview = f"{API_ROOT}/catalog/provider-filters/preview"

    everything = client.post(preview, json={})
    nothing = client.post(preview, json={"blocked_providers": list(HOSTS)})
    by_maker = client.post(preview, json={"blocked_vendors": ["Mistral AI"]})

    assert everything.status_code == 200, everything.text
    body = everything.json()
    # The saved block on alpha is lifted: the preview counts from the unfiltered catalog.
    assert (body["total_models"], body["kept_models"]) == (1, 1)
    assert {option["name"] for option in body["providers"]} == set(HOSTS)
    assert all(option["sources"] == ["hosted"] and option["model_count"] == 1 for option in body["providers"])
    assert body["vendors"] == [{"name": "Mistral AI", "model_count": 1}]
    assert nothing.json()["kept_models"] == 0
    assert by_maker.json()["kept_models"] == 0


@pytest.mark.usefixtures("public_dns")
def test_the_preview_lists_each_own_key_by_its_name(client: TestClient, signed_in: str) -> None:
    slugs = _own_keys(client, MASTER, "Team", "Sandbox")
    # A price for the bare provider type lists a route no key answers to; it is not offered as a key.
    priced = client.post(
        f"{API_ROOT}/organizations/me/pricing",
        json={"model_key": "deepseek:deepseek-flash", "input_price_per_million": 1, "output_price_per_million": 2},
        headers=MASTER,
    )
    assert priced.status_code in (200, 201), priced.text
    assert client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=MASTER).status_code == 200
    preview = f"{API_ROOT}/catalog/provider-filters/preview"

    body = client.post(preview, json={}).json()
    keys = {option["name"]: option["display_name"] for option in body["providers"] if option["sources"] == ["own_key"]}
    only_team = client.post(preview, json={"allowed_providers": [slugs["Team"]]}).json()

    assert keys == {slugs["Team"]: "Team", slugs["Sandbox"]: "Sandbox"}
    # The hosted model is no longer reachable; the key's model is.
    assert (only_team["total_models"], only_team["kept_models"]) == (2, 1)

    blocked = client.post(preview, json={"blocked_providers": [*HOSTS, *slugs.values()]})
    assert blocked.status_code == 200, blocked.text
    assert blocked.json()["kept_models"] == 0


def test_an_allowed_model_is_listed_and_described_as_it_is_unfiltered(client: TestClient, signed_in: str) -> None:
    unfiltered = {model["id"]: model for model in _catalog(client, signed_in)["models"]}

    assert _filters(client, MASTER, allowed_providers=["golf"]).status_code == 200
    listed = {model["id"]: model for model in _catalog(client, signed_in)["models"]}

    assert set(listed) == set(unfiltered)
    kept = listed[MODEL]
    assert kept["providers"] == ["golf"]
    for field in ("name", "vendor", "capabilities", "context_window", "type"):
        assert kept[field] == unfiltered[MODEL][field], field


def test_the_preview_is_for_signed_in_callers_only(client: TestClient, ready: tuple[str, dict[str, str]]) -> None:
    _, key = ready

    response = client.post(f"{API_ROOT}/catalog/provider-filters/preview", json={}, headers=key)

    assert response.status_code == 403, response.text


def test_only_organization_managers_may_read_or_write_the_filters(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    _ = ready
    [workspace] = client.get(f"{API_ROOT}/workspaces", headers=MASTER).json()["data"]
    organization_id = uuid.UUID(workspace["organization_id"])
    session = db_session_factory()
    try:
        user = User(email="member@filters.test", full_name="Member", active_organization_id=organization_id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(
            OrganizationMember(organization_id=organization_id, user_id=user.id, role="member", status="active")
        )
        session.add(
            DashboardSession(
                token_hash=hash_session_token("otari-sess-member"),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
    finally:
        session.close()
    client.cookies.set(SESSION_COOKIE_NAME, "otari-sess-member")
    try:
        read = client.get(f"{API_ROOT}/organizations/me/provider-filters")
        write = client.put(f"{API_ROOT}/organizations/me/provider-filters", json={"blocked_providers": ["alpha"]})
    finally:
        client.cookies.clear()

    assert read.status_code == 403, read.text
    assert write.status_code == 403, write.text


def test_no_hidden_models_without_filters(client: TestClient, signed_in: str) -> None:
    response = client.get(
        f"{API_ROOT}/catalog/models", params={"workspace_id": signed_in, "provider_filters": "hidden"}
    )
    assert response.status_code == 200
    assert response.json()["models"] == []


def test_default_detail_excludes_blocked_offerings(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    path = f"{API_ROOT}/catalog/models/{MODEL}"
    response = client.get(path, params={"workspace_id": signed_in})
    assert response.status_code == 200
    assert "alpha" not in {o["provider"] for o in response.json()["offerings"]}
    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200
    assert client.get(path, params={"workspace_id": signed_in}).status_code == 404


def test_stale_filter_edit_leaves_new_rules_intact(client: TestClient, signed_in: str) -> None:
    previous = _stored_filters(client, MASTER)["version"]
    assert _filters(client, MASTER, blocked_providers=["alpha"], expected_version=previous).status_code == 200
    assert _filters(client, MASTER, blocked_providers=[], expected_version=previous).status_code == 409
    assert _stored_filters(client, MASTER)["blocked_providers"] == ["alpha"]
