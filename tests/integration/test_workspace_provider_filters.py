"""An organization's provider and model maker filters, from the guardrail write to dispatch and the catalog.

Seven hosted providers serve one model, so a catalog id compiles to a plan over
all seven. The provider call is stubbed and nothing leaves the process.
"""

import uuid
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.batch import Batch
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    Choice,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Usage,
)
from any_llm.types.model import Model
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.inference import BatchRecord
from gateway.models.providers import WorkspaceProviderFilters
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, WorkspaceMember
from gateway.repositories.providers import StoredProviderFilter
from gateway.services import catalog as selectors
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.model_capabilities import Capabilities
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.org_provider_key_service import reset_org_provider_cache

from .conftest import build_test_client, shared_test_config

PROVIDERS_PATH = f"{API_ROOT}/hosted-providers"
KEYS_PATH = f"{API_ROOT}/organizations/me/provider-keys"
MODEL = "mistralai/mistral-small-4"
MASTER = {"Authorization": "Bearer test-master-key"}
IMAGE_DATA = "iVBORw0KGgo="
IMAGE_URL = f"data:image/png;base64,{IMAGE_DATA}"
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
    assert "Model & provider access in Settings" in response.text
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
        assert "Model & provider access in Settings" in detail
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


def test_the_preview_reads_a_hosted_models_maker_where_dispatch_does(
    client: TestClient, ready: tuple[str, dict[str, str]], signed_in: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hosts are named alpha to golf and implemented by openai, the only one models.dev knows."""
    _ = signed_in
    known = SimpleNamespace(name=None, canonical_model_id="nvidia/chat")
    catalog = SimpleNamespace(model_for=lambda provider_type, _: known if provider_type == "openai" else None)
    monkeypatch.setattr("gateway.services.providers._hosted_vendors.cached_models_dev_catalog", lambda: catalog)

    preview = client.post(f"{API_ROOT}/catalog/provider-filters/preview", json={"blocked_vendors": ["NVIDIA"]})
    assert _filters(client, MASTER, blocked_vendors=["NVIDIA"]).status_code == 200
    refused, provider = _chat(client, ready[1])

    assert preview.status_code == 200, preview.text
    assert (preview.json()["total_models"], preview.json()["kept_models"]) == (1, 0)
    assert refused.status_code == 403, refused.text
    provider.assert_not_awaited()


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


def _workspace_path(workspace_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/provider-filters"


def _ws_filters(client: TestClient, workspace_id: str, **body: Any) -> Any:
    return client.put(_workspace_path(workspace_id), json=body, headers=MASTER)


def _ws_read(client: TestClient, workspace_id: str) -> Any:
    response = client.get(_workspace_path(workspace_id), headers=MASTER)
    assert response.status_code == 200, response.text
    return response.json()


def _second_workspace(client: TestClient) -> tuple[str, dict[str, str]]:
    other = client.post(f"{API_ROOT}/workspaces", json={"name": "Other"}, headers=MASTER)
    assert other.status_code == 201, other.text
    minted = client.post(
        f"{API_ROOT}/keys", json={"key_name": "other", "workspace_id": other.json()["id"]}, headers=MASTER
    )
    assert minted.status_code == 200, minted.text
    return other.json()["id"], {API_KEY_HEADER: f"Bearer {minted.json()['key']}"}


def _organization_of(client: TestClient) -> uuid.UUID:
    workspaces = client.get(f"{API_ROOT}/workspaces", headers=MASTER).json()["data"]
    return uuid.UUID(workspaces[0]["organization_id"])


def _sign_in(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    name: str,
    organization_id: uuid.UUID,
    *,
    organization_role: str = "member",
    workspace_id: str | None = None,
    workspace_role: str = "member",
) -> None:
    session = db_session_factory()
    try:
        user = User(email=f"{name}@filters.test", full_name=name, active_organization_id=organization_id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(
            OrganizationMember(
                organization_id=organization_id, user_id=user.id, role=organization_role, status="active"
            )
        )
        if workspace_id is not None:
            session.add(
                WorkspaceMember(
                    workspace_id=uuid.UUID(workspace_id), user_id=user.id, role=workspace_role, status="active"
                )
            )
        session.add(
            DashboardSession(
                token_hash=hash_session_token(f"otari-sess-{name}"),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
    finally:
        session.close()
    client.cookies.set(SESSION_COOKIE_NAME, f"otari-sess-{name}")


def test_a_workspace_block_applies_to_the_next_request_of_that_workspace_only(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    _, other_key = _second_workspace(client)
    assert _chat(client, key, model=f"alpha:{MODEL}")[0].status_code == 200

    assert _ws_filters(client, workspace_id, blocked_providers=["alpha"]).status_code == 200
    refused, provider = _chat(client, key, model=f"alpha:{MODEL}")

    assert refused.status_code == 403, refused.text
    assert refused.headers["Otari-Error-Code"] == "provider_filtered"
    assert "This workspace blocks the provider 'alpha'" in refused.json()["detail"]
    assert "this workspace's Model & provider access in Settings" in refused.json()["detail"]
    provider.assert_not_awaited()
    assert _chat(client, other_key, model=f"alpha:{MODEL}")[0].status_code == 200

    assert _ws_filters(client, workspace_id, blocked_providers=[]).status_code == 200
    assert _chat(client, key, model=f"alpha:{MODEL}")[0].status_code == 200


@pytest.mark.parametrize(
    ("organization", "workspace", "served", "refused"),
    [
        (
            {"blocked_providers": ["alpha"]},
            {"allowed_providers": ["alpha", "bravo"]},
            {"bravo"},
            {"alpha": "organization", "charlie": "workspace"},
        ),
        (
            {"allowed_providers": ["alpha", "bravo"]},
            {"blocked_providers": ["alpha"]},
            {"bravo"},
            {"alpha": "workspace", "charlie": "organization"},
        ),
        (
            {"allowed_providers": ["alpha", "bravo"]},
            {"allowed_providers": ["bravo", "charlie"]},
            {"bravo"},
            {"alpha": "workspace", "charlie": "organization"},
        ),
        (
            {"blocked_providers": ["alpha"]},
            {"blocked_providers": ["alpha", "bravo"]},
            set(HOSTS[2:]),
            {"alpha": "organization", "bravo": "workspace"},
        ),
    ],
)
def test_the_workspace_only_narrows_what_the_organization_allows(
    client: TestClient,
    ready: tuple[str, dict[str, str]],
    organization: dict[str, list[str]],
    workspace: dict[str, list[str]],
    served: set[str],
    refused: dict[str, str],
) -> None:
    workspace_id, key = ready
    assert _filters(client, MASTER, **organization).status_code == 200
    assert _ws_filters(client, workspace_id, **workspace).status_code == 200

    for host in HOSTS:
        response, _ = _chat(client, key, model=f"{host}:{MODEL}")
        assert response.status_code == (200 if host in served else 403), (host, response.text)
    for _ in range(3):
        response, provider = _chat(client, key)
        assert response.status_code == 200, response.text
        assert _served_by(provider) <= served
    for host, level in refused.items():
        detail = _chat(client, key, model=f"{host}:{MODEL}")[0].json()["detail"]
        assert f"this {level}" in detail.lower(), detail


@pytest.mark.parametrize(
    ("organization", "workspace", "level"),
    [
        ({"blocked_vendors": ["Mistral AI"]}, {"allowed_vendors": ["Mistral AI"]}, "organization"),
        ({"allowed_vendors": ["Mistral AI"]}, {"blocked_vendors": ["Mistral AI"]}, "workspace"),
        ({"allowed_providers": ["alpha"]}, {"blocked_vendors": ["Mistral AI"]}, "workspace"),
        ({"blocked_vendors": ["Mistral AI"]}, {"blocked_providers": ["alpha"]}, "organization"),
    ],
)
def test_maker_and_provider_rules_compose_across_levels(
    client: TestClient,
    ready: tuple[str, dict[str, str]],
    organization: dict[str, list[str]],
    workspace: dict[str, list[str]],
    level: str,
) -> None:
    workspace_id, key = ready
    assert _filters(client, MASTER, **organization).status_code == 200
    assert _ws_filters(client, workspace_id, **workspace).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 403, response.text
    assert f"this {level}" in response.json()["detail"].lower()
    provider.assert_not_awaited()


def test_a_workspace_block_stops_embeddings_and_the_organizations_own_key(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    created = client.post(
        KEYS_PATH, json={"provider": "deepseek", "name": "DeepSeek", "api_key": "sk-ds-1234"}, headers=MASTER
    )
    assert created.status_code == 201, created.text
    assert client.get(f"{KEYS_PATH}/{created.json()['id']}/models", headers=MASTER).status_code == 200
    assert client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=MASTER).status_code == 200
    assert _chat(client, key, model="deepseek:deepseek-flash")[0].status_code == 200

    assert _ws_filters(client, workspace_id, blocked_providers=["deepseek", "alpha"]).status_code == 200
    own, own_provider = _chat(client, key, model="deepseek:deepseek-flash")
    embedding = AsyncMock()
    with patch("gateway.api.routes.embeddings.aembedding", new=embedding):
        embedded = client.post(f"{API_ROOT}/embeddings", json={"model": f"alpha:{MODEL}", "input": "hi"}, headers=key)

    for response in (own, embedded):
        assert response.status_code == 403, response.text
        assert response.headers["Otari-Error-Code"] == "provider_filtered"
    own_provider.assert_not_awaited()
    embedding.assert_not_awaited()
    listed = {model["id"] for model in client.get(f"{API_ROOT}/models", headers=key).json()["data"]}
    assert not any("deepseek" in model for model in listed)
    assert _ws_read(client, workspace_id)["blocked_keys"] == {created.json()["id"]: "workspace"}


def test_the_catalog_and_the_read_say_which_level_blocks(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    assert _ws_filters(client, signed_in, blocked_providers=["alpha", "bravo"]).status_code == 200

    read = _ws_read(client, signed_in)
    assert read["blocked_hosted_providers"] == {"alpha": "organization", "bravo": "workspace"}
    assert read["organization"]["blocked_providers"] == ["alpha"]
    detail = client.get(
        f"{API_ROOT}/catalog/models/{MODEL}", params={"workspace_id": signed_in, "include_filtered": True}
    ).json()
    marks = {offering["provider"]: offering["filtered_by"] for offering in detail["offerings"]}
    assert (marks["alpha"], marks["bravo"], marks["charlie"]) == ("organization", "workspace", None)
    [entry] = [model for model in _catalog(client, signed_in)["models"] if model["id"] == MODEL]
    assert set(entry["providers"]) == set(HOSTS) - {"alpha", "bravo"}

    assert _ws_filters(client, signed_in, blocked_providers=list(HOSTS)).status_code == 200
    assert _catalog(client, signed_in)["hidden_by_provider_filters"] == 1


def test_a_stale_workspace_edit_is_refused(client: TestClient, ready: tuple[str, dict[str, str]]) -> None:
    workspace_id, _ = ready
    previous = _ws_read(client, workspace_id)["version"]
    saved = _ws_filters(client, workspace_id, blocked_providers=["alpha"], expected_version=previous)
    assert saved.status_code == 200, saved.text

    stale = _ws_filters(client, workspace_id, blocked_providers=[], expected_version=previous)

    assert stale.status_code == 409, stale.text
    assert _ws_read(client, workspace_id)["blocked_providers"] == ["alpha"]


def test_a_workspace_name_on_both_lists_is_refused(client: TestClient, ready: tuple[str, dict[str, str]]) -> None:
    workspace_id, _ = ready

    response = _ws_filters(client, workspace_id, allowed_providers=["alpha"], blocked_providers=["Alpha"])

    assert response.status_code == 400, response.text
    assert _ws_read(client, workspace_id)["allowed_providers"] is None


def test_a_workspace_admin_who_manages_no_organization_edits_only_that_workspace(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    workspace_id, _ = ready
    other_id, _ = _second_workspace(client)
    _sign_in(
        client,
        db_session_factory,
        "lead",
        _organization_of(client),
        workspace_id=workspace_id,
        workspace_role="admin",
    )
    preview = f"{API_ROOT}/catalog/provider-filters/preview"
    try:
        assert client.get(_workspace_path(workspace_id)).status_code == 200
        assert client.put(_workspace_path(workspace_id), json={"blocked_providers": ["alpha"]}).status_code == 200
        assert client.post(preview, json={"workspace_id": workspace_id}).status_code == 200
        assert client.put(_workspace_path(other_id), json={"blocked_providers": ["alpha"]}).status_code == 404
        assert client.get(_workspace_path(other_id)).status_code == 404
        assert client.post(preview, json={"workspace_id": other_id}).status_code == 404
        assert client.post(preview, json={}).status_code == 403
        organization = f"{API_ROOT}/organizations/me/provider-filters"
        assert client.put(organization, json={"blocked_providers": []}).status_code == 403
    finally:
        client.cookies.clear()


def test_a_plain_member_reads_but_cannot_edit(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    workspace_id, _ = ready
    _sign_in(client, db_session_factory, "reader", _organization_of(client), workspace_id=workspace_id)
    try:
        read = client.get(_workspace_path(workspace_id))
        write = client.put(_workspace_path(workspace_id), json={"blocked_providers": ["alpha"]})
        preview = client.post(f"{API_ROOT}/catalog/provider-filters/preview", json={"workspace_id": workspace_id})
    finally:
        client.cookies.clear()

    assert read.status_code == 200, read.text
    assert write.status_code == 403, write.text
    assert preview.status_code == 403, preview.text


def test_another_organization_cannot_reach_the_workspace(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    workspace_id, _ = ready
    session = db_session_factory()
    try:
        elsewhere = Organization(name="Elsewhere", slug="elsewhere")
        session.add(elsewhere)
        session.commit()
        session.refresh(elsewhere)
        elsewhere_id = elsewhere.id
    finally:
        session.close()
    _sign_in(client, db_session_factory, "outsider", elsewhere_id, organization_role="owner")
    try:
        read = client.get(_workspace_path(workspace_id))
        write = client.put(_workspace_path(workspace_id), json={"blocked_providers": ["alpha"]})
        preview = client.post(f"{API_ROOT}/catalog/provider-filters/preview", json={"workspace_id": workspace_id})
    finally:
        client.cookies.clear()

    assert {read.status_code, write.status_code, preview.status_code} == {404}


def test_the_workspace_preview_counts_from_what_the_organization_leaves(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200
    preview = f"{API_ROOT}/catalog/provider-filters/preview"

    organization = client.post(preview, json={})
    workspace = client.post(preview, json={"workspace_id": signed_in})

    assert organization.status_code == 200, organization.text
    assert workspace.status_code == 200, workspace.text
    assert organization.json()["total_models"] == 1
    assert workspace.json()["total_models"] == 0
    # Blocked names are still listed, for the dialog to show as unavailable.
    assert {option["name"] for option in workspace.json()["providers"]} == set(HOSTS)


def test_the_workspace_preview_leaves_out_models_the_workspace_cannot_call(client: TestClient, signed_in: str) -> None:
    preview = f"{API_ROOT}/catalog/provider-filters/preview"
    for name in HOSTS:
        switched = client.put(
            f"{API_ROOT}/workspaces/{signed_in}/hosted-providers/{name}", json={"enabled": name == "bravo"}
        )
        assert switched.status_code == 200, switched.text

    open_draft = client.post(preview, json={"workspace_id": signed_in})
    blocking = client.post(preview, json={"workspace_id": signed_in, "blocked_providers": ["bravo"]})

    assert (open_draft.json()["total_models"], open_draft.json()["kept_models"]) == (1, 1)
    # The switched-off hosts would otherwise hide that this draft refuses everything.
    assert blocking.json()["kept_models"] == 0
    assert {option["name"] for option in blocking.json()["providers"]} == set(HOSTS)


@pytest.mark.parametrize("level", ["organization", "workspace"])
def test_a_catalog_id_is_embedded_by_the_first_offering_the_filters_leave(
    client: TestClient, ready: tuple[str, dict[str, str]], level: str
) -> None:
    workspace_id, key = ready
    if level == "organization":
        assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    else:
        assert _ws_filters(client, workspace_id, blocked_providers=["alpha"]).status_code == 200
    embedding = AsyncMock(
        return_value=CreateEmbeddingResponse(
            data=[Embedding(embedding=[0.1], index=0, object="embedding")],
            model=MODEL,
            object="list",
            usage=Usage(prompt_tokens=1, total_tokens=1),
        )
    )
    with patch("gateway.api.routes.embeddings.aembedding", new=embedding):
        served = client.post(f"{API_ROOT}/embeddings", json={"model": MODEL, "input": "hi"}, headers=key)
        pinned = client.post(f"{API_ROOT}/embeddings", json={"model": f"alpha:{MODEL}", "input": "hi"}, headers=key)

    assert served.status_code == 200, served.text
    assert _served_by(embedding) == {"bravo"}
    assert pinned.status_code == 403, pinned.text


def test_a_static_policy_on_a_catalog_id_embeds_by_an_offering_the_filters_leave(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    _, key = ready
    policy = {"name": "embed", "spec": {"select": [{"default": MODEL}]}}
    created = client.post(f"{API_ROOT}/routing/policies", json=policy, headers=MASTER)
    assert created.status_code == 200, created.text
    assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    embedding = AsyncMock(
        return_value=CreateEmbeddingResponse(
            data=[Embedding(embedding=[0.1], index=0, object="embedding")],
            model=MODEL,
            object="list",
            usage=Usage(prompt_tokens=1, total_tokens=1),
        )
    )
    with patch("gateway.api.routes.embeddings.aembedding", new=embedding):
        served = client.post(f"{API_ROOT}/embeddings", json={"model": "embed", "input": "hi"}, headers=key)
    assert served.status_code == 200, served.text
    assert _served_by(embedding) == {"bravo"}


def test_the_model_list_reads_a_block_another_worker_cleared(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    organization_id = client.get(f"{API_ROOT}/workspaces", headers=MASTER).json()["data"][0]["organization_id"]
    stale = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset(HOSTS),
        allowed_vendors=None,
        blocked_vendors=frozenset(),
    )
    with (
        patch("gateway.services.providers._workspace_hosted_access._org_filters", {uuid.UUID(organization_id): stale}),
        patch(
            "gateway.services.providers._workspace_hosted_access._workspace_orgs",
            {uuid.UUID(workspace_id): uuid.UUID(organization_id)},
        ),
    ):
        listed = {model["id"] for model in client.get(f"{API_ROOT}/models", headers=key).json()["data"]}
    assert any(model.endswith(MODEL) for model in listed)


def test_a_catalog_id_no_offering_may_serve_is_still_refused_by_the_filter(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    _, key = ready
    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200
    embedding = AsyncMock()
    with patch("gateway.api.routes.embeddings.aembedding", new=embedding):
        refused = client.post(f"{API_ROOT}/embeddings", json={"model": MODEL, "input": "hi"}, headers=key)
    assert refused.status_code == 403, refused.text
    assert refused.headers["Otari-Error-Code"] == "provider_filtered"
    embedding.assert_not_awaited()


def test_a_batch_accepted_before_a_block_can_still_be_read(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    workspace_id, _ = ready
    assert _ws_filters(client, workspace_id, blocked_providers=["alpha"]).status_code == 200
    batch = Batch(
        id="batch_1",
        completion_window="24h",
        created_at=1714502400,
        endpoint="/v1/chat/completions",
        input_file_id="file-1",
        object="batch",
        status="completed",
    )
    session = db_session_factory()
    try:
        owner = session.scalars(select(APIKey).where(APIKey.key_name == "app")).one()
        session.add(
            BatchRecord(
                id="batch_1",
                provider="alpha",
                user_id=owner.user_id,
                api_key_id=owner.id,
                workspace_id=uuid.UUID(workspace_id),
                model=MODEL,
            )
        )
        session.commit()
    finally:
        session.close()
    with patch("gateway.api.routes.batches.aretrieve_batch", new=AsyncMock(return_value=batch)) as retrieved:
        response = client.get(f"{API_ROOT}/batches/batch_1?provider=alpha", headers=MASTER)
    assert response.status_code == 200, response.text
    retrieved.assert_awaited_once()


def test_the_model_list_resolves_to_an_offering_the_filters_leave(
    client: TestClient, ready: tuple[str, dict[str, str]], signed_in: str
) -> None:
    assert _filters(client, MASTER, blocked_providers=["alpha"]).status_code == 200
    [by_key] = client.get(f"{API_ROOT}/catalog/models", headers=ready[1]).json()["models"]
    assert by_key["resolves_to"] == f"bravo:{MODEL}"
    [listed] = client.get(f"{API_ROOT}/catalog/models", params={"workspace_id": signed_in}).json()["models"]
    assert listed["resolves_to"] == f"bravo:{MODEL}"


def test_a_listed_model_opens_by_its_id_after_a_filter_changes_its_spelling(
    client: TestClient, signed_in: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    respelled = MODEL.replace("small-4", "small4")

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        model = Model(id=respelled, object="model", created=0, owned_by="mistralai")
        return ProviderDiscovery(provider=impl_name, models=[model])

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", _stub)
    assert client.post(f"{PROVIDERS_PATH}/bravo/models/refresh", headers=MASTER).status_code == 200
    rows = client.get(f"{PROVIDERS_PATH}/bravo/models", headers=MASTER).json()["data"]
    rates = {"input_price_per_million": 0.1, "output_price_per_million": 0.3}
    for row in rows:
        priced = client.patch(
            f"{PROVIDERS_PATH}/bravo/models/{row['id']}",
            json={**rates, "enabled": respelled in row.values()},
            headers=MASTER,
        )
        assert priced.status_code == 200, priced.text
    assert _filters(client, MASTER, allowed_providers=["bravo"], blocked_providers=[]).status_code == 200

    params = {"workspace_id": signed_in}
    listed = client.get(f"{API_ROOT}/catalog/models", params=params).json()["models"]

    assert [model["id"] for model in listed] == [MODEL]
    for model in listed:
        detail = client.get(f"{API_ROOT}/catalog/models/{model['id']}", params=params)
        assert detail.status_code == 200, detail.text
        assert {offering["provider"] for offering in detail.json()["offerings"]} == {"bravo"}


def test_a_filtered_out_model_is_not_found_unless_asked_for(client: TestClient, signed_in: str) -> None:
    assert _filters(client, MASTER, blocked_providers=list(HOSTS)).status_code == 200
    detail = client.get(f"{API_ROOT}/catalog/models/{MODEL}", params={"workspace_id": signed_in})
    assert detail.status_code == 404, detail.text


def test_a_save_answers_with_what_it_stored_when_the_refresh_fails(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, _ = ready

    async def _fails(uow: Any) -> None:
        async with uow:
            # Opens the transaction whose rollback expires the rows just saved.
            await uow._session.execute(select(1))  # noqa: SLF001
            raise RuntimeError("database unavailable")

    with patch("gateway.api.deps.refresh_workspace_hosted_access_cache", new=_fails):
        organization = _filters(client, MASTER, blocked_providers=["alpha"])
        workspace = _ws_filters(client, workspace_id, blocked_providers=["bravo"])

    assert organization.status_code == 200, organization.text
    assert organization.json()["blocked_providers"] == ["alpha"]
    assert workspace.status_code == 200, workspace.text
    assert workspace.json()["blocked_providers"] == ["bravo"]


def test_deleting_a_workspace_deletes_its_filters(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    other = client.post(f"{API_ROOT}/workspaces", json={"name": "Doomed"}, headers=MASTER)
    assert other.status_code == 201, other.text
    other_id = other.json()["id"]
    assert _ws_filters(client, other_id, blocked_providers=["alpha"]).status_code == 200

    deleted = client.delete(f"{API_ROOT}/workspaces/{other_id}", headers=MASTER)

    assert deleted.status_code in (200, 204), deleted.text
    session = db_session_factory()
    try:
        assert session.get(WorkspaceProviderFilters, uuid.UUID(other_id)) is None
    finally:
        session.close()


def test_admission_reads_a_committed_workspace_block_without_a_worker_snapshot(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    assert _ws_filters(client, workspace_id, blocked_providers=["alpha"]).status_code == 200
    with (
        patch("gateway.services.providers._workspace_hosted_access._org_filters", {}),
        patch("gateway.services.providers._workspace_hosted_access._workspace_filters", {}),
        patch("gateway.services.providers._workspace_hosted_access._workspace_orgs", {}),
    ):
        response, provider = _chat(client, key, model=f"alpha:{MODEL}")
    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "provider_filtered"
    provider.assert_not_awaited()


def test_a_model_the_two_levels_only_refuse_together_names_both(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    assert _filters(client, MASTER, blocked_providers=list(HOSTS[:3])).status_code == 200
    assert _ws_filters(client, workspace_id, blocked_providers=list(HOSTS[3:])).status_code == 200

    response, provider = _chat(client, key)

    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert "this organization and this workspace" in detail, detail
    assert not any(host in detail for host in HOSTS)
    provider.assert_not_awaited()


def test_a_routing_policy_skips_what_the_workspace_blocks(
    client: TestClient, ready: tuple[str, dict[str, str]]
) -> None:
    workspace_id, key = ready
    spec = {"select": [{"default": f"alpha:{MODEL}"}], "on_failure": [f"bravo:{MODEL}"]}
    created = client.post(f"{API_ROOT}/routing/policies", json={"name": "house", "spec": spec}, headers=MASTER)
    assert created.status_code in (200, 201), created.text
    assert _ws_filters(client, workspace_id, blocked_providers=["alpha"]).status_code == 200

    response, provider = _chat(client, key, model="house")

    assert response.status_code == 200, response.text
    assert _served_by(provider) == {"bravo"}

    assert _ws_filters(client, workspace_id, blocked_providers=["alpha", "bravo"]).status_code == 200
    refused, provider = _chat(client, key, model="house")
    assert refused.status_code == 403, refused.text
    assert refused.headers["Otari-Error-Code"] == "provider_filtered"
    provider.assert_not_awaited()


def test_an_organization_admin_edits_a_workspaces_filters_from_a_session(
    client: TestClient, ready: tuple[str, dict[str, str]], db_session_factory: Callable[[], Session]
) -> None:
    workspace_id, _ = ready
    _sign_in(client, db_session_factory, "boss", _organization_of(client), organization_role="admin")
    try:
        saved = client.put(_workspace_path(workspace_id), json={"blocked_providers": ["alpha"]})
    finally:
        client.cookies.clear()

    assert saved.status_code == 200, saved.text
    assert saved.json()["blocked_providers"] == ["alpha"]


@pytest.mark.parametrize(
    ("path", "upstream", "body"),
    [
        (
            "chat/completions",
            "chat.acompletion",
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE_URL}}]}]},
        ),
        (
            "messages",
            "messages.amessages",
            {
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": IMAGE_DATA},
                            }
                        ],
                    }
                ],
            },
        ),
        (
            "responses",
            "responses.aresponses",
            {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": IMAGE_URL}]}]},
        ),
    ],
)
def test_no_endpoint_sends_an_image_to_a_blocked_captioning_provider(
    client: TestClient,
    ready: tuple[str, dict[str, str]],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    upstream: str,
    body: dict[str, Any],
) -> None:
    monkeypatch.setattr(test_config, "vision_strategy", "describe")
    monkeypatch.setattr(test_config, "vision_describe_model", "openai:gpt-4o")
    monkeypatch.setattr(test_config, "providers", {"openai": {"api_key": "sk-test"}})
    monkeypatch.setattr(
        "gateway.api.routes._normalize.resolve_capabilities",
        lambda *_, **__: Capabilities(image=False, pdf=False, source="test"),
    )
    caption = AsyncMock(side_effect=RuntimeError("stubbed"))
    monkeypatch.setattr("gateway.services.vision.acompletion", caption)
    served = AsyncMock(side_effect=RuntimeError("stubbed"))
    monkeypatch.setattr(f"gateway.api.routes.{upstream}", served)

    def send() -> None:
        client.post(f"{API_ROOT}/{path}", json={"model": f"alpha:{MODEL}", **body}, headers=ready[1])

    assert _filters(client, MASTER, blocked_providers=["openai"]).status_code == 200
    send()
    caption.assert_not_awaited()
    served.assert_awaited()

    assert _filters(client, MASTER, blocked_providers=[]).status_code == 200
    send()
    caption.assert_awaited_once()
