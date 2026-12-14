"""The catalog a caller is shown leaves out what their workspace reserves for a policy.

The stored restrictions are a stand-in here (``_Restrictions``), so the cases are
about which entries each read advertises and to whom: the flat listing, the
single lookup and the grouped catalog show a workspace's caller only what a
request of theirs can reach, while the selector index and a deployment
operator's view keep every offering.
"""

import uuid
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from sqlmodel import select

from gateway.api.routes import _catalog_access
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.routing import PolicySpec
from gateway.models.tenancy import DashboardSession, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.services import model_catalog_service as mcs
from gateway.services.catalog import current_selector_index
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.types.models_dev import parse_catalog

from .conftest import build_test_client

_NEBIUS_GLM = "nebius:zai-org/GLM-5.3"
_FIREWORKS_GLM = "fireworks:accounts/fireworks/models/glm-5p3"
_NEBIUS_KIMI = "nebius:moonshotai/Kimi-K2.6"
_LUNA = "openai:gpt-4o"
_QWEN = "anthropic:claude-3-5-haiku-latest"
_SONNET = "anthropic:claude-3-5-sonnet-latest"
_OPEN = "openai:gpt-4o-mini"
_ALIASED_OPEN = "openai:gpt-4.1"

_MODELS_DEV: dict[str, Any] = {
    "nebius": {
        "id": "nebius",
        "name": "Nebius",
        "models": {
            "zai-org/GLM-5.3": {
                "id": "zai-org/GLM-5.3",
                "name": "GLM-5.3",
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": 200000, "output": 128000},
            },
            "moonshotai/Kimi-K2.6": {
                "id": "moonshotai/Kimi-K2.6",
                "name": "Kimi K2.6",
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": 262144, "output": 32768},
            },
        },
    },
    "fireworks-ai": {
        "id": "fireworks-ai",
        "name": "Fireworks",
        "models": {
            "accounts/fireworks/models/glm-5p3": {
                "id": "accounts/fireworks/models/glm-5p3",
                "name": "GLM 5.3",
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": 131072, "output": 16384},
            },
        },
    },
}


class _Restrictions:
    """The stand-in for ``PolicyModelAccessService``: reserved selectors and the policies granted each."""

    def __init__(self) -> None:
        self.grants: dict[str, set[str]] = {}
        self.loaded: list[uuid.UUID] = []
        self.fail = False

    def service(self) -> object:
        restrictions = self

        class _Grants:
            @property
            def has_rules(self) -> bool:
                return bool(restrictions.grants)

            def allows(
                self, selector: str, *, policy_name: str | None = None, policy_spec: PolicySpec | None = None
            ) -> bool:
                if selector not in restrictions.grants:
                    return True
                return (
                    policy_name is not None and policy_spec is not None and policy_name in restrictions.grants[selector]
                )

        class _Service:
            async def load(self, workspace_id: uuid.UUID) -> _Grants:
                if restrictions.fail:
                    raise RuntimeError("the restrictions could not be read")
                restrictions.loaded.append(workspace_id)
                return _Grants()

        return lambda *_args: _Service()


@pytest.fixture
def restrictions(monkeypatch: pytest.MonkeyPatch) -> _Restrictions:
    stand_in = _Restrictions()
    monkeypatch.setattr(_catalog_access, "get_policy_model_access_service", stand_in.service())
    return stand_in


@pytest.fixture
def catalog_client(postgres_url: str, clean_database: None) -> Generator[TestClient]:
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={name: {"api_key": "sk-fake"} for name in ("openai", "anthropic", "nebius", "fireworks")},
    )
    mcs.clear_catalog_cache()
    try:
        yield from build_test_client(config)
    finally:
        mcs.clear_catalog_cache()


@pytest.fixture
def master() -> dict[str, str]:
    return {"Authorization": "Bearer test-master-key"}


def _post(client: TestClient, header: dict[str, str], path: str, body: dict[str, Any]) -> None:
    response = client.post(f"{API_ROOT}{path}", json=body, headers=header)
    assert response.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, response.text


def _policy(client: TestClient, header: dict[str, str], name: str, default: str, *on_failure: str) -> None:
    spec: dict[str, Any] = {"select": [{"default": default}]}
    if on_failure:
        spec["on_failure"] = list(on_failure)
    _post(client, header, "/routing/policies", {"name": name, "spec": spec})


@pytest.fixture
def world(catalog_client: TestClient, master: dict[str, str]) -> TestClient:
    """Eight priced offerings, two stored policies, a policy nobody was granted, and two aliases."""
    for key, rate in (
        (_LUNA, 2.0),
        (_QWEN, 1.0),
        (_SONNET, 1.5),
        (_OPEN, 0.1),
        (_ALIASED_OPEN, 0.2),
        (_NEBIUS_GLM, 0.5),
        (_FIREWORKS_GLM, 0.7),
        (_NEBIUS_KIMI, 0.6),
    ):
        _post(
            catalog_client,
            master,
            "/pricing",
            {"model_key": key, "input_price_per_million": rate, "output_price_per_million": rate * 4},
        )
    _policy(catalog_client, master, "build", _LUNA, _QWEN)
    _policy(catalog_client, master, "lonely", _QWEN)
    _policy(catalog_client, master, "plain", _OPEN)
    _post(catalog_client, master, "/aliases", {"name": "shortcut", "target": _SONNET})
    _post(catalog_client, master, "/aliases", {"name": "open", "target": _ALIASED_OPEN})
    return catalog_client


def _get(client: TestClient, path: str, expected: int = status.HTTP_200_OK, **kwargs: Any) -> Any:
    with patch.object(mcs, "_fallback", return_value=parse_catalog(_MODELS_DEV)):
        response = client.get(f"{API_ROOT}{path}", **kwargs)
    assert response.status_code == expected, response.text
    return response.json()


def _flat_ids(client: TestClient, header: dict[str, str] | None = None, query: str = "") -> set[str]:
    return {model["id"] for model in _get(client, f"/models{query}", headers=header)["data"]}


def _reserve(restrictions: _Restrictions) -> None:
    """Reserve the two large offerings for ``build``, and the Nebius GLM offering for nobody."""
    restrictions.grants = {_LUNA: {"build"}, _QWEN: {"build"}, _SONNET: set(), _NEBIUS_GLM: set()}


def test_the_flat_listing_offers_a_workspaces_caller_what_a_request_of_theirs_reaches(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    unrestricted = _flat_ids(world, master)
    assert {"openai/gpt-4o", "anthropic/claude-3-5-haiku-latest", "shortcut", "lonely", "build"} <= unrestricted
    assert "z-ai/glm-5.3" in unrestricted
    _reserve(restrictions)

    shown = _flat_ids(world, master)

    # The policy that holds a grant stays, with what is open and the alias to what is open.
    assert {"build", "plain", "open", "openai/gpt-4o-mini"} <= shown
    # What is reserved is no entry, and neither is a policy or alias that reaches nothing else.
    assert shown.isdisjoint({"openai/gpt-4o", "anthropic/claude-3-5-haiku-latest", "shortcut", "lonely"})
    assert shown == unrestricted - {"openai/gpt-4o", "anthropic/claude-3-5-haiku-latest", "shortcut", "lonely"}
    # A model one of whose offerings is reserved keeps its catalog id while another stays callable.
    assert "z-ai/glm-5.3" in shown


def test_a_key_is_answered_from_its_own_workspace_as_the_master_key_is_from_the_default_one(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions, db_session_factory: Callable[[], Session]
) -> None:
    _reserve(restrictions)
    key = world.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master).json()
    header = {"Authorization": f"Bearer {key['key']}"}

    _flat_ids(world, header)
    _flat_ids(world, master)

    with db_session_factory() as session:
        own = session.execute(select(Workspace.id)).scalars().first()
    assert restrictions.loaded == [own, own]


def test_the_provider_filter_and_the_single_lookup_agree_with_the_listing(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    _reserve(restrictions)

    assert _flat_ids(world, master, "?provider=openai") == {"openai/gpt-4o-mini"}
    assert _get(world, "/models/build", headers=master)["id"] == "build"
    assert _get(world, f"/models/{_OPEN}", headers=master)["id"]
    # Every way to name a reserved offering is as missing as one behind an allow-list.
    for name in (_LUNA, "openai/gpt-4o", "shortcut", "lonely"):
        _get(world, f"/models/{name}", status.HTTP_404_NOT_FOUND, headers=master)


def test_a_failed_read_of_the_restrictions_is_an_error_and_not_an_empty_set(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    restrictions.fail = True

    with pytest.raises(RuntimeError, match="could not be read"):
        _get(world, "/models", headers=master)
    with pytest.raises(RuntimeError, match="could not be read"):
        _get(world, "/catalog/models", headers=master)


def test_the_grouped_catalog_keeps_a_model_while_one_of_its_offerings_is_callable(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    _reserve(restrictions)

    models = {model["id"]: model for model in _get(world, "/catalog/models", headers=master)["models"]}

    glm = models["z-ai/glm-5.3"]
    assert glm["selectors"] == [_FIREWORKS_GLM]
    assert glm["offering_count"] == 1
    assert glm["providers"] == ["fireworks"]
    # Its automatic selection is the offering that stays callable.
    assert glm["resolves_to"] in {None, _FIREWORKS_GLM}
    assert "openai/gpt-4o" not in models
    detail = _get(world, "/catalog/models/z-ai/glm-5.3", headers=master)
    assert [offering["selector"] for offering in detail["offerings"]] == [_FIREWORKS_GLM]


def test_the_flat_row_of_a_catalog_id_describes_the_offering_that_stays(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    before = {model["id"]: model for model in _get(world, "/models", headers=master)["data"]}["z-ai/glm-5.3"]
    _reserve(restrictions)

    after = {model["id"]: model for model in _get(world, "/models", headers=master)["data"]}["z-ai/glm-5.3"]

    assert before["context_window"] == 200000
    assert after["context_window"] == 131072


def test_a_model_and_a_provider_with_no_callable_offering_are_missing_from_the_grouped_catalog(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    restrictions.grants = {_NEBIUS_GLM: set(), _NEBIUS_KIMI: set()}

    assert "moonshotai/kimi-k2.6" not in {m["id"] for m in _get(world, "/catalog/models", headers=master)["models"]}
    _get(world, "/catalog/models/moonshotai/kimi-k2.6", status.HTTP_404_NOT_FOUND, headers=master)
    providers = {p["name"] for p in _get(world, "/catalog/providers", headers=master)["providers"]}
    assert "nebius" not in providers
    _get(world, "/catalog/providers/nebius", status.HTTP_404_NOT_FOUND, headers=master)


def test_the_selector_index_keeps_every_offering(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    _reserve(restrictions)
    _flat_ids(world, master)

    refreshed = world.post(f"{API_ROOT}/catalog/selectors/refresh", headers=master).json()

    assert refreshed["offerings"] == 8
    assert {_LUNA, _QWEN, _NEBIUS_GLM} <= set(current_selector_index().full)


def _session(
    db_session_factory: Callable[[], Session], email: str, *, operator: bool = False, role: str = "owner"
) -> str:
    """A dashboard session in the default organization and workspace, as an operator or a member of that role."""
    with db_session_factory() as session:
        workspace = session.execute(select(Workspace)).scalars().first()
        assert workspace is not None
        user = User(
            email=email,
            full_name="Caller",
            is_superuser=operator,
            active_organization_id=workspace.organization_id,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(
            OrganizationMember(organization_id=workspace.organization_id, user_id=user.id, role=role, status="active")
        )
        if role == "member":
            session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="member", status="active"))
        token = f"otari-sess-{email}"
        session.add(
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
    return token


def _operator(db_session_factory: Callable[[], Session]) -> str:
    return _session(db_session_factory, "operator@example.test", operator=True)


def test_a_workspace_session_resolves_its_own_policy_shadow(
    world: TestClient,
    master: dict[str, str],
    restrictions: _Restrictions,
    db_session_factory: Callable[[], Session],
) -> None:
    _reserve(restrictions)
    email = "shadow@example.test"
    token = _session(db_session_factory, email, role="member")
    with db_session_factory() as session:
        workspace_id = session.execute(select(Workspace.id)).scalars().first()
        user_id = str(session.execute(select(User.id).where(User.email == email)).scalar_one())
    _post(world, master, "/users", {"user_id": user_id})

    world.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        assert "build" in _flat_ids(world, query=f"?workspace_id={workspace_id}")
        _post(
            world,
            master,
            "/routing/policies",
            {"name": "build", "user_id": user_id, "spec": {"select": [{"default": _LUNA}]}},
        )
        assert "build" not in _flat_ids(world, query=f"?workspace_id={workspace_id}")
    finally:
        world.cookies.clear()


def test_an_operator_inspects_every_offering_until_they_name_a_workspace(
    world: TestClient,
    master: dict[str, str],
    restrictions: _Restrictions,
    db_session_factory: Callable[[], Session],
) -> None:
    _reserve(restrictions)
    token = _operator(db_session_factory)
    with db_session_factory() as session:
        workspace_id = session.execute(select(Workspace.id)).scalars().first()
    world.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        inspected = _flat_ids(world)
        grouped_inspected = {m["id"] for m in _get(world, "/catalog/models")["models"]}
        named = _flat_ids(world, query=f"?workspace_id={workspace_id}")
        grouped_named = {m["id"] for m in _get(world, f"/catalog/models?workspace_id={workspace_id}")["models"]}
    finally:
        world.cookies.clear()

    assert {"openai/gpt-4o", "anthropic/claude-3-5-haiku-latest", "shortcut", "lonely"} <= inspected
    assert "openai/gpt-4o" in grouped_inspected
    # The same operator, calling as a workspace, is shown what a request there can reach.
    assert named.isdisjoint({"openai/gpt-4o", "anthropic/claude-3-5-haiku-latest", "shortcut", "lonely"})
    assert "build" in named
    assert "openai/gpt-4o" not in grouped_named
    assert restrictions.loaded == [workspace_id, workspace_id]


@pytest.mark.parametrize("workspace_member", [True, False])
def test_an_unscoped_member_reads_default_rules_only_with_workspace_access(
    world: TestClient,
    restrictions: _Restrictions,
    db_session_factory: Callable[[], Session],
    workspace_member: bool,
) -> None:
    _reserve(restrictions)
    with db_session_factory() as session:
        default = session.execute(select(Workspace)).scalars().first()
        assert default is not None
        user = User(email="member@example.test", full_name="Member", active_organization_id=default.organization_id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(
            OrganizationMember(organization_id=default.organization_id, user_id=user.id, role="member", status="active")
        )
        if workspace_member:
            session.add(WorkspaceMember(workspace_id=default.id, user_id=user.id, role="member", status="active"))
        token = "otari-sess-member"
        session.add(
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
        default_id = default.id
    world.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        _flat_ids(world)
    finally:
        world.cookies.clear()

    assert restrictions.loaded == ([default_id] if workspace_member else [])


def test_a_visitor_to_the_public_catalog_is_not_narrowed_and_reads_no_restrictions(
    postgres_url: str, clean_database: None, restrictions: _Restrictions
) -> None:
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        public_catalog=True,
        providers={"openai": {"api_key": "sk-fake"}},
    )
    _reserve(restrictions)
    mcs.clear_catalog_cache()
    try:
        for client in build_test_client(config):
            _post(
                client,
                {"Authorization": "Bearer test-master-key"},
                "/pricing",
                {"model_key": _LUNA, "input_price_per_million": 2.0, "output_price_per_million": 8.0},
            )
            visitor = _get(client, "/catalog/models")
            assert "openai/gpt-4o" in {m["id"] for m in visitor["models"]}
            assert restrictions.loaded == []
    finally:
        mcs.clear_catalog_cache()


def _grouped_ids(client: TestClient, query: str, **kwargs: Any) -> set[str]:
    return {model["id"] for model in _get(client, f"/catalog/models{query}", **kwargs)["models"]}


def test_a_manager_can_list_the_reserved_offerings_to_pick_a_candidate(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions, db_session_factory: Callable[[], Session]
) -> None:
    _reserve(restrictions)
    with db_session_factory() as session:
        workspace_id = session.execute(select(Workspace.id)).scalars().first()
    owner = _session(db_session_factory, "owner@example.test", role="owner")
    query = f"?workspace_id={workspace_id}&include_policy_only=true"

    assert "openai/gpt-4o" not in _grouped_ids(world, f"?workspace_id={workspace_id}", headers=master)
    # The master key, which calls as the default workspace, and an owner who names the workspace.
    assert "openai/gpt-4o" in _grouped_ids(world, query, headers=master)
    world.cookies.set(SESSION_COOKIE_NAME, owner)
    try:
        assert "openai/gpt-4o" in _grouped_ids(world, query)
        detail = _get(world, f"/catalog/models/z-ai/glm-5.3?workspace_id={workspace_id}&include_policy_only=true")
        assert {o["selector"] for o in detail["offerings"]} == {_NEBIUS_GLM, _FIREWORKS_GLM}
        providers = _get(world, f"/catalog/providers?workspace_id={workspace_id}&include_policy_only=true")
        assert "nebius" in {p["name"] for p in providers["providers"]}
        # The callable catalog is still the default of the same caller.
        assert "openai/gpt-4o" not in _grouped_ids(world, f"?workspace_id={workspace_id}")
    finally:
        world.cookies.clear()


def test_the_flat_listing_has_no_management_view(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions
) -> None:
    _reserve(restrictions)

    assert "openai/gpt-4o" not in _flat_ids(world, master, "?include_policy_only=true")


def test_a_caller_that_does_not_manage_the_workspace_is_refused_the_management_view(
    world: TestClient, master: dict[str, str], restrictions: _Restrictions, db_session_factory: Callable[[], Session]
) -> None:
    _reserve(restrictions)
    with db_session_factory() as session:
        workspace_id = session.execute(select(Workspace.id)).scalars().first()
    member = _session(db_session_factory, "member@example.test", role="member")
    key = world.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master).json()
    query = f"?workspace_id={workspace_id}&include_policy_only=true"

    _get(world, f"/catalog/models{query}", status.HTTP_403_FORBIDDEN, headers={"Authorization": f"Bearer {key['key']}"})
    world.cookies.set(SESSION_COOKIE_NAME, member)
    try:
        _get(world, f"/catalog/models{query}", status.HTTP_403_FORBIDDEN)
        _get(world, "/catalog/models?include_policy_only=true", status.HTTP_403_FORBIDDEN)
        # The callable catalog stays theirs to read.
        assert "openai/gpt-4o" not in _grouped_ids(world, f"?workspace_id={workspace_id}")
    finally:
        world.cookies.clear()
