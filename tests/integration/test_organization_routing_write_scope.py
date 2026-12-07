"""An organization admin edits their own routing entries, and nobody else's.

The View half of the Build pages landed in mozilla-ai/otari#867; this is the
Edit half the roles matrix asks for (otari-ai#1969). ``routing_policies`` and
``model_aliases`` both carry a non-nullable ``workspace_id`` already, so the
tenant-scoped writers here need no owner column: a workspace belongs to exactly
one organization, and that is the row's tenant.

Four refusals carry the whole surface, and each has a test that fails on its own
if the check is dropped: a member may not write at all, another tenant's
workspace is not found rather than forbidden, a write must name a workspace, and
a target the organization cannot already reach is refused. The last is the one
that makes opening these verbs safe: a policy decides which real model a name
resolves to, so an unconstrained write would be a way to name a model the tenant
holds no provider key for.

The control at the end is the same as the read suite's: the deployment-wide
routers must still refuse a tenant, or a change here would have reopened
otari-ai#1880.
"""

import asyncio
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.provider_keys import (
    OrgProviderKey,
)
from gateway.models.routing import RoutingPolicy
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.services import catalog as selectors
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.secret_box import encrypt_secret, generate_secret_key

from .conftest import shared_test_config
from .hosted_port_helpers import HostedModelProvider, bind_model_provider


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    """The shared configuration declaring no provider, so a bare selector reaches the organization's key."""
    return shared_test_config(postgres_url, {})


_POLICIES = f"{API_ROOT}/organizations/me/routing-policies"
_ALIASES = f"{API_ROOT}/organizations/me/aliases"

# Alpha holds an OpenAI key and Beta an Anthropic one, so each tenant has a
# target the other cannot reach: that asymmetry is what the target guard is
# tested against.
_ALPHA_TARGET = "openai:gpt-4o-mini"
_BETA_TARGET = "anthropic:claude-3-5-haiku-latest"


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real key, so the stored credentials below decrypt.

    The target guard asks what the organization can actually reach, and a row
    whose secret will not decrypt reaches nothing, so without this every write
    here is refused for the wrong reason.
    """
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@dataclass
class _World:
    alpha: uuid.UUID
    beta: uuid.UUID
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)


def _identity(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: str = "member",
    workspace_ids: tuple[uuid.UUID, ...] = (),
    is_superuser: bool = False,
) -> str:
    user = User(
        email=email,
        full_name=email.split("@")[0].title(),
        active_organization_id=organization_id,
        is_superuser=is_superuser,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    session.add(OrganizationMember(organization_id=organization_id, user_id=user.id, role=role, status="active"))
    for workspace_id in workspace_ids:
        session.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role="member", status="active"))
    token = f"otari-sess-{email}"
    session.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=user.id,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=12),
        )
    )
    session.commit()
    return token


@pytest.fixture
def world(client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]) -> _World:
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK
    session = db_session_factory()
    try:
        alpha = Organization(name="Alpha", slug="alpha")
        beta = Organization(name="Beta", slug="beta")
        session.add_all([alpha, beta])
        session.commit()
        session.refresh(alpha)
        session.refresh(beta)

        alpha_one = Workspace(name="Alpha one", organization_id=alpha.id)
        beta_one = Workspace(name="Beta one", organization_id=beta.id)
        session.add_all([alpha_one, beta_one])
        session.commit()
        session.refresh(alpha_one)
        session.refresh(beta_one)

        for organization_id, provider in ((alpha.id, "openai"), (beta.id, "anthropic")):
            session.add(
                OrgProviderKey(
                    organization_id=organization_id,
                    provider=provider,
                    name=f"{provider}-primary",
                    encrypted_api_key=encrypt_secret("sk-test-value"),
                    last4="1234",
                    is_org_default=True,
                )
            )
        session.commit()

        built = _World(alpha=alpha.id, beta=beta.id)
        built.workspaces = {"alpha_one": alpha_one.id, "beta_one": beta_one.id}
        built.sessions = {
            "alpha_admin": _identity(session, email="admin@alpha.test", organization_id=alpha.id, role="admin"),
            "alpha_member": _identity(
                session,
                email="member@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            "beta_owner": _identity(session, email="owner@beta.test", organization_id=beta.id, role="owner"),
            # A deployment operator on Alpha's roster. The deployment-wide writers
            # are open to the header master key, whose session acts in the default
            # organization, so Alpha's rows are seeded through this one.
            "alpha_operator": _identity(
                session, email="operator@alpha.test", organization_id=alpha.id, role="owner", is_superuser=True
            ),
        }
        return built
    finally:
        session.close()


def _post(client: TestClient, world: _World, who: str, path: str, body: dict[str, Any]) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.post(path, json=body)
    finally:
        client.cookies.clear()


def _get(client: TestClient, world: _World, who: str, path: str) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.get(path)
    finally:
        client.cookies.clear()


def _delete(client: TestClient, world: _World, who: str, path: str) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.delete(path)
    finally:
        client.cookies.clear()


def _policy_body(world: _World, *, name: str, target: str = _ALPHA_TARGET, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "spec": {"select": [{"default": target}]},
        "workspace_id": str(world.workspaces["alpha_one"]),
    }
    body.update(extra)
    return body


def _alias_body(world: _World, *, name: str, target: str = _ALPHA_TARGET) -> dict[str, Any]:
    return {"name": name, "target": target, "workspace_id": str(world.workspaces["alpha_one"])}


def test_an_admin_writes_a_policy_into_their_own_workspace(client: TestClient, world: _World) -> None:
    created = _post(client, world, "alpha_admin", _POLICIES, _policy_body(world, name="tenant-fast"))
    assert created.status_code == status.HTTP_200_OK, created.text
    assert created.json()["workspace_id"] == str(world.workspaces["alpha_one"])

    listed = _get(client, world, "alpha_admin", _POLICIES)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    assert "tenant-fast" in {row["name"] for row in listed.json()}


def test_a_member_may_read_but_not_write(client: TestClient, world: _World) -> None:
    """The matrix's whole distinction for these pages, in one test."""
    assert _get(client, world, "alpha_member", _POLICIES).status_code == status.HTTP_200_OK
    refused = _post(client, world, "alpha_member", _POLICIES, _policy_body(world, name="member-fast"))
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text


def test_another_tenants_workspace_is_not_found_rather_than_forbidden(client: TestClient, world: _World) -> None:
    """A bare workspace id says nothing about whose it is, so a 403 would be an oracle."""
    body = _policy_body(world, name="cross-tenant", target=_BETA_TARGET)
    body["workspace_id"] = str(world.workspaces["beta_one"])
    refused = _post(client, world, "alpha_admin", _POLICIES, body)
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text


def test_a_write_must_name_a_workspace(client: TestClient, world: _World) -> None:
    """No default-workspace fallback here: the deployment's default is not the tenant's."""
    body = _policy_body(world, name="unscoped")
    del body["workspace_id"]
    refused = _post(client, world, "alpha_admin", _POLICIES, body)
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


def test_a_user_scoped_write_is_refused(client: TestClient, world: _World) -> None:
    """``user_id`` is deployment-wide, so accepting one would make this a cross-tenant oracle."""
    refused = _post(client, world, "alpha_admin", _POLICIES, _policy_body(world, name="scoped", user_id="someone"))
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


def test_a_target_the_organization_cannot_reach_is_refused(client: TestClient, world: _World) -> None:
    """The escalation guard: a policy is a name for a model, so writing one must not widen access."""
    refused = _post(
        client,
        world,
        "alpha_admin",
        _POLICIES,
        _policy_body(world, name="borrowed", target=_BETA_TARGET),
    )
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert _BETA_TARGET in refused.json()["detail"]


def test_every_static_candidate_is_checked_not_only_the_default(client: TestClient, world: _World) -> None:
    """An on_failure entry dispatches too, so it is as much a target as the default."""
    body = _policy_body(world, name="fallback-borrowed")
    body["spec"] = {"select": [{"default": _ALPHA_TARGET}], "on_failure": [_BETA_TARGET]}
    refused = _post(client, world, "alpha_admin", _POLICIES, body)
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text


_ALPHA_CATALOG_ID = "acme/mini"
_BETA_CATALOG_ID = "acme/haiku"


@pytest.fixture
def _idle_index_refresher(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _idle(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr("gateway.main.run_selector_index_refresher", _idle)


@pytest.fixture
def catalog_ids(_idle_index_refresher: None, client: TestClient) -> Iterator[None]:
    """A selector index with one catalog ID on each tenant's provider, not rebuilt under the test."""
    rows = [
        selectors.OfferingRow(_ALPHA_TARGET, "openai", "openai", 1.0),
        selectors.OfferingRow(_BETA_TARGET, "anthropic", "anthropic", 1.0),
    ]
    identities = {
        _ALPHA_CATALOG_ID: (_ALPHA_CATALOG_ID, (_ALPHA_TARGET,)),
        _BETA_CATALOG_ID: (_BETA_CATALOG_ID, (_BETA_TARGET,)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    yield
    selectors.reset_selector_index()


def test_a_policy_may_name_a_catalog_id_the_organization_reaches(
    catalog_ids: None, client: TestClient, world: _World
) -> None:
    """A request accepts a catalog ID, so a policy does: it is held to the offering the ID resolves to."""
    created = _post(
        client, world, "alpha_admin", _POLICIES, _policy_body(world, name="by-id", target=_ALPHA_CATALOG_ID)
    )

    assert created.status_code == status.HTTP_200_OK, created.text
    assert created.json()["spec"]["select"] == [{"default": _ALPHA_CATALOG_ID}]


def test_a_catalog_id_does_not_widen_what_the_organization_reaches(
    catalog_ids: None, client: TestClient, world: _World
) -> None:
    refused = _post(
        client, world, "alpha_admin", _POLICIES, _policy_body(world, name="borrowed-id", target=_BETA_CATALOG_ID)
    )

    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert _BETA_CATALOG_ID in refused.json()["detail"]


def _slugged_key(db_session_factory: Callable[[], Session], organization_id: uuid.UUID, slug: str) -> None:
    session = db_session_factory()
    try:
        session.add(
            OrgProviderKey(
                organization_id=organization_id,
                provider="openai",
                name=slug,
                slug=slug,
                api_base="https://api.synthetic.new/openai/v1",
                encrypted_api_key=encrypt_secret(f"sk-{slug}"),
                last4="1234",
            )
        )
        session.commit()
    finally:
        session.close()


def test_a_fallback_may_name_the_organizations_keys_by_their_request_prefix(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    for slug in ("synth-a", "synth-b"):
        _slugged_key(db_session_factory, world.alpha, slug)
    body = _policy_body(world, name="synthetic")
    body["spec"] = {"select": [{"default": "synth-a:hf:zai-org/GLM-4.7"}], "on_failure": ["synth-b:hf:zai-org/GLM-4.7"]}

    created = _post(client, world, "alpha_admin", _POLICIES, body)

    assert created.status_code == status.HTTP_200_OK, created.text


def test_a_request_prefix_reaches_the_same_key_in_slash_form(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    _slugged_key(db_session_factory, world.alpha, "synth-a")

    created = _post(
        client,
        world,
        "alpha_admin",
        _POLICIES,
        _policy_body(world, name="slashed", target="synth-a/hf:zai-org/GLM-4.7"),
    )

    assert created.status_code == status.HTTP_200_OK, created.text


def test_an_alias_elsewhere_named_like_a_request_prefix_does_not_block_it(
    client: TestClient, master_key_header: dict[str, str], world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Alias names span every workspace, so another workspace's alias can share a key's prefix."""
    _slugged_key(db_session_factory, world.alpha, "synth-a")
    elsewhere = client.post(
        f"{API_ROOT}/aliases", json={"name": "synth-a", "target": _ALPHA_TARGET}, headers=master_key_header
    )
    assert elsewhere.status_code == status.HTTP_200_OK, elsewhere.text

    created = _post(
        client,
        world,
        "alpha_admin",
        _POLICIES,
        _policy_body(world, name="prefixed", target="synth-a:hf:zai-org/GLM-4.7"),
    )

    assert created.status_code == status.HTTP_200_OK, created.text


def test_another_organizations_request_prefix_is_not_a_target(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    _slugged_key(db_session_factory, world.beta, "beta-synth")

    refused = _post(
        client, world, "alpha_admin", _ALIASES, _alias_body(world, name="borrowed-prefix", target="beta-synth:glm")
    )

    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text


def test_an_admin_deletes_their_own_policy_and_a_member_cannot(client: TestClient, world: _World) -> None:
    assert _post(client, world, "alpha_admin", _POLICIES, _policy_body(world, name="doomed")).status_code == 200
    path = f"{_POLICIES}/doomed?workspace_id={world.workspaces['alpha_one']}"
    assert _delete(client, world, "alpha_member", path).status_code == status.HTTP_403_FORBIDDEN
    assert _delete(client, world, "alpha_admin", path).status_code == status.HTTP_204_NO_CONTENT
    assert "doomed" not in {row["name"] for row in _get(client, world, "alpha_admin", _POLICIES).json()}


def test_the_alias_sibling_follows_the_same_rules(client: TestClient, world: _World) -> None:
    """One surface, two tables: whatever the policy writer refuses, the alias writer refuses."""
    body = {
        "name": "tenant-alias",
        "target": _ALPHA_TARGET,
        "workspace_id": str(world.workspaces["alpha_one"]),
    }
    created = _post(client, world, "alpha_admin", _ALIASES, body)
    assert created.status_code == status.HTTP_200_OK, created.text
    assert "tenant-alias" in {row["name"] for row in _get(client, world, "alpha_admin", _ALIASES).json()}

    assert _post(client, world, "alpha_member", _ALIASES, body).status_code == status.HTTP_403_FORBIDDEN
    borrowed = _post(client, world, "alpha_admin", _ALIASES, {**body, "name": "borrowed", "target": _BETA_TARGET})
    assert borrowed.status_code == status.HTTP_400_BAD_REQUEST, borrowed.text

    path = f"{_ALIASES}/tenant-alias?workspace_id={world.workspaces['alpha_one']}"
    assert _delete(client, world, "alpha_admin", path).status_code == status.HTTP_204_NO_CONTENT


@pytest.mark.parametrize(
    ("path", "build_body"),
    [pytest.param(_POLICIES, _policy_body, id="policy"), pytest.param(_ALIASES, _alias_body, id="alias")],
)
@pytest.mark.parametrize(
    ("hosted", "expected"),
    [
        pytest.param(("mistral",), status.HTTP_200_OK, id="the-port-serves-the-target"),
        pytest.param((), status.HTTP_400_BAD_REQUEST, id="nothing-serves-the-target"),
    ],
)
def test_a_target_only_the_port_serves_is_writable(
    client: TestClient,
    world: _World,
    path: str,
    build_body: Callable[..., dict[str, Any]],
    hosted: tuple[str, ...],
    expected: int,
) -> None:
    """A write accepts exactly the targets the catalog lists, hosted ones included."""
    bind_model_provider(client, HostedModelProvider(*hosted))
    body = build_body(world, name="hosted-target", target="mistral:mistral-small-latest")
    written = _post(client, world, "alpha_admin", path, body)
    assert written.status_code == expected, written.text


def test_an_alias_list_shows_no_other_tenants_rows(client: TestClient, world: _World) -> None:
    body = {"name": "beta-alias", "target": _BETA_TARGET, "workspace_id": str(world.workspaces["beta_one"])}
    assert _post(client, world, "beta_owner", _ALIASES, body).status_code == status.HTTP_200_OK
    assert "beta-alias" not in {row["name"] for row in _get(client, world, "alpha_admin", _ALIASES).json()}


def test_both_lists_narrow_to_a_named_workspace(client: TestClient, world: _World) -> None:
    """The Routing page reads one workspace at a time (otari-ai#2087).

    Alpha's own workspace lists the rows; Beta's lists none, because the filter
    narrows the scope derived from the caller's memberships and never widens it.
    """
    policy = _policy_body(world, name="scoped-fast")
    alias = {"name": "scoped-alias", "target": _ALPHA_TARGET, "workspace_id": str(world.workspaces["alpha_one"])}
    assert _post(client, world, "alpha_admin", _POLICIES, policy).status_code == status.HTTP_200_OK
    assert _post(client, world, "alpha_admin", _ALIASES, alias).status_code == status.HTTP_200_OK

    for path, name in ((_POLICIES, "scoped-fast"), (_ALIASES, "scoped-alias")):
        own = _get(client, world, "alpha_admin", f"{path}?workspace_id={world.workspaces['alpha_one']}")
        assert own.status_code == status.HTTP_200_OK, own.text
        assert name in {row["name"] for row in own.json()}

        foreign = _get(client, world, "alpha_admin", f"{path}?workspace_id={world.workspaces['beta_one']}")
        assert foreign.status_code == status.HTTP_200_OK, foreign.text
        assert {row["name"] for row in foreign.json() if row["source"] == "stored"} == set()


_EXPLAIN = f"{_POLICIES}/explain"


def _explain_body(world: _World, workspace: str = "alpha_one", **body: Any) -> dict[str, Any]:
    return {"workspace_id": str(world.workspaces[workspace]), **body}


def test_a_member_explains_a_stored_policy_in_their_workspace(client: TestClient, world: _World) -> None:
    """Explain is a read, so whoever may list the workspace's policies may see what they compile to."""
    body = _policy_body(world, name="explained")
    body["spec"] = {"select": [{"default": _ALPHA_TARGET}], "on_failure": ["openai:gpt-4o"]}
    assert _post(client, world, "alpha_admin", _POLICIES, body).status_code == status.HTTP_200_OK

    explained = _post(client, world, "alpha_member", _EXPLAIN, _explain_body(world, name="explained"))
    assert explained.status_code == status.HTTP_200_OK, explained.text
    plan = explained.json()
    assert plan["name"] == "explained"
    assert [f"{row['instance']}:{row['model']}" for row in plan["candidates"]] == [_ALPHA_TARGET, "openai:gpt-4o"]


def test_a_draft_is_explained_without_being_saved(client: TestClient, world: _World) -> None:
    draft = {"select": [{"default": _ALPHA_TARGET}]}
    explained = _post(client, world, "alpha_admin", _EXPLAIN, _explain_body(world, name="unsaved", spec=draft))
    assert explained.status_code == status.HTTP_200_OK, explained.text
    assert explained.json()["candidates"][0]["model"] == "gpt-4o-mini"
    assert "unsaved" not in {row["name"] for row in _get(client, world, "alpha_admin", _POLICIES).json()}


def test_a_target_the_organization_cannot_reach_is_dropped_not_resolved(client: TestClient, world: _World) -> None:
    """Held to the organization's reach, so a draft cannot show where a model it lacks resolves.

    Dropped rather than refused, so a stored policy whose target the organization
    has since lost still explains, naming the target it can no longer use.
    """
    draft = {"select": [{"default": _ALPHA_TARGET}], "on_failure": [_BETA_TARGET]}
    explained = _post(client, world, "alpha_admin", _EXPLAIN, _explain_body(world, spec=draft))
    assert explained.status_code == status.HTTP_200_OK, explained.text
    plan = explained.json()
    assert [f"{row['instance']}:{row['model']}" for row in plan["candidates"]] == [_ALPHA_TARGET]
    assert [(row["selector"], row["reason"]) for row in plan["dropped"]] == [(_BETA_TARGET, "not_allowed")]


def test_allowed_models_narrows_the_organizations_reach_but_cannot_widen_it(client: TestClient, world: _World) -> None:
    draft = {"select": [{"default": _ALPHA_TARGET}], "on_failure": ["openai:gpt-4o", _BETA_TARGET]}
    explained = _post(
        client,
        world,
        "alpha_admin",
        _EXPLAIN,
        _explain_body(world, spec=draft, allowed_models=["openai:gpt-4o", "anthropic:*"]),
    )
    assert explained.status_code == status.HTTP_200_OK, explained.text
    plan = explained.json()
    assert [row["model"] for row in plan["candidates"]] == ["gpt-4o"]
    assert {row["selector"] for row in plan["dropped"]} == {_ALPHA_TARGET, _BETA_TARGET}


def test_explain_resolves_a_name_only_in_the_callers_workspace(client: TestClient, world: _World) -> None:
    """Another tenant's workspace is not found, and so is their policy's name from this one."""
    beta_policy = {
        "name": "beta-only",
        "spec": {"select": [{"default": _BETA_TARGET}]},
        "workspace_id": str(world.workspaces["beta_one"]),
    }
    assert _post(client, world, "beta_owner", _POLICIES, beta_policy).status_code == status.HTTP_200_OK

    foreign = _post(client, world, "alpha_admin", _EXPLAIN, _explain_body(world, "beta_one", name="beta-only"))
    assert foreign.status_code == status.HTTP_404_NOT_FOUND, foreign.text
    own = _post(client, world, "alpha_admin", _EXPLAIN, _explain_body(world, name="beta-only"))
    assert own.status_code == status.HTTP_404_NOT_FOUND, own.text


def test_explain_needs_a_workspace_and_refuses_a_user_scope(client: TestClient, world: _World) -> None:
    unscoped = _post(client, world, "alpha_admin", _EXPLAIN, {"spec": {"select": [{"default": _ALPHA_TARGET}]}})
    assert unscoped.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, unscoped.text
    scoped = _post(client, world, "alpha_admin", _EXPLAIN, _explain_body(world, name="x", user_id="someone"))
    assert scoped.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, scoped.text


def test_the_deployment_wide_writers_still_refuse_a_tenant(client: TestClient, world: _World) -> None:
    """The control: these routers exist so those gates do not have to loosen."""
    assert _post(
        client, world, "alpha_admin", f"{API_ROOT}/routing/policies", _policy_body(world, name="x")
    ).status_code == (status.HTTP_403_FORBIDDEN)
    assert (
        _post(
            client,
            world,
            "alpha_admin",
            f"{API_ROOT}/aliases",
            {"name": "x", "target": _ALPHA_TARGET},
        ).status_code
        == status.HTTP_403_FORBIDDEN
    )
    assert _post(
        client, world, "alpha_admin", f"{API_ROOT}/routing/policies/explain", _explain_body(world, name="x")
    ).status_code == (status.HTTP_403_FORBIDDEN)


def test_both_lists_are_bounded(client: TestClient, world: _World) -> None:
    """A tenant's routing configuration is a read with a server-enforced cap."""
    for name in ("bound-a", "bound-b", "bound-c"):
        assert _post(client, world, "alpha_admin", _POLICIES, _policy_body(world, name=name)).status_code == 200
        alias = {"name": f"{name}-alias", "target": _ALPHA_TARGET, "workspace_id": str(world.workspaces["alpha_one"])}
        assert _post(client, world, "alpha_admin", _ALIASES, alias).status_code == status.HTTP_200_OK

    for path in (_POLICIES, _ALIASES):
        bounded = _get(client, world, "alpha_admin", f"{path}?limit=2")
        assert bounded.status_code == status.HTTP_200_OK, bounded.text
        assert len(bounded.json()) == 2
        # The cap is a cap, not a page size the caller can lift.
        assert _get(client, world, "alpha_admin", f"{path}?limit=100000").status_code == (
            status.HTTP_422_UNPROCESSABLE_CONTENT
        )


def test_a_user_scoped_row_is_neither_listed_nor_destroyed_by_a_tenant_delete(
    client: TestClient, master_key_header: dict[str, str], world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A tenant may not address a user-scoped row, so it may not be shown one either.

    The write refuses ``user_id`` because it is a deployment-wide identifier, and
    the read has to agree: while these rows were listed, an admin got an Edit and
    a Delete on one, and the delete carried no user scope, so it matched
    ``user_id IS NULL`` and destroyed the *workspace-wide* row of that name while
    answering 204. Both rows sort adjacent under the page's own ordering, so
    nothing about the result looked wrong.
    """
    operator_workspace = str(world.workspaces["alpha_one"])
    for user_id in (None, "scoped-user"):
        stored = _operator_writes_row(
            client,
            master_key_header,
            world,
            path=f"{API_ROOT}/routing/policies",
            body={
                "name": "shared",
                "spec": {"select": [{"default": _ALPHA_TARGET}]},
                "workspace_id": operator_workspace,
                **({"user_id": user_id} if user_id is not None else {}),
            },
        )
        assert stored.status_code == status.HTTP_200_OK, stored.text

    listed = _get(client, world, "alpha_admin", _POLICIES).json()
    scopes = {(row["name"], row["user_id"]) for row in listed if row["source"] == "stored"}
    assert ("shared", None) in scopes
    assert ("shared", "scoped-user") not in scopes, "a user-scoped row is not the tenant's to see"

    deleted = _delete(client, world, "alpha_admin", f"{_POLICIES}/shared?workspace_id={operator_workspace}")
    assert deleted.status_code == status.HTTP_204_NO_CONTENT, deleted.text

    # The workspace-wide row is the one the tenant addressed and the one that
    # went; the user-scoped row it never saw is still there. Read from the table,
    # because the master key's own list is the default organization's.
    with db_session_factory() as session:
        survivors = {
            (row.name, row.user_id)
            for row in session.scalars(
                select(RoutingPolicy).where(RoutingPolicy.workspace_id == world.workspaces["alpha_one"])
            )
        }
    assert ("shared", "scoped-user") in survivors
    assert ("shared", None) not in survivors


def test_the_alias_list_omits_user_scoped_rows_too(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """The sibling half of the rule above, over ``model_aliases``."""
    operator_workspace = str(world.workspaces["alpha_one"])
    for user_id in (None, "alias-user"):
        stored = _operator_writes_row(
            client,
            master_key_header,
            world,
            path=f"{API_ROOT}/aliases",
            body={
                "name": "shared-alias",
                "target": _ALPHA_TARGET,
                "workspace_id": operator_workspace,
                **({"user_id": user_id} if user_id is not None else {}),
            },
        )
        assert stored.status_code == status.HTTP_200_OK, stored.text

    scopes = {
        (row["name"], row["user_id"])
        for row in _get(client, world, "alpha_admin", _ALIASES).json()
        if row["source"] == "stored"
    }
    assert ("shared-alias", None) in scopes
    assert ("shared-alias", "alias-user") not in scopes


def _operator_writes_row(
    client: TestClient,
    master_key_header: dict[str, str],
    world: _World,
    *,
    path: str,
    body: dict[str, Any],
) -> Any:
    """Seed a routing row as a deployment operator whose session acts in Alpha.

    The deployment-wide writers are open to the header master key, whose session
    acts in the default organization. Alpha's rows are written here by an
    operator on Alpha's roster instead, so the seeding step does not depend on
    which organization that key points at. It is a seeding step and not an answer
    under test: the unknowns it leaves are what each test narrows.
    """
    users = {body["user_id"]} if "user_id" in body else set()
    for user_id in sorted(users):
        created = client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=master_key_header)
        assert created.status_code == status.HTTP_200_OK, created.text
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_operator"])
    try:
        return client.post(path, json=body)
    finally:
        client.cookies.clear()


def _operator_writes_row(
    client: TestClient,
    master_key_header: dict[str, str],
    world: _World,
    *,
    path: str,
    body: dict[str, Any],
) -> Any:
    """Seed a routing row as a deployment operator whose session acts in Alpha.

    The deployment-wide writers are open to the header master key, whose session
    acts in the default organization. Alpha's rows are written here by an
    operator on Alpha's roster instead, so the seeding step does not depend on
    which organization that key points at. It is a seeding step and not an answer
    under test: the unknowns it leaves are what each test narrows.
    """
    users = {body["user_id"]} if "user_id" in body else set()
    for user_id in sorted(users):
        created = client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=master_key_header)
        assert created.status_code == status.HTTP_200_OK, created.text
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_operator"])
    try:
        return client.post(path, json=body)
    finally:
        client.cookies.clear()
