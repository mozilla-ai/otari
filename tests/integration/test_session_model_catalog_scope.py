"""``GET /api/v1/models`` shows a tenant only the providers their organization reaches.

The roles matrix wants a member's model list narrowed to the providers they have
access to. The narrowing reuses the allow-list machinery an API key already goes
through (``services/model_access``), so the assertions here are about *which*
allow-list a caller is answered by rather than about a second matcher:

* a header master key is the deployment credential and is unrestricted;
* a session that operates the deployment is unrestricted;
* any other session is answered by its membership, which is every
  ``config.providers`` instance (deployment-wide, so every tenant reaches them)
  plus the organization's own BYO providers, plus the hosted providers the
  port serves where a workspace has no key.

The test deployment configures no ``providers:`` block, so every entry a caller
is shown here comes from a BYO key. A deployment with config-file providers gives
every tenant those on top.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.pricing import ModelPricing
from gateway.models.provider_keys import (
    OrgProviderKey,
    OrgProviderKeyModel,
    WorkspaceProviderKeyOverride,
    WorkspaceProviderModelRestriction,
)
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.services import merged_catalog_service
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.providers import _workspace_hosted_access as workspace_hosted_access
from gateway.services.providers._workspace_hosted_access import WorkspaceHostedRule
from gateway.services.secret_box import encrypt_secret, generate_secret_key

from .conftest import shared_test_config
from .hosted_port_helpers import HostedModelProvider, bind_model_provider


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    """The shared configuration declaring no provider, so a bare selector reaches the organization's key."""
    return shared_test_config(postgres_url, {})


# Priced but undiscovered models: phase 2 of the listing publishes them, so the
# catalog is deterministic without dialing a provider.
_OPENAI_MODEL = "openai:gpt-4o-mini"
_OPENAI_OTHER = "openai:gpt-4o"
_ANTHROPIC_MODEL = "anthropic:claude-3-5-haiku-latest"
_MISTRAL_MODEL = "mistral:mistral-small-latest"
_ALL_MODELS = (_OPENAI_MODEL, _OPENAI_OTHER, _ANTHROPIC_MODEL, _MISTRAL_MODEL)
_LISTED_AS = {
    _OPENAI_MODEL: "openai/gpt-4o-mini",
    _OPENAI_OTHER: "openai/gpt-4o",
    _ANTHROPIC_MODEL: "anthropic/claude-3-5-haiku-latest",
    _MISTRAL_MODEL: "mistralai/mistral-small-latest",
    "openai:gpt-5-adopted": "openai/gpt-5-adopted",
    "mistral:open-mistral-free": "open-mistral-free",
    "mistral:open-mistral-defaulted": "open-mistral-defaulted",
}
"""The catalog id ``GET /api/v1/models`` lists each selector under. Every model here has one offering."""


def _ids(*selectors: str) -> set[str]:
    return {_LISTED_AS[selector] for selector in selectors}


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real key, so a stored credential decrypts as it would in production.

    Without it every BYO row is unusable and the catalog withholds its provider,
    which is correct behavior (see the undecryptable-key test below) and would
    make every other case here vacuous.
    """
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@dataclass
class _World:
    alpha: uuid.UUID
    beta: uuid.UUID
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    keys: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)


def _identity(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: str = "member",
    is_superuser: bool = False,
    workspace_ids: tuple[uuid.UUID, ...] = (),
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


def _unmembered_identity(session: Session, *, email: str, organization_id: uuid.UUID) -> str:
    """A signed-in identity pointed at a real organization it holds no membership in.

    ``users.active_organization_id`` is a foreign key, so a pointer at nothing is
    not a state the database can hold; a pointer with no membership behind it is,
    and it is the one the scope resolver refuses.
    """
    user = User(email=email, full_name="Orphan", active_organization_id=organization_id)
    session.add(user)
    session.commit()
    session.refresh(user)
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


def _byo_key(
    session: Session,
    *,
    organization_id: uuid.UUID,
    provider: str,
    encrypted_api_key: str | None = None,
) -> uuid.UUID:
    key = OrgProviderKey(
        organization_id=organization_id,
        provider=provider,
        name=f"{provider}-primary",
        encrypted_api_key=encrypted_api_key or encrypt_secret("sk-test-value"),
        last4="1234",
        is_org_default=True,
    )
    session.add(key)
    session.commit()
    session.refresh(key)
    return key.id


@pytest.fixture
def world(client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]) -> _World:
    """Two tenants with different BYO providers, and a priced catalog spanning three."""
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK
    for model_key in _ALL_MODELS:
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model_key, "input_price_per_million": 1.0, "output_price_per_million": 2.0},
            headers=master_key_header,
        )
        assert priced.status_code == status.HTTP_200_OK, priced.text

    session = db_session_factory()
    try:
        alpha = Organization(name="Alpha", slug="alpha")
        beta = Organization(name="Beta", slug="beta")
        session.add_all([alpha, beta])
        session.commit()
        session.refresh(alpha)
        session.refresh(beta)

        alpha_one = Workspace(name="Alpha one", organization_id=alpha.id)
        alpha_two = Workspace(name="Alpha two", organization_id=alpha.id)
        beta_one = Workspace(name="Beta one", organization_id=beta.id)
        session.add_all([alpha_one, alpha_two, beta_one])
        session.commit()
        for workspace in (alpha_one, alpha_two, beta_one):
            session.refresh(workspace)

        built = _World(alpha=alpha.id, beta=beta.id)
        built.workspaces = {"alpha_one": alpha_one.id, "alpha_two": alpha_two.id, "beta_one": beta_one.id}
        built.keys = {
            "alpha_openai": _byo_key(session, organization_id=alpha.id, provider="openai"),
            "beta_anthropic": _byo_key(session, organization_id=beta.id, provider="anthropic"),
        }
        built.sessions = {
            "alpha_owner": _identity(session, email="owner@alpha.test", organization_id=alpha.id, role="owner"),
            "alpha_member": _identity(
                session,
                email="member@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            "alpha_newcomer": _identity(session, email="new@alpha.test", organization_id=alpha.id),
            "beta_member": _identity(
                session,
                email="member@beta.test",
                organization_id=beta.id,
                workspace_ids=(beta_one.id,),
            ),
            "orphan": _unmembered_identity(session, email="orphan@nowhere.test", organization_id=beta.id),
            "superuser": _identity(
                session,
                email="root@alpha.test",
                organization_id=alpha.id,
                role="owner",
                is_superuser=True,
            ),
            # An operator whose own organization holds no openai key, so the
            # deployment's advertised models are all that says which openai models exist.
            "beta_root": _identity(
                session,
                email="root@beta.test",
                organization_id=beta.id,
                role="owner",
                is_superuser=True,
            ),
        }
        return built
    finally:
        session.close()


def _listing_as(client: TestClient, world: _World, who: str) -> dict[str, dict[str, Any]]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.get(f"{API_ROOT}/models")
        assert response.status_code == status.HTTP_200_OK, response.text
        return {model["id"]: model for model in response.json()["data"]}
    finally:
        client.cookies.clear()


def _catalog_as(client: TestClient, world: _World, who: str) -> set[str]:
    return set(_listing_as(client, world, who))


def _api_key_header(client: TestClient, world: _World, who: str = "alpha_owner") -> dict[str, str]:
    """A key minted by ``who`` into Alpha's first workspace, so its organization is Alpha."""
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        minted = client.post(
            f"{API_ROOT}/organizations/me/keys",
            json={"key_name": "catalog", "workspace_id": str(world.workspaces["alpha_one"])},
        )
    finally:
        client.cookies.clear()
    assert minted.status_code == status.HTTP_200_OK, minted.text
    return {API_KEY_HEADER: f"Bearer {minted.json()['key']}"}


def _listing_with_key(client: TestClient, headers: dict[str, str]) -> dict[str, dict[str, Any]]:
    response = client.get(f"{API_ROOT}/models", headers=headers)
    assert response.status_code == status.HTTP_200_OK, response.text
    return {model["id"]: model for model in response.json()["data"]}


def test_the_master_key_still_sees_every_priced_model(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """The control: the deployment credential is not narrowed by anyone's membership."""
    response = client.get(f"{API_ROOT}/models", headers=master_key_header)
    assert response.status_code == status.HTTP_200_OK, response.text
    assert {model["id"] for model in response.json()["data"]} == _ids(*_ALL_MODELS)


def test_a_member_sees_only_their_organizations_providers(client: TestClient, world: _World) -> None:
    listed = _catalog_as(client, world, "alpha_member")
    assert listed == _ids(_OPENAI_MODEL, _OPENAI_OTHER)
    assert _ANTHROPIC_MODEL not in listed
    assert _MISTRAL_MODEL not in listed


def test_two_tenants_are_shown_disjoint_catalogs(client: TestClient, world: _World) -> None:
    """Stated on its own, because it is the claim the narrowing rests on."""
    assert _catalog_as(client, world, "alpha_member").isdisjoint(_catalog_as(client, world, "beta_member"))


def test_an_admin_is_answered_from_the_organizations_providers_not_one_workspaces(
    client: TestClient, world: _World
) -> None:
    """An owner belongs to no workspace here, and still reads the organization's providers.

    An implementation that walked the caller's workspace memberships would show
    them nothing, which is the failure this pins.
    """
    assert _catalog_as(client, world, "alpha_owner") == _ids(_OPENAI_MODEL, _OPENAI_OTHER)


def test_a_member_of_no_workspace_sees_no_byo_models_rather_than_a_refusal(client: TestClient, world: _World) -> None:
    """Nothing was refused; no workspace of theirs holds a key yet."""
    assert _catalog_as(client, world, "alpha_newcomer") == set()


def test_a_deployment_operator_session_is_not_narrowed(client: TestClient, world: _World) -> None:
    """A superuser operates the deployment, so the catalog is the deployment's."""
    assert _catalog_as(client, world, "superuser") == _ids(*_ALL_MODELS)


def test_a_workspace_model_restriction_narrows_a_members_catalog(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The allow-list a workspace already enforces at dispatch decides the listing too."""
    session = db_session_factory()
    try:
        session.add(
            WorkspaceProviderModelRestriction(
                workspace_id=world.workspaces["alpha_one"],
                organization_id=world.alpha,
                org_provider_key_id=world.keys["alpha_openai"],
                model="gpt-4o-mini",
            )
        )
        session.commit()
    finally:
        session.close()

    assert _catalog_as(client, world, "alpha_member") == _ids(_OPENAI_MODEL)
    # The admin still reads the organization's whole provider, because lifting one
    # workspace's restriction is theirs to do.
    assert _catalog_as(client, world, "alpha_owner") == _ids(_OPENAI_MODEL, _OPENAI_OTHER)


def test_an_offered_model_narrows_the_catalog_and_appears_in_it(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Two things at once, and they are the point of the offered-models table.

    Narrowing: the organization has adopted one of its provider's models, so the
    other stops being listed even though the key still reaches the provider.

    Listing: ``gpt-5-adopted`` is priced by nothing and discovered by nothing, so
    before this table it could not appear in the catalog at all. It appears
    because the organization offered it.
    """
    session = db_session_factory()
    try:
        session.add(
            OrgProviderKeyModel(
                organization_id=world.alpha,
                org_provider_key_id=world.keys["alpha_openai"],
                model="gpt-5-adopted",
                enabled=True,
            )
        )
        session.commit()
    finally:
        session.close()

    assert _catalog_as(client, world, "alpha_member") == _ids("openai:gpt-5-adopted")
    assert _catalog_as(client, world, "alpha_owner") == _ids("openai:gpt-5-adopted")


def test_a_model_switched_off_leaves_the_catalog(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The catalog never advertises a model that would be refused at inference,
    and the serving switch is what refuses it."""
    session = db_session_factory()
    try:
        session.add_all(
            [
                OrgProviderKeyModel(
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o-mini",
                    enabled=True,
                ),
                OrgProviderKeyModel(
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o",
                    enabled=False,
                ),
            ]
        )
        session.commit()
    finally:
        session.close()

    assert _catalog_as(client, world, "alpha_member") == _ids(_OPENAI_MODEL)


def test_the_two_narrowings_intersect_rather_than_widen(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A workspace restriction may only narrow what the organization offers, and
    the organization offering a model does not lift the workspace's own list."""
    session = db_session_factory()
    try:
        session.add_all(
            [
                OrgProviderKeyModel(
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o-mini",
                    enabled=True,
                ),
                OrgProviderKeyModel(
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o",
                    enabled=True,
                ),
                WorkspaceProviderModelRestriction(
                    workspace_id=world.workspaces["alpha_one"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o-mini",
                ),
            ]
        )
        session.commit()
    finally:
        session.close()

    # The member is in the restricted workspace, so they get the intersection.
    assert _catalog_as(client, world, "alpha_member") == _ids(_OPENAI_MODEL)
    # The admin reads the organization whole, so the workspace's own list does
    # not bind them, but what the organization withdrew still does.
    assert _catalog_as(client, world, "alpha_owner") == _ids(_OPENAI_MODEL, _OPENAI_OTHER)


def test_another_organization_never_sees_an_offered_model(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    session = db_session_factory()
    try:
        session.add(
            OrgProviderKeyModel(
                organization_id=world.alpha,
                org_provider_key_id=world.keys["alpha_openai"],
                model="gpt-5-adopted",
                enabled=True,
            )
        )
        session.commit()
    finally:
        session.close()

    assert _LISTED_AS["openai:gpt-5-adopted"] not in _catalog_as(client, world, "beta_member")


def test_a_single_model_read_agrees_with_the_listing(client: TestClient, world: _World) -> None:
    """A model withheld from the listing is 404 by id, never a different answer."""
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_member"])
    try:
        for spelling in (_OPENAI_MODEL, _LISTED_AS[_OPENAI_MODEL]):
            assert client.get(f"{API_ROOT}/models/{spelling}").status_code == status.HTTP_200_OK, spelling
        for spelling in (_ANTHROPIC_MODEL, _LISTED_AS[_ANTHROPIC_MODEL]):
            assert client.get(f"{API_ROOT}/models/{spelling}").status_code == status.HTTP_404_NOT_FOUND, spelling
    finally:
        client.cookies.clear()


def test_an_identity_with_no_live_membership_is_answered_rather_than_refused(client: TestClient, world: _World) -> None:
    """A catalog read is not one of the routes whose whole question is "which organization".

    The pointer is not the authority, so this caller reaches no organization's
    keys, which is an empty list here (the test deployment configures no
    ``providers:`` block) rather than a 403 over a page that used to render. In
    particular it must not be shown Beta's models just because it points there.
    """
    assert _catalog_as(client, world, "orphan") == set()


def test_a_foreign_workspaces_alias_names_are_not_listed(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """An alias name is not filtered by the allow-list, so the layer has to be scoped.

    ``services/alias_service`` reads the deployment's default workspace when no
    workspace is named, which is what the master-key write below means and what a
    session used to be answered from. The alias points at a target Alpha *can*
    reach, so the model allow-list permits it and only the workspace scoping keeps
    the name out: the case a filter over targets cannot catch (otari-ai#1969).
    """
    created = client.post(
        f"{API_ROOT}/aliases",
        json={"name": "acme-confidential-summarizer", "target": _OPENAI_MODEL},
        headers=master_key_header,
    )
    assert created.status_code == status.HTTP_200_OK, created.text

    listed = _catalog_as(client, world, "alpha_member")
    assert "acme-confidential-summarizer" not in listed
    # The providers themselves are unaffected: this withholds another workspace's
    # names, not a tenant's models. The target stays listed for the member, and
    # correctly so: an alias withholds its target to keep the indirection intact,
    # and there is no indirection here for a caller who is shown no alias.
    assert listed == _ids(_OPENAI_MODEL, _OPENAI_OTHER)

    # The control: an operator is answered from the workspace the alias lives in,
    # so the name is still there for the caller it belongs to.
    assert "acme-confidential-summarizer" in _catalog_as(client, world, "superuser")


def _grouped_selectors_as(client: TestClient, world: _World, who: str) -> set[str]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.get(f"{API_ROOT}/catalog/models")
        assert response.status_code == status.HTTP_200_OK, response.text
        return {selector for model in response.json()["models"] for selector in model["selectors"]}
    finally:
        client.cookies.clear()


def test_an_alias_leaves_its_organization_key_target_in_the_grouped_catalog(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """The grouped catalog lists real models and never an alias, so aliasing one must not hide it there.

    The flat listing still trades the target for the alias, which is the alias
    rule, and the grouped catalog keeps the model whether or not an alias exists.
    """
    created = client.post(
        f"{API_ROOT}/aliases", json={"name": "fast", "target": _OPENAI_MODEL}, headers=master_key_header
    )
    assert created.status_code == status.HTTP_200_OK, created.text

    assert _OPENAI_MODEL in _grouped_selectors_as(client, world, "superuser")
    flat = _catalog_as(client, world, "superuser")
    assert "fast" in flat
    assert _LISTED_AS[_OPENAI_MODEL] not in flat

    deleted = client.delete(f"{API_ROOT}/aliases/fast", headers=master_key_header)
    assert deleted.status_code == status.HTTP_204_NO_CONTENT, deleted.text
    assert _OPENAI_MODEL in _grouped_selectors_as(client, world, "superuser")
    assert _LISTED_AS[_OPENAI_MODEL] in _catalog_as(client, world, "superuser")


def test_a_provider_whose_only_key_will_not_decrypt_is_withheld(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The catalog must not advertise what dispatch cannot serve.

    ``refresh_org_provider_cache`` skips a row whose secret will not decrypt, so
    a request through that provider has no credential. Listing its models would
    break the rule this filter exists to keep, that the catalog never shows a
    model the caller cannot actually use.
    """
    session = db_session_factory()
    try:
        _byo_key(
            session,
            organization_id=world.beta,
            provider="mistral",
            encrypted_api_key="not-a-fernet-token",
        )
    finally:
        session.close()

    listed = _catalog_as(client, world, "beta_member")
    assert _LISTED_AS[_ANTHROPIC_MODEL] in listed, "beta's decryptable key still counts"
    assert _LISTED_AS[_MISTRAL_MODEL] not in listed, "the undecryptable key's provider is withheld"


def test_a_hosted_provider_is_listed_for_a_member_of_an_organization_holding_no_key_for_it(
    client: TestClient, world: _World
) -> None:
    """Alpha holds a BYO key for openai only, and the deployment serves mistral."""
    port = HostedModelProvider("mistral")
    bind_model_provider(client, port)

    listed = _listing_as(client, world, "alpha_member")
    assert set(listed) == _ids(_OPENAI_MODEL, _OPENAI_OTHER, _MISTRAL_MODEL)
    assert listed[_LISTED_AS[_MISTRAL_MODEL]]["deployment_managed"] is True, "the deployment pays the mistral bill"
    assert listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is False, "alpha's own key pays the openai bill"
    assert port.asked_for == [world.alpha], "the port is asked for the caller's organization, once"


def test_a_hosted_provider_the_members_workspace_switched_off_is_not_listed_to_them(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workspace's own rule narrows the member's catalog the way it narrows dispatch; an owner still sees it."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    monkeypatch.setattr(
        workspace_hosted_access,
        "_rules",
        {world.workspaces["alpha_one"]: {"mistral": WorkspaceHostedRule(enabled=False, models=None)}},
    )

    assert _LISTED_AS[_MISTRAL_MODEL] not in _catalog_as(client, world, "alpha_member")
    assert _LISTED_AS[_MISTRAL_MODEL] in _catalog_as(client, world, "alpha_owner")


def _grouped_for_workspace(
    client: TestClient, world: _World, who: str, workspace_id: uuid.UUID
) -> tuple[int, set[str]]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.get(f"{API_ROOT}/catalog/models", params={"workspace_id": str(workspace_id)})
        if response.status_code != status.HTTP_200_OK:
            return response.status_code, set()
        return response.status_code, {
            selector for model in response.json()["models"] for selector in model["selectors"]
        }
    finally:
        client.cookies.clear()


@pytest.mark.parametrize("who", ["alpha_owner", "superuser"])
def test_naming_a_workspace_lists_only_what_that_workspace_may_call(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch, who: str
) -> None:
    """An owner, and an operator, otherwise see the whole organization; one workspace's rule narrows that view."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    monkeypatch.setattr(
        workspace_hosted_access,
        "_rules",
        {world.workspaces["alpha_one"]: {"mistral": WorkspaceHostedRule(enabled=False, models=None)}},
    )

    _, narrowed = _grouped_for_workspace(client, world, who, world.workspaces["alpha_one"])
    _, other = _grouped_for_workspace(client, world, who, world.workspaces["alpha_two"])

    assert _MISTRAL_MODEL not in narrowed
    assert _OPENAI_MODEL in narrowed
    assert _MISTRAL_MODEL in other


def test_naming_a_workspace_lists_only_the_providers_that_workspace_may_call(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The providers pages narrow by workspace exactly as the model list does, so neither shows the other's reach."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    monkeypatch.setattr(
        workspace_hosted_access,
        "_rules",
        {world.workspaces["alpha_one"]: {"mistral": WorkspaceHostedRule(enabled=False, models=None)}},
    )

    def providers(workspace: str) -> tuple[set[str], int]:
        params = {"workspace_id": str(world.workspaces[workspace])}
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
        try:
            listed = client.get(f"{API_ROOT}/catalog/providers", params=params)
            assert listed.status_code == status.HTTP_200_OK, listed.text
            detail = client.get(f"{API_ROOT}/catalog/providers/mistral", params=params)
            return {provider["name"] for provider in listed.json()["providers"]}, detail.status_code
        finally:
            client.cookies.clear()

    narrowed, narrowed_detail = providers("alpha_one")
    other, other_detail = providers("alpha_two")

    assert "mistral" not in narrowed
    assert "openai" in narrowed
    assert narrowed_detail == status.HTTP_404_NOT_FOUND
    assert "mistral" in other
    assert other_detail == status.HTTP_200_OK


def test_a_workspace_requiring_zero_data_retention_lists_no_undeclared_offering(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither alpha's own openai key nor the hosted mistral is declared, so neither is listed for alpha_one."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    monkeypatch.setattr(
        workspace_hosted_access, "_zero_retention_workspaces", frozenset({world.workspaces["alpha_one"]})
    )

    _, required = _grouped_for_workspace(client, world, "alpha_owner", world.workspaces["alpha_one"])
    _, other = _grouped_for_workspace(client, world, "alpha_owner", world.workspaces["alpha_two"])

    assert _OPENAI_MODEL not in required
    assert _MISTRAL_MODEL not in required
    assert _OPENAI_MODEL in other


def test_the_flat_listing_naming_a_workspace_requiring_zero_data_retention_lists_no_undeclared_model(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /models answers for one workspace the way the grouped catalog does."""
    monkeypatch.setattr(
        workspace_hosted_access, "_zero_retention_workspaces", frozenset({world.workspaces["alpha_one"]})
    )

    def listed(workspace: str) -> set[str]:
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
        try:
            response = client.get(f"{API_ROOT}/models", params={"workspace_id": str(world.workspaces[workspace])})
            assert response.status_code == status.HTTP_200_OK, response.text
            return {model["id"] for model in response.json()["data"]}
        finally:
            client.cookies.clear()

    assert _LISTED_AS[_OPENAI_MODEL] not in listed("alpha_one")
    assert _LISTED_AS[_OPENAI_MODEL] in listed("alpha_two")


def test_naming_another_organizations_workspace_is_not_found(client: TestClient, world: _World) -> None:
    status_code, _ = _grouped_for_workspace(client, world, "alpha_owner", world.workspaces["beta_one"])
    assert status_code == status.HTTP_404_NOT_FOUND


def test_a_hosted_provider_the_organization_also_holds_a_key_for_is_the_organizations_to_price(
    client: TestClient, world: _World
) -> None:
    """Alpha holds an openai key and may price the model, while Beta holds none and may not."""
    bind_model_provider(client, HostedModelProvider("openai"))

    alpha = _listing_as(client, world, "alpha_member")
    assert alpha[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is False

    beta = _listing_as(client, world, "beta_member")
    assert set(beta) == _ids(_OPENAI_MODEL, _OPENAI_OTHER, _ANTHROPIC_MODEL)
    assert beta[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True
    assert beta[_LISTED_AS[_ANTHROPIC_MODEL]]["deployment_managed"] is False


@pytest.mark.parametrize(
    ("model", "disabled_in_alpha_two", "deployment_managed"),
    [
        pytest.param(_MISTRAL_MODEL, False, True, id="no-byo-key"),
        pytest.param(_OPENAI_MODEL, False, False, id="byo-key-in-every-workspace"),
        pytest.param(_OPENAI_MODEL, True, True, id="one-workspace-disables-the-byo-key"),
    ],
)
def test_the_deployment_managed_flag_agrees_with_the_rate_override_gate(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    model: str,
    disabled_in_alpha_two: bool,
    deployment_managed: bool,
) -> None:
    """The flag must predict whether the organization may set its own rate."""
    bind_model_provider(client, HostedModelProvider("openai", "mistral"))
    if disabled_in_alpha_two:
        session = db_session_factory()
        try:
            session.add(
                WorkspaceProviderKeyOverride(
                    workspace_id=world.workspaces["alpha_two"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    is_default=False,
                    disabled=True,
                )
            )
            session.commit()
        finally:
            session.close()

    listed = _listing_as(client, world, "alpha_owner")
    assert listed[_LISTED_AS[model]]["deployment_managed"] is deployment_managed

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        written = client.post(
            f"{API_ROOT}/organizations/me/pricing",
            json={"model_key": model, "input_price_per_million": 2.5, "output_price_per_million": 5.0},
        )
    finally:
        client.cookies.clear()
    expected = status.HTTP_403_FORBIDDEN if deployment_managed else status.HTTP_201_CREATED
    assert written.status_code == expected, written.text


@pytest.mark.parametrize(
    ("model", "disabled_in_alpha_two", "deployment_managed"),
    [
        pytest.param(_MISTRAL_MODEL, False, True, id="no-byo-key"),
        pytest.param(_OPENAI_MODEL, False, False, id="byo-key-in-every-workspace"),
        pytest.param(_OPENAI_MODEL, True, True, id="one-workspace-disables-the-byo-key"),
    ],
)
def test_an_api_keys_deployment_managed_flag_agrees_with_the_session_and_the_rate_override_gate(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    model: str,
    disabled_in_alpha_two: bool,
    deployment_managed: bool,
) -> None:
    """The flag has one meaning on every path: the organization may not price this model.

    The key sits in Alpha's first workspace, where Alpha's own openai key is active
    either way, so only the organization-wide rule can flag the third case.
    """
    bind_model_provider(client, HostedModelProvider("openai", "mistral"))
    if disabled_in_alpha_two:
        session = db_session_factory()
        try:
            session.add(
                WorkspaceProviderKeyOverride(
                    workspace_id=world.workspaces["alpha_two"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    is_default=False,
                    disabled=True,
                )
            )
            session.commit()
        finally:
            session.close()

    headers = _api_key_header(client, world)
    listed = _listing_with_key(client, headers)
    assert listed[_LISTED_AS[model]]["deployment_managed"] is deployment_managed
    session_listed = _listing_as(client, world, "alpha_owner")
    assert session_listed[_LISTED_AS[model]]["deployment_managed"] is deployment_managed

    single = client.get(f"{API_ROOT}/models/{_LISTED_AS[model]}", headers=headers)
    assert single.status_code == status.HTTP_200_OK, single.text
    assert single.json()["deployment_managed"] is deployment_managed

    grouped = client.get(f"{API_ROOT}/catalog/models", headers=headers)
    assert grouped.status_code == status.HTTP_200_OK, grouped.text
    credentials: dict[str, str] = {}
    for entry in grouped.json()["models"]:
        detail = client.get(f"{API_ROOT}/catalog/models/{entry['id']}", headers=headers)
        assert detail.status_code == status.HTTP_200_OK, detail.text
        for offering in detail.json()["offerings"]:
            credentials[offering["selector"]] = offering["credential"]
    assert credentials[model] == ("hosted" if deployment_managed else "organization")

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        written = client.post(
            f"{API_ROOT}/organizations/me/pricing",
            json={"model_key": model, "input_price_per_million": 2.5, "output_price_per_million": 5.0},
        )
    finally:
        client.cookies.clear()
    expected = status.HTTP_403_FORBIDDEN if deployment_managed else status.HTTP_201_CREATED
    assert written.status_code == expected, written.text


def test_a_master_keys_listing_flags_no_hosted_model(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """An operator may price any model, so no hosted model is flagged for the master key."""
    bind_model_provider(client, HostedModelProvider("openai", "mistral"))
    listed = _listing_with_key(client, master_key_header)
    assert set(listed) == _ids(*_ALL_MODELS)
    assert all(model["deployment_managed"] is False for model in listed.values())


def _offerings_with_key(client: TestClient, headers: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Each offering in the grouped catalog, by selector, for an API key caller."""
    grouped = client.get(f"{API_ROOT}/catalog/models", headers=headers)
    assert grouped.status_code == status.HTTP_200_OK, grouped.text
    offerings: dict[str, dict[str, Any]] = {}
    for entry in grouped.json()["models"]:
        detail = client.get(f"{API_ROOT}/catalog/models/{entry['id']}", headers=headers)
        assert detail.status_code == status.HTTP_200_OK, detail.text
        for offering in detail.json()["offerings"]:
            offerings[offering["selector"]] = offering
    return offerings


def _disable_alpha_openai_in_alpha_two(world: _World, db_session_factory: Callable[[], Session]) -> None:
    session = db_session_factory()
    try:
        session.add(
            WorkspaceProviderKeyOverride(
                workspace_id=world.workspaces["alpha_two"],
                organization_id=world.alpha,
                org_provider_key_id=world.keys["alpha_openai"],
                is_default=False,
                disabled=True,
            )
        )
        session.commit()
    finally:
        session.close()


def test_the_grouped_catalogs_retention_declaration_follows_the_serving_key(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The credential label follows the pricing line; the declaration follows the serving key.

    Alpha's openai key is disabled in Alpha's second workspace, so the deployment
    pays for openai there and the offering is labeled ``hosted``. The key and the
    member below both act in Alpha's first workspace, where Alpha's own key serves
    openai, so its zero-data-retention declaration is the organization's, not the
    hosted account's. Its metadata override is the organization's for the same
    reason: the override follows the serving key, not the pricing label.
    """
    bind_model_provider(client, HostedModelProvider("openai", "mistral"))
    _disable_alpha_openai_in_alpha_two(world, db_session_factory)
    session = db_session_factory()
    try:
        key = session.get(OrgProviderKey, world.keys["alpha_openai"])
        assert key is not None
        key.zero_data_retention = True
        session.commit()
    finally:
        session.close()

    headers = _api_key_header(client, world)
    unset = _offerings_with_key(client, headers)[_OPENAI_MODEL]
    assert unset["credential"] == "hosted"
    assert unset["metadata_override_owner"] == "organization"
    assert unset["metadata_override"] is None

    def set_context_window(value: int | None) -> None:
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
        try:
            written = client.put(
                f"{API_ROOT}/organizations/me/model-overrides/{_OPENAI_MODEL}",
                json={"context_window": value},
            )
            assert written.status_code == status.HTTP_200_OK, written.text
        finally:
            client.cookies.clear()

    set_context_window(123456)
    offering = _offerings_with_key(client, headers)[_OPENAI_MODEL]
    assert offering["credential"] == "hosted"
    assert offering["zero_data_retention"] is True
    assert offering["data_locations"] == []
    assert offering["metadata_override_owner"] == "organization"
    assert offering["metadata_override"]["context_window"] == 123456

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_member"])
    try:
        grouped = client.get(f"{API_ROOT}/catalog/models")
        assert grouped.status_code == status.HTTP_200_OK, grouped.text
        member_offerings: dict[str, dict[str, Any]] = {}
        for entry in grouped.json()["models"]:
            detail = client.get(f"{API_ROOT}/catalog/models/{entry['id']}")
            assert detail.status_code == status.HTTP_200_OK, detail.text
            for member_offering in detail.json()["offerings"]:
                member_offerings[member_offering["selector"]] = member_offering
    finally:
        client.cookies.clear()
    assert member_offerings[_OPENAI_MODEL]["credential"] == "hosted"
    assert member_offerings[_OPENAI_MODEL]["zero_data_retention"] is True
    assert member_offerings[_OPENAI_MODEL]["metadata_override_owner"] == "organization"
    assert member_offerings[_OPENAI_MODEL]["metadata_override"]["context_window"] == 123456
    assert member_offerings[_MISTRAL_MODEL]["credential"] == "hosted"
    assert member_offerings[_MISTRAL_MODEL]["metadata_override_owner"] == "deployment"
    assert member_offerings[_MISTRAL_MODEL]["metadata_override"] is None
    assert member_offerings[_MISTRAL_MODEL]["zero_data_retention"] is False

    set_context_window(None)
    cleared = _offerings_with_key(client, headers)[_OPENAI_MODEL]
    assert cleared["credential"] == "hosted"
    assert cleared["metadata_override_owner"] == "organization"
    assert cleared["metadata_override"] is None


def test_the_deployment_managed_flag_is_decided_per_model_not_per_provider(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A model the deployment does not advertise stays the organization's to price.

    The deployment advertises only gpt-4o-mini of openai and Alpha's key is
    disabled in its second workspace, so the deployment pays for gpt-4o-mini
    there. gpt-4o is reached on Alpha's key or not at all, and the flag, the
    session listing, and the rate-override gate all say so.
    """
    bind_model_provider(client, HostedModelProvider("openai", models={"openai": {"gpt-4o-mini"}}))
    _disable_alpha_openai_in_alpha_two(world, db_session_factory)

    listed = _listing_with_key(client, _api_key_header(client, world))
    assert listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True
    assert listed[_LISTED_AS[_OPENAI_OTHER]]["deployment_managed"] is False
    session_listed = _listing_as(client, world, "alpha_owner")
    assert session_listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True
    assert session_listed[_LISTED_AS[_OPENAI_OTHER]]["deployment_managed"] is False

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        for model, expected in ((_OPENAI_MODEL, status.HTTP_403_FORBIDDEN), (_OPENAI_OTHER, status.HTTP_201_CREATED)):
            written = client.post(
                f"{API_ROOT}/organizations/me/pricing",
                json={"model_key": model, "input_price_per_million": 2.5, "output_price_per_million": 5.0},
            )
            assert written.status_code == expected, written.text
    finally:
        client.cookies.clear()


def test_a_hosted_provider_that_serves_unlisted_models_flags_them_deployment_managed(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """An unlisted model the deployment serves is the deployment's to price.

    The deployment advertises only gpt-4o-mini of openai but serves unlisted
    models, and Alpha's key is disabled in its second workspace, so the
    deployment pays for gpt-4o there even though its roster does not name it.
    The flag, the session listing, the single-model read, and the
    rate-override gate all say so.
    """
    provider = HostedModelProvider("openai", models={"openai": {"gpt-4o-mini"}}, serves_unlisted={"openai"})
    bind_model_provider(client, provider)
    _disable_alpha_openai_in_alpha_two(world, db_session_factory)

    headers = _api_key_header(client, world)
    listed = _listing_with_key(client, headers)
    assert listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True
    assert listed[_LISTED_AS[_OPENAI_OTHER]]["deployment_managed"] is True
    # The roster names gpt-4o-mini, so marking it must not ask the port; only
    # the unlisted gpt-4o needs the per-model decision.
    assert ("openai", "gpt-4o") in provider.credential_asks
    assert "gpt-4o-mini" not in {model for _, model in provider.credential_asks}
    session_listed = _listing_as(client, world, "alpha_owner")
    assert session_listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True
    assert session_listed[_LISTED_AS[_OPENAI_OTHER]]["deployment_managed"] is True

    single = client.get(f"{API_ROOT}/models/{_LISTED_AS[_OPENAI_OTHER]}", headers=headers)
    assert single.status_code == status.HTTP_200_OK, single.text
    assert single.json()["deployment_managed"] is True

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        for model in (_OPENAI_MODEL, _OPENAI_OTHER):
            written = client.post(
                f"{API_ROOT}/organizations/me/pricing",
                json={"model_key": model, "input_price_per_million": 2.5, "output_price_per_million": 5.0},
            )
            assert written.status_code == status.HTTP_403_FORBIDDEN, written.text
    finally:
        client.cookies.clear()


def test_an_unlisted_hosted_offerings_declarations_follow_the_deployment_key(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """An unlisted model served on the deployment's key declares as the deployment's.

    The deployment advertises only gpt-4o-mini of openai but serves unlisted
    models. Alpha's openai key is disabled in Alpha's second workspace, so
    viewing that workspace the deployment's key serves both models there even
    though the roster does not name gpt-4o. Alpha's key declares zero data
    retention, but that declaration is not the serving key's, so neither
    offering may claim it, and the metadata override is the deployment's.
    """
    bind_model_provider(
        client,
        HostedModelProvider("openai", models={"openai": {"gpt-4o-mini"}}, serves_unlisted={"openai"}),
    )
    _disable_alpha_openai_in_alpha_two(world, db_session_factory)
    session = db_session_factory()
    try:
        key = session.get(OrgProviderKey, world.keys["alpha_openai"])
        assert key is not None
        key.zero_data_retention = True
        session.commit()
    finally:
        session.close()

    params = {"workspace_id": str(world.workspaces["alpha_two"])}
    offerings: dict[str, dict[str, Any]] = {}
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        grouped = client.get(f"{API_ROOT}/catalog/models", params=params)
        assert grouped.status_code == status.HTTP_200_OK, grouped.text
        for entry in grouped.json()["models"]:
            detail = client.get(f"{API_ROOT}/catalog/models/{entry['id']}", params=params)
            assert detail.status_code == status.HTTP_200_OK, detail.text
            for offering in detail.json()["offerings"]:
                offerings[offering["selector"]] = offering
    finally:
        client.cookies.clear()
    for selector in (_OPENAI_MODEL, _OPENAI_OTHER):
        offering = offerings[selector]
        assert offering["credential"] == "hosted"
        assert offering["zero_data_retention"] is False
        assert offering["data_locations"] == []
        assert offering["metadata_override_owner"] == "deployment"
        assert offering["metadata_override"] is None


@pytest.mark.parametrize(
    ("who", "restricted_in_alpha_one", "disabled_in_alpha_one", "hosted", "expected"),
    [
        pytest.param(
            "alpha_member", True, False, ("openai",), {_OPENAI_MODEL}, id="the-port-does-not-widen-a-restricted-key"
        ),
        pytest.param(
            "alpha_member",
            True,
            True,
            ("openai",),
            {_OPENAI_MODEL, _OPENAI_OTHER},
            id="a-disabled-key-leaves-the-provider-to-the-port",
        ),
        pytest.param("alpha_member", False, True, (), set(), id="a-disabled-key-and-no-port-list-nothing"),
        pytest.param("alpha_newcomer", False, False, ("mistral",), set(), id="a-member-of-no-workspace-gets-nothing"),
        pytest.param(
            "alpha_owner",
            True,
            False,
            ("mistral",),
            {_OPENAI_MODEL, _OPENAI_OTHER, _MISTRAL_MODEL},
            id="an-owner-sees-the-whole-organization",
        ),
    ],
)
def test_a_hosted_provider_is_listed_only_where_dispatch_would_ask_the_port(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    who: str,
    restricted_in_alpha_one: bool,
    disabled_in_alpha_one: bool,
    hosted: tuple[str, ...],
    expected: set[str],
) -> None:
    """Dispatch asks the port only when a workspace has no active key with a credential for the provider."""
    bind_model_provider(client, HostedModelProvider(*hosted))
    session = db_session_factory()
    try:
        if restricted_in_alpha_one:
            session.add(
                WorkspaceProviderModelRestriction(
                    workspace_id=world.workspaces["alpha_one"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    model="gpt-4o-mini",
                )
            )
        if disabled_in_alpha_one:
            session.add(
                WorkspaceProviderKeyOverride(
                    workspace_id=world.workspaces["alpha_one"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    is_default=False,
                    disabled=True,
                )
            )
        session.commit()
    finally:
        session.close()

    assert _catalog_as(client, world, who) == _ids(*expected)


def test_the_single_model_read_agrees_with_the_listing_about_a_hosted_model(client: TestClient, world: _World) -> None:
    bind_model_provider(client, HostedModelProvider("mistral"))
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_member"])
    try:
        for spelling in (_MISTRAL_MODEL, _LISTED_AS[_MISTRAL_MODEL]):
            response = client.get(f"{API_ROOT}/models/{spelling}")
            assert response.status_code == status.HTTP_200_OK, response.text
            assert response.json()["deployment_managed"] is True, spelling
        for spelling in (_ANTHROPIC_MODEL, _LISTED_AS[_ANTHROPIC_MODEL]):
            assert client.get(f"{API_ROOT}/models/{spelling}").status_code == status.HTTP_404_NOT_FOUND, spelling
    finally:
        client.cookies.clear()


def test_the_grouped_catalog_lists_a_hosted_model_for_a_member(client: TestClient, world: _World) -> None:
    bind_model_provider(client, HostedModelProvider("mistral"))
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_member"])
    try:
        response = client.get(f"{API_ROOT}/catalog/models")
        assert response.status_code == status.HTTP_200_OK, response.text
        selectors = {selector for model in response.json()["models"] for selector in model["selectors"]}
        assert _MISTRAL_MODEL in selectors
        assert _ANTHROPIC_MODEL not in selectors
    finally:
        client.cookies.clear()


def _credentials_as(client: TestClient, world: _World, who: str) -> dict[str, str]:
    """Each offering's ``credential`` in the grouped catalog, by selector."""
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    credentials: dict[str, str] = {}
    try:
        listing = client.get(f"{API_ROOT}/catalog/models")
        assert listing.status_code == status.HTTP_200_OK, listing.text
        for model in listing.json()["models"]:
            detail = client.get(f"{API_ROOT}/catalog/models/{model['id']}")
            assert detail.status_code == status.HTTP_200_OK, detail.text
            for offering in detail.json()["offerings"]:
                credentials[offering["selector"]] = offering["credential"]
    finally:
        client.cookies.clear()
    return credentials


def test_the_grouped_catalog_labels_a_hosted_offering_hosted(client: TestClient, world: _World) -> None:
    """An offering labeled ``organization`` is one the organization may price."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    credentials = _credentials_as(client, world, "alpha_member")

    assert credentials[_MISTRAL_MODEL] == "hosted"
    assert credentials[_OPENAI_MODEL] == "organization"


def test_an_organization_key_declared_zero_data_retention_marks_its_offerings(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The declaration on Alpha's key reaches its offerings and nobody else's."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    session = db_session_factory()
    try:
        key = session.get(OrgProviderKey, world.keys["alpha_openai"])
        assert key is not None
        key.zero_data_retention = True
        session.commit()
    finally:
        session.close()

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_member"])
    flags: dict[str, bool] = {}
    try:
        listing = client.get(f"{API_ROOT}/catalog/models", params={"zero_data_retention": True})
        assert listing.status_code == status.HTTP_200_OK, listing.text
        for model in listing.json()["models"]:
            assert model["zero_data_retention_providers"] == ["openai"]
            detail = client.get(f"{API_ROOT}/catalog/models/{model['id']}")
            for offering in detail.json()["offerings"]:
                flags[offering["selector"]] = offering["zero_data_retention"]
    finally:
        client.cookies.clear()

    assert flags[_OPENAI_MODEL] is True
    assert _MISTRAL_MODEL not in flags


def test_the_grouped_catalog_labels_a_hosted_offering_hosted_for_an_operator(client: TestClient, world: _World) -> None:
    """The operator may price a hosted model, but its key is still the deployment's, not their organization's."""
    bind_model_provider(client, HostedModelProvider("mistral"))

    assert _credentials_as(client, world, "superuser")[_MISTRAL_MODEL] == "hosted"


def test_an_operator_session_flags_no_hosted_model(client: TestClient, world: _World) -> None:
    """An operator sees every model and may price any of them."""
    bind_model_provider(client, HostedModelProvider("mistral"))
    listed = _listing_as(client, world, "superuser")
    assert set(listed) == _ids(*_ALL_MODELS)
    assert listed[_LISTED_AS[_MISTRAL_MODEL]]["deployment_managed"] is False


_OPENAI_ADVERTISED = {"openai": {"gpt-4o-mini"}}
"""The deployment advertises one of its two priced openai models; the other was switched off."""


@pytest.mark.parametrize(
    ("disabled_in_alpha_two", "advertised_credential"),
    [
        pytest.param(False, "organization", id="byo-key-in-every-workspace"),
        pytest.param(True, "hosted", id="one-workspace-disables-the-byo-key"),
    ],
)
def test_the_operators_credential_label_is_decided_per_model(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    disabled_in_alpha_two: bool,
    advertised_credential: str,
) -> None:
    """Alpha's openai key does not turn the whole provider into the organization's.

    The advertised model is the organization's only while every workspace calls
    it on Alpha's key, the line the member's flag draws; the model the deployment
    switched off is reached on Alpha's key or not at all, so it stays the
    organization's either way.
    """
    bind_model_provider(client, HostedModelProvider("openai", "mistral", models=_OPENAI_ADVERTISED))
    if disabled_in_alpha_two:
        session = db_session_factory()
        try:
            session.add(
                WorkspaceProviderKeyOverride(
                    workspace_id=world.workspaces["alpha_two"],
                    organization_id=world.alpha,
                    org_provider_key_id=world.keys["alpha_openai"],
                    is_default=False,
                    disabled=True,
                )
            )
            session.commit()
        finally:
            session.close()

    credentials = _credentials_as(client, world, "superuser")

    assert credentials[_OPENAI_MODEL] == advertised_credential
    assert credentials[_OPENAI_OTHER] == "organization"
    assert credentials[_MISTRAL_MODEL] == "hosted"


def test_the_deployment_advertises_which_hosted_models_a_member_is_shown(client: TestClient, world: _World) -> None:
    """Beta holds no openai key, so what the deployment advertises is all it is shown of openai.

    The switched-off model keeps its price rows, which is what listed it before:
    a stored price lists a model discovery never heard of, and the port is what
    says the deployment no longer advertises it.
    """
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))
    listed = _listing_as(client, world, "beta_member")
    assert set(listed) == _ids(_OPENAI_MODEL, _ANTHROPIC_MODEL)
    assert listed[_LISTED_AS[_OPENAI_MODEL]]["deployment_managed"] is True


def test_an_organization_holding_its_own_key_still_sees_an_unadvertised_model(
    client: TestClient, world: _World
) -> None:
    """Alpha calls openai on its own key, so a model the deployment switched off is still its to reach."""
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))
    assert _LISTED_AS[_OPENAI_OTHER] in _catalog_as(client, world, "alpha_member")
    assert _LISTED_AS[_OPENAI_OTHER] in _catalog_as(client, world, "alpha_owner")


def test_an_unadvertised_model_is_withheld_from_the_operator_and_the_master_key(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """Unrestricted callers have no allow-list to narrow, so the withhold is applied to the price list itself.

    The operator whose own organization holds an openai key still reaches the
    model on that key; the one whose organization holds none, and the master
    key, which acts for no organization, no longer see a model nothing serves.
    """
    port = HostedModelProvider("openai", models=_OPENAI_ADVERTISED)
    bind_model_provider(client, port)

    assert _catalog_as(client, world, "superuser") == _ids(*_ALL_MODELS)
    assert _catalog_as(client, world, "beta_root") == _ids(*_ALL_MODELS) - _ids(_OPENAI_OTHER)
    assert [world.alpha, world.beta] == port.asked_for

    response = client.get(f"{API_ROOT}/models", headers=master_key_header)
    assert response.status_code == status.HTTP_200_OK, response.text
    assert {model["id"] for model in response.json()["data"]} == _ids(*_ALL_MODELS) - _ids(_OPENAI_OTHER)
    assert port.asked_for[-1] is None, "the master key asks for the deployment-wide answer"


def test_a_hosted_model_switched_on_unpriced_is_listed_for_every_caller_it_serves(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """Nothing prices it and nothing dials the hosted provider, so the roster is what lists it.

    A config.yml provider copied onto a hosted provider is exactly this: its
    models are switched on and, on a deployment that prices nothing, unpriced.
    """
    unpriced = "mistral:open-mistral-free"
    bind_model_provider(client, HostedModelProvider("mistral", models={"mistral": {"open-mistral-free"}}))

    for who in ("alpha_member", "beta_member", "alpha_owner", "superuser", "beta_root"):
        listed = _listing_as(client, world, who)
        assert _LISTED_AS[unpriced] in listed, who
        assert "pricing" not in listed[_LISTED_AS[unpriced]], who
        # The roster is the deployment's whole say on the provider: the priced
        # model it switched off stays withheld.
        assert _LISTED_AS[_MISTRAL_MODEL] not in listed, who

    response = client.get(f"{API_ROOT}/models", headers=master_key_header)
    assert response.status_code == status.HTTP_200_OK, response.text
    assert _LISTED_AS[unpriced] in {model["id"] for model in response.json()["data"]}


def test_with_require_pricing_on_a_hosted_model_is_listed_only_once_a_default_prices_it(
    client: TestClient,
    master_key_header: dict[str, str],
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatch refuses a hosted model nothing prices, so the catalog does not offer it.

    An organization's override does not admit it either, which leaves the
    models.dev default as the one rate that can.
    """
    monkeypatch.setattr(test_config, "require_pricing", True)
    monkeypatch.setattr(merged_catalog_service, "default_pricing_enabled", lambda: True)
    monkeypatch.setattr(
        merged_catalog_service,
        "default_model_pricing",
        lambda provider, model, as_of: (
            ModelPricing(
                model_key=f"{provider}:{model}", input_price_per_million=Decimal(1), output_price_per_million=Decimal(2)
            )
            if model == "open-mistral-defaulted"
            else None
        ),
    )
    roster = {"open-mistral-free", "open-mistral-defaulted"}
    bind_model_provider(client, HostedModelProvider("mistral", models={"mistral": roster}))

    for who in ("alpha_member", "beta_member", "superuser"):
        listed = _listing_as(client, world, who)
        assert _LISTED_AS["mistral:open-mistral-free"] not in listed, who
        assert listed[_LISTED_AS["mistral:open-mistral-defaulted"]]["pricing_source"] == "default", who

    response = client.get(f"{API_ROOT}/models", headers=master_key_header)
    assert response.status_code == status.HTTP_200_OK, response.text
    ids = {model["id"] for model in response.json()["data"]}
    assert _LISTED_AS["mistral:open-mistral-free"] not in ids
    assert _LISTED_AS["mistral:open-mistral-defaulted"] in ids


def test_a_hosted_model_priced_under_its_legacy_spelling_is_listed_once_with_its_rate(
    client: TestClient,
    master_key_header: dict[str, str],
    world: _World,
    db_session_factory: Callable[[], Session],
) -> None:
    session = db_session_factory()
    try:
        session.add(
            ModelPricing(
                model_key="mistral/open-mistral-legacy",
                input_price_per_million=Decimal(1),
                output_price_per_million=Decimal(2),
                effective_at=datetime.now(UTC) - timedelta(days=1),
            )
        )
        session.commit()
    finally:
        session.close()
    bind_model_provider(client, HostedModelProvider("mistral", models={"mistral": {"open-mistral-legacy"}}))

    for query in ("", "?provider=mistral"):
        response = client.get(f"{API_ROOT}/models{query}", headers=master_key_header)
        assert response.status_code == status.HTTP_200_OK, response.text
        listed = [model for model in response.json()["data"] if "open-mistral-legacy" in model["id"]]
        assert len(listed) == 1, (query, listed)
        assert listed[0]["pricing"] is not None, query


def test_the_master_key_keeps_a_model_its_default_workspace_reaches_on_its_own_key(
    client: TestClient, master_key_header: dict[str, str], world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The master key dispatches from the deployment's default workspace, and so is exempted by its key.

    A bare selector on a master-key request resolves through the default
    workspace's own keys before the hosted port is asked, so a model the
    deployment stopped advertising is still served there once that workspace
    holds a key for the provider. The catalog says so too, and the single read
    agrees.
    """
    session = db_session_factory()
    try:
        # The deployment's own organization: the one the world fixture did not create.
        [deployment] = [org for org in session.query(Organization).all() if org.id not in (world.alpha, world.beta)]
        _byo_key(session, organization_id=deployment.id, provider="openai")
    finally:
        session.close()
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))

    listing = client.get(f"{API_ROOT}/models", headers=master_key_header)
    assert listing.status_code == status.HTTP_200_OK, listing.text
    assert _LISTED_AS[_OPENAI_OTHER] in {model["id"] for model in listing.json()["data"]}
    detail = client.get(f"{API_ROOT}/models/{_LISTED_AS[_OPENAI_OTHER]}", headers=master_key_header)
    assert detail.status_code == status.HTTP_200_OK, detail.text


def test_an_api_key_is_exempted_only_by_the_key_active_in_its_own_workspace(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Alpha's openai key is disabled in alpha_two, so a key issued there reaches openai on the hosted port alone.

    The exemption is per workspace because dispatch is: the key active in the
    request's workspace decides whether the port is asked at all, so a key the
    organization holds in another workspace cannot make an unadvertised model
    reachable from this one.
    """
    session = db_session_factory()
    try:
        session.add(
            WorkspaceProviderKeyOverride(
                workspace_id=world.workspaces["alpha_two"],
                organization_id=world.alpha,
                org_provider_key_id=world.keys["alpha_openai"],
                is_default=False,
                disabled=True,
            )
        )
        session.commit()
    finally:
        session.close()
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))

    def listing_with_key_in(workspace: str) -> set[str]:
        # Minted by alpha's owner on the member surface: the deployment key
        # cannot mint into another organization's workspace.
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
        try:
            minted = client.post(
                f"{API_ROOT}/organizations/me/keys",
                json={"key_name": f"{workspace} key", "workspace_id": str(world.workspaces[workspace])},
            )
        finally:
            client.cookies.clear()
        assert minted.status_code == status.HTTP_200_OK, minted.text
        response = client.get(f"{API_ROOT}/models", headers={"Otari-Key": f"Bearer {minted.json()['key']}"})
        assert response.status_code == status.HTTP_200_OK, response.text
        return {model["id"] for model in response.json()["data"]}

    assert _LISTED_AS[_OPENAI_OTHER] in listing_with_key_in("alpha_one")
    assert _LISTED_AS[_OPENAI_OTHER] not in listing_with_key_in("alpha_two")
    assert _LISTED_AS[_OPENAI_MODEL] in listing_with_key_in("alpha_two")


def test_the_single_model_read_agrees_with_the_listing_about_an_unadvertised_model(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))
    for who, expected in (
        ("beta_member", status.HTTP_404_NOT_FOUND),
        ("beta_root", status.HTTP_404_NOT_FOUND),
        ("alpha_member", status.HTTP_200_OK),
    ):
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
        try:
            for spelling in (_OPENAI_OTHER, _LISTED_AS[_OPENAI_OTHER]):
                assert client.get(f"{API_ROOT}/models/{spelling}").status_code == expected, (who, spelling)
            for spelling in (_OPENAI_MODEL, _LISTED_AS[_OPENAI_MODEL]):
                assert client.get(f"{API_ROOT}/models/{spelling}").status_code == status.HTTP_200_OK, (who, spelling)
        finally:
            client.cookies.clear()
    for spelling in (_OPENAI_OTHER, _LISTED_AS[_OPENAI_OTHER]):
        withheld = client.get(f"{API_ROOT}/models/{spelling}", headers=master_key_header)
        assert withheld.status_code == status.HTTP_404_NOT_FOUND, withheld.text


def test_the_grouped_catalog_omits_an_unadvertised_model(client: TestClient, world: _World) -> None:
    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["beta_member"])
    try:
        response = client.get(f"{API_ROOT}/catalog/models")
        assert response.status_code == status.HTTP_200_OK, response.text
        selectors = {selector for model in response.json()["models"] for selector in model["selectors"]}
        assert _OPENAI_MODEL in selectors
        assert _OPENAI_OTHER not in selectors
    finally:
        client.cookies.clear()


def test_an_unadvertised_model_is_not_indexed_as_an_offering(
    client: TestClient, master_key_header: dict[str, str], world: _World
) -> None:
    """The short spellings are built from the deployment's view, which the withhold narrows too.

    Otherwise a pinned spelling could land on the cheapest offering of a model
    the deployment has switched off, and the request it rewrote would be refused.
    """
    from gateway.services import catalog as selectors

    bind_model_provider(client, HostedModelProvider("openai", models=_OPENAI_ADVERTISED))
    try:
        rebuilt = client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=master_key_header)
        assert rebuilt.status_code == status.HTTP_200_OK, rebuilt.text
        index = selectors.current_selector_index()
        assert _OPENAI_MODEL in index.full
        assert _OPENAI_OTHER not in index.full
    finally:
        selectors.reset_selector_index()


def test_a_hosted_port_failure_fails_the_read(client: TestClient, world: _World) -> None:
    """A catalog that hid the failure would list fewer models and flag them wrongly."""
    bind_model_provider(client, HostedModelProvider("mistral", error=RuntimeError("fleet store unreachable")))
    with pytest.raises(RuntimeError, match="fleet store unreachable"):
        _catalog_as(client, world, "alpha_member")


def test_an_identity_with_no_live_membership_is_not_shown_hosted_models(client: TestClient, world: _World) -> None:
    """The port is asked about an organization, and this caller has none."""
    port = HostedModelProvider("mistral")
    bind_model_provider(client, port)
    assert _catalog_as(client, world, "orphan") == set()
    assert port.asked_for == []


def test_an_offered_model_resolves_by_its_catalog_spellings_for_its_organization_alone(
    client: TestClient,
    master_key_header: dict[str, str],
    world: _World,
    db_session_factory: Callable[[], Session],
) -> None:
    """A BYO offering is reached by the catalog id and by the pinned spelling.

    Nebius spells DeepSeek's model ``deepseek-ai/DeepSeek-V4.1-Flash``, and
    nothing on the deployment serves it. Once alpha offers it on its own nebius
    key, alpha's callers reach it by every catalog spelling and resolution lands
    on the raw id the key's allow-list and pricing are keyed on; beta's callers
    and the deployment's own view are left alone, so a tenant's key never decides
    where another tenant's selector goes.
    """
    from typing import cast

    from fastapi import FastAPI

    from gateway.services import catalog as selectors
    from gateway.services.provider_kwargs import resolve_provider_selector

    raw = "nebius:deepseek-ai/DeepSeek-V4.1-Flash"
    session = db_session_factory()
    try:
        nebius = _byo_key(session, organization_id=world.alpha, provider="nebius")
        session.add(
            OrgProviderKeyModel(
                organization_id=world.alpha,
                org_provider_key_id=nebius,
                model="deepseek-ai/DeepSeek-V4.1-Flash",
                enabled=True,
            )
        )
        session.commit()
    finally:
        session.close()

    config = cast(FastAPI, client.app).state.config
    try:
        rebuilt = client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=master_key_header)
        assert rebuilt.status_code == status.HTTP_200_OK, rebuilt.text
        alpha_workspace = world.workspaces["alpha_one"]
        for spelling in ("deepseek/deepseek-v4.1-flash", "nebius:deepseek/deepseek-v4.1-flash"):
            resolved = resolve_provider_selector(config, spelling, workspace_id=alpha_workspace)
            assert (resolved.instance, resolved.model, resolved.alias) == (
                "nebius",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                spelling,
            ), spelling
            assert selectors.resolve_catalog_selector(spelling, workspace_id=world.workspaces["beta_one"]) is None
            assert selectors.resolve_catalog_selector(spelling) is None
        # The raw selector is never rewritten, for anyone.
        assert selectors.resolve_catalog_selector(raw, workspace_id=alpha_workspace) is None

        # The catalog tells alpha's admin the spellings in force, and the id resolves for them.
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
        try:
            detail = client.get(f"{API_ROOT}/catalog/models/deepseek/deepseek-v4.1-flash")
            assert detail.status_code == status.HTTP_200_OK, detail.text
            body = detail.json()
            assert body["selector"] == "deepseek/deepseek-v4.1-flash"
            assert body["resolves_to"] == raw
            offering = next(row for row in body["offerings"] if row["selector"] == raw)
            assert offering["short_selector"] == "nebius:deepseek/deepseek-v4.1-flash"
        finally:
            client.cookies.clear()
    finally:
        selectors.reset_selector_index()
