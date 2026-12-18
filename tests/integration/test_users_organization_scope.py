"""``/api/v1/users`` answers for the caller's organization and no other.

The router is deployment-wide and operator-only, which read as "so it may serve
every row" and did: ``list_users`` was an unfiltered select and the by-id routes
looked a user up by primary key alone, so an operator acting in one organization
read, re-budgeted and soft-deleted another's people, and ``POST /api/v1/keys``
took whatever ``user_id`` it was handed. ``/api/v1/keys`` had already settled the
same question the other way (otari#817), so the gap was between two routers
rather than in either one (otari-ai#2108).

``users`` carries no organization column, and could not: one identity's
attribution row serves every organization that person belongs to, and membership
is many-to-many. So the scope is derived, and this suite is written against the
derivation rather than against one route: a user is in reach through a key,
through usage, or through a roster row, and a user in reach of nothing anywhere
is shared.

Every assertion names the row that must be absent rather than counting what came
back, for the reason ``test_organization_usage_scope`` gives: a count matches by
accident, and "beta's user is not in this response" does not.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, Workspace
from gateway.models.tenancy import User as TenancyUser
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.repositories.users_repository import DEFAULT_USER_ID
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token

# The request-plane ids this suite reasons about. Each names the join that puts
# it in reach, so a failure says which half of the derivation broke.
ALPHA_KEYED = "alpha-ci-bot"
ALPHA_SPENDER = "alpha-retired-bot"
BETA_KEYED = "beta-ci-bot"
UNATTACHED = "just-created-bot"
ALPHA_RETIRED = "alpha-retired-spender"
BETA_RETIRED = "beta-retired-spender"


@dataclass
class _World:
    alpha: uuid.UUID
    beta: uuid.UUID
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)
    # The attribution row each identity bills through: its UUID as a string,
    # which is the only thing joining the roster to ``users``.
    attribution: dict[str, str] = field(default_factory=dict)


def _operator(
    session: Session,
    *,
    email: str,
    organization_ids: tuple[uuid.UUID, ...],
) -> tuple[str, str]:
    """A superuser with a live session, on the roster of each organization given.

    Superuser because every route here is behind ``require_deployment_operator``:
    the question this suite asks is what a deployment operator sees, not whether
    a tenant may reach the router at all.

    Several organizations rather than one is not a curiosity: it is the case a
    ``users.organization_id`` column could not have represented, so the roster
    join has to answer it in each of them.
    """
    person = TenancyUser(
        email=email,
        full_name=email.split("@")[0].title(),
        active_organization_id=organization_ids[0],
        is_superuser=True,
    )
    session.add(person)
    session.commit()
    session.refresh(person)

    for organization_id in organization_ids:
        session.add(
            OrganizationMember(
                organization_id=organization_id,
                user_id=person.id,
                role="owner",
                status="active",
            )
        )
    # The attribution row the roster names. Written here rather than through the
    # service, so the suite states the join it is testing.
    session.add(User(user_id=str(person.id), alias=email))

    token = f"otari-sess-{email}"
    session.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=person.id,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=12),
        )
    )
    session.commit()
    return str(person.id), token


@pytest.fixture
def world(client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]) -> _World:
    """Two tenants, a user reachable by each join, and one reachable by none."""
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

        session.add_all(
            [
                User(user_id=ALPHA_KEYED, alias="Alpha CI"),
                User(user_id=ALPHA_SPENDER, alias="Alpha retired"),
                User(user_id=BETA_KEYED, alias="Beta CI"),
                User(user_id=UNATTACHED, alias="Just created"),
            ]
        )
        session.commit()

        # Reach by key, and the two keys here are service keys because an end
        # user is in reach through its owner's service key alone.
        session.add_all(
            [
                APIKey(
                    id=str(uuid.uuid4()),
                    workspace_id=alpha_one.id,
                    key_hash=f"hash-{ALPHA_KEYED}",
                    key_prefix="gw-alpha",
                    user_id=ALPHA_KEYED,
                    is_service_key=True,
                ),
                APIKey(
                    id=str(uuid.uuid4()),
                    workspace_id=beta_one.id,
                    key_hash=f"hash-{BETA_KEYED}",
                    key_prefix="gw-beta",
                    user_id=BETA_KEYED,
                    is_service_key=True,
                ),
            ]
        )
        # Reach by usage alone: every key this owner had is gone, and the spend
        # a budget is enforcing against is not.
        session.add(
            UsageLog(
                id=str(uuid.uuid4()),
                workspace_id=alpha_one.id,
                user_id=ALPHA_SPENDER,
                model="m",
                provider="p",
                endpoint="/v1/chat/completions",
                source="gateway",
                status="success",
                total_tokens=10,
                timestamp=datetime.now(UTC),
            )
        )
        session.commit()

        built = _World(alpha=alpha.id, beta=beta.id)
        built.workspaces = {"alpha_one": alpha_one.id, "beta_one": beta_one.id}
        people = {
            "alpha_operator": _operator(session, email="op@alpha.test", organization_ids=(alpha.id,)),
            "beta_operator": _operator(session, email="op@beta.test", organization_ids=(beta.id,)),
            # The multi-org case: one identity, one attribution row, two rosters.
            "consultant": _operator(session, email="both@example.test", organization_ids=(alpha.id, beta.id)),
        }
        built.attribution = {name: attribution for name, (attribution, _) in people.items()}
        built.sessions = {name: token for name, (_, token) in people.items()}
        return built
    finally:
        session.close()


def _listed(client: TestClient, world: _World, who: str) -> set[str]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.get(f"{API_ROOT}/users?limit=1000")
        assert response.status_code == status.HTTP_200_OK, response.text
        return {row["user_id"] for row in response.json()}
    finally:
        client.cookies.clear()


def _request(client: TestClient, world: _World, who: str, method: str, path: str, **kwargs: object) -> int:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.request(method, path, **kwargs).status_code  # type: ignore[arg-type]
    finally:
        client.cookies.clear()


# =============================================================================
# What the list answers
# =============================================================================


def test_an_operator_lists_the_users_their_own_organization_can_name(client: TestClient, world: _World) -> None:
    listed = _listed(client, world, "alpha_operator")
    assert ALPHA_KEYED in listed
    assert ALPHA_SPENDER in listed, "usage is a join too: a revoked key must not hide a ledger"
    assert world.attribution["alpha_operator"] in listed, "a member with no key is still their organization's"


def test_an_operator_lists_no_other_organizations_people(client: TestClient, world: _World) -> None:
    """The claim the whole change rests on, stated on its own."""
    listed = _listed(client, world, "alpha_operator")
    assert BETA_KEYED not in listed
    assert world.attribution["beta_operator"] not in listed


def test_a_user_reachable_from_nowhere_is_shared_rather_than_hidden(client: TestClient, world: _World) -> None:
    """Otherwise a just-created user is invisible on the page that budgets it.

    It is also what keeps the shared ``default`` owner listed, which every key
    minted with no owner bills through.
    """
    assert UNATTACHED in _listed(client, world, "alpha_operator")
    assert UNATTACHED in _listed(client, world, "beta_operator")


def test_an_end_user_belongs_to_its_owners_organization_before_it_spends(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """An end user with no usage yet has no join of its own, and is still not shared."""
    session = db_session_factory()
    try:
        session.add(User(user_id="eu_alpha_customer", parent_user_id=ALPHA_KEYED, external_id="customer"))
        session.commit()
    finally:
        session.close()

    assert "eu_alpha_customer" in _listed(client, world, "alpha_operator")
    assert "eu_alpha_customer" not in _listed(client, world, "beta_operator")


def test_a_count_of_an_owners_end_users_counts_only_in_the_owners_organization(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """``include_total`` is how a service sizes its end users in one call, so it is scoped like the page.

    A count is the one assertion here that has to be a number. The beta side is
    what makes it mean something: beta's operator naming alpha's owner must get
    zero, not alpha's figure.
    """
    session = db_session_factory()
    try:
        session.add_all(
            [User(user_id=f"eu_alpha_{n}", parent_user_id=ALPHA_KEYED, external_id=f"customer-{n}") for n in range(3)]
        )
        session.add(User(user_id="eu_beta_0", parent_user_id=BETA_KEYED, external_id="customer-0"))
        session.commit()
    finally:
        session.close()

    def total(who: str, owner: str) -> str:
        client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
        try:
            response = client.get(
                f"{API_ROOT}/users", params={"parent_user_id": owner, "limit": 1, "include_total": True}
            )
            assert response.status_code == status.HTTP_200_OK, response.text
            return response.headers["Otari-Total-Count"]
        finally:
            client.cookies.clear()

    assert total("alpha_operator", ALPHA_KEYED) == "3"
    assert total("beta_operator", BETA_KEYED) == "1"
    assert total("beta_operator", ALPHA_KEYED) == "0"
    assert total("alpha_operator", BETA_KEYED) == "0"


def test_an_end_user_of_the_shared_default_owner_stays_in_one_organization(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """An end user belongs to its owner's organization, and only a service key creates one.

    Keys minted with no owner bill the shared ``default`` user, so that user
    holds a key in every organization that has minted one. Membership follows
    the key that creates end users, not every key its owner happens to hold, or
    beta's end users would be listed in alpha because alpha also keys ``default``.
    """
    session = db_session_factory()
    try:
        session.add(
            APIKey(
                id=str(uuid.uuid4()),
                workspace_id=world.workspaces["alpha_one"],
                key_hash="hash-alpha-default",
                key_prefix="gw-alpha-def",
                user_id=DEFAULT_USER_ID,
            )
        )
        session.add(
            APIKey(
                id=str(uuid.uuid4()),
                workspace_id=world.workspaces["beta_one"],
                key_hash="hash-beta-default",
                key_prefix="gw-beta-def",
                user_id=DEFAULT_USER_ID,
                is_service_key=True,
            )
        )
        session.add(User(user_id="eu_beta_customer", parent_user_id=DEFAULT_USER_ID, external_id="customer"))
        session.commit()
    finally:
        session.close()

    assert "eu_beta_customer" in _listed(client, world, "beta_operator")
    assert "eu_beta_customer" not in _listed(client, world, "alpha_operator")
    assert (
        _request(client, world, "alpha_operator", "GET", f"{API_ROOT}/users/eu_beta_customer")
        == status.HTTP_404_NOT_FOUND
    )


def test_one_identity_is_listed_in_every_organization_it_belongs_to(client: TestClient, world: _World) -> None:
    """The case a single ``users.organization_id`` column could not have held.

    One attribution row serves the consultant in both tenants, so a scope that
    picked one organization for the row would have hidden them in the other.
    """
    consultant = world.attribution["consultant"]
    assert consultant in _listed(client, world, "alpha_operator")
    assert consultant in _listed(client, world, "beta_operator")


def test_one_identitys_usage_history_holds_only_the_callers_organizations_rows(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    consultant = world.attribution["consultant"]
    with db_session_factory() as session:
        session.add_all(
            [
                UsageLog(
                    id=str(uuid.uuid4()),
                    workspace_id=world.workspaces[workspace],
                    user_id=consultant,
                    model=model,
                    provider="p",
                    endpoint="/v1/chat/completions",
                    source="gateway",
                    status="success",
                    total_tokens=10,
                    timestamp=datetime.now(UTC),
                )
                for workspace, model in (("alpha_one", "alpha-model"), ("beta_one", "beta-model"))
            ]
        )
        session.commit()

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_operator"])
    try:
        response = client.get(f"{API_ROOT}/users/{consultant}/usage")
    finally:
        client.cookies.clear()

    assert response.status_code == status.HTTP_200_OK, response.text
    models = {row["model"] for row in response.json()}
    assert "alpha-model" in models
    assert "beta-model" not in models


def test_a_header_master_key_acts_in_the_default_organization(
    client: TestClient, world: _World, master_key_header: dict[str, str]
) -> None:
    """The deployment credential is scoped too, which is a real narrowing.

    A header master key names nobody, so it resolves the bootstrap operator and
    acts in the *default* organization rather than in all of them. That is the
    rule ``/api/v1/keys`` already follows (otari#817) and the reason this router
    now matches it, but it means the master key alone no longer administers a
    user in a tenant it did not provision: that is a session's to do, after
    switching into the organization.
    """
    response = client.get(f"{API_ROOT}/users?limit=1000", headers=master_key_header)
    assert response.status_code == status.HTTP_200_OK, response.text
    listed = {row["user_id"] for row in response.json()}

    assert ALPHA_KEYED not in listed
    assert BETA_KEYED not in listed
    # Shared, so the credential that mints the first key can still see its owner.
    assert UNATTACHED in listed


# =============================================================================
# The by-id routes answer 404 outside the scope
# =============================================================================


@pytest.mark.parametrize(
    ("method", "suffix", "body"),
    [
        ("GET", "", None),
        ("PATCH", "", {"alias": "renamed"}),
        ("DELETE", "", None),
        ("GET", "/usage", None),
    ],
)
def test_every_by_id_route_refuses_another_organizations_user(
    client: TestClient, world: _World, method: str, suffix: str, body: dict[str, str] | None
) -> None:
    """Parametrized because a scope applied to the read and forgotten on the
    write would leave an operator able to block or re-budget a tenant they
    cannot see."""
    kwargs = {"json": body} if body is not None else {}
    assert (
        _request(client, world, "alpha_operator", method, f"{API_ROOT}/users/{BETA_KEYED}{suffix}", **kwargs)
        == status.HTTP_404_NOT_FOUND
    )


def test_the_same_routes_still_serve_the_callers_own_user(client: TestClient, world: _World) -> None:
    """The control: 404 has to mean out of scope, not broken."""
    assert _request(client, world, "alpha_operator", "GET", f"{API_ROOT}/users/{ALPHA_KEYED}") == status.HTTP_200_OK
    assert _request(client, world, "beta_operator", "GET", f"{API_ROOT}/users/{BETA_KEYED}") == status.HTTP_200_OK


# =============================================================================
# The write side
# =============================================================================


def test_a_key_cannot_be_minted_for_another_organizations_owner(client: TestClient, world: _World) -> None:
    """Scoping the read alone would leave the owner nameable by a client.

    The refusal is the 404 an unknown id gets, so it reports no more than the
    list does about which ids the other tenant holds.
    """
    assert (
        _request(
            client,
            world,
            "alpha_operator",
            "POST",
            f"{API_ROOT}/keys",
            json={"user_id": BETA_KEYED, "workspace_id": str(world.workspaces["alpha_one"])},
        )
        == status.HTTP_404_NOT_FOUND
    )


def test_a_key_for_an_owner_in_scope_or_a_new_id_still_mints(client: TestClient, world: _World) -> None:
    for owner in (ALPHA_KEYED, UNATTACHED, "brand-new-bot"):
        assert (
            _request(
                client,
                world,
                "alpha_operator",
                "POST",
                f"{API_ROOT}/keys",
                json={"user_id": owner, "workspace_id": str(world.workspaces["alpha_one"])},
            )
            == status.HTTP_200_OK
        ), owner


def test_recreating_a_user_does_not_revive_another_organizations_deleted_user(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A soft-deleted row is the one ``POST /users`` restores, and it restores it with its spend zeroed.

    ``beta-retired-spender`` is in reach of Beta alone, through the key it still
    holds there. So an operator acting in Alpha naming that id must not find it,
    and the 404 is what every by-id route already answers for it: the create
    reports no more about which ids another tenant holds than they do.
    """
    session = db_session_factory()
    try:
        session.add(
            User(
                user_id=BETA_RETIRED,
                alias="Beta retired",
                spend=40,
                deleted_at=datetime.now(UTC),
            )
        )
        session.add(
            APIKey(
                id=str(uuid.uuid4()),
                workspace_id=world.workspaces["beta_one"],
                key_hash=f"hash-{BETA_RETIRED}",
                key_prefix="gw-beta",
                user_id=BETA_RETIRED,
            )
        )
        session.commit()
    finally:
        session.close()

    revived = _request(
        client, world, "alpha_operator", "POST", f"{API_ROOT}/users", json={"user_id": BETA_RETIRED, "alias": "x"}
    )
    assert revived == status.HTTP_404_NOT_FOUND

    session = db_session_factory()
    try:
        stored = session.get(User, BETA_RETIRED)
        assert stored is not None
        assert stored.deleted_at is not None, "the deleted user is still deleted"
        assert stored.alias == "Beta retired", "and nothing about it was rewritten"
        assert stored.spend == 40, "still owing what its budget enforces"
    finally:
        session.close()


def test_the_users_own_organization_still_recreates_it(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The control: 404 has to mean out of scope, not that a recreate stopped working."""
    session = db_session_factory()
    try:
        session.add(User(user_id=ALPHA_RETIRED, alias="Alpha retired", spend=12, deleted_at=datetime.now(UTC)))
        session.add(
            APIKey(
                id=str(uuid.uuid4()),
                workspace_id=world.workspaces["alpha_one"],
                key_hash=f"hash-{ALPHA_RETIRED}",
                key_prefix="gw-alpha",
                user_id=ALPHA_RETIRED,
            )
        )
        session.commit()
    finally:
        session.close()

    revived = _request(client, world, "alpha_operator", "POST", f"{API_ROOT}/users", json={"user_id": ALPHA_RETIRED})
    assert revived == status.HTTP_200_OK

    session = db_session_factory()
    try:
        stored = session.get(User, ALPHA_RETIRED)
        assert stored is not None
        assert stored.deleted_at is None
        assert stored.spend == 0, "a recreated user starts its budget over"
    finally:
        session.close()
