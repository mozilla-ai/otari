"""A workspace member keeps their spend ceilings, and what they spent, when removed and added back."""

from collections.abc import Callable
from decimal import Decimal
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from _roster_support import SeedMember
from gateway.core.config import API_ROOT
from gateway.models.budgets import ScopedBudget
from gateway.models.tenancy import User as TenancyUser
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME


def _ok(response: Any) -> Any:
    assert response.status_code in (200, 201), response.text
    return response.json()


def _workspace_with_member(client: TestClient, master: dict[str, str], seed_member: SeedMember) -> tuple[str, str, str]:
    """A workspace holding Bob as a plain member: its ID, Bob's user ID and his membership ID."""
    workspace_id = _ok(client.post(f"{API_ROOT}/workspaces", json={"name": "team"}, headers=master))["id"]
    bob = seed_member(email="bob@example.com", role="member")
    added = _ok(client.post(f"{API_ROOT}/workspaces/{workspace_id}/members/{bob.user_id}?role=member", headers=master))
    return workspace_id, str(bob.user_id), str(added["id"])


def _org_budget(client: TestClient, master: dict[str, str]) -> str:
    body = {"name": "cap", "max_budget": 1}
    return str(_ok(client.post(f"{API_ROOT}/organizations/me/budgets", json=body, headers=master))["budget_id"])


def _policy(client: TestClient, master: dict[str, str], workspace_id: str, budget_id: str) -> None:
    _ok(
        client.post(
            f"{API_ROOT}/workspaces/{workspace_id}/member-budget-policies",
            json={"budget_id": budget_id},
            headers=master,
        )
    )


def _ceilings_on(client: TestClient, master: dict[str, str], scope_id: str) -> list[dict[str, Any]]:
    rows = _ok(client.get(f"{API_ROOT}/organizations/me/spend-ceilings", headers=master))["data"]
    return [row for row in rows if row["scope_type"] == "workspace_member" and row["scope_id"] == scope_id]


def _membership_id(client: TestClient, master: dict[str, str], workspace_id: str, user_id: str) -> str | None:
    members = _ok(client.get(f"{API_ROOT}/workspaces/{workspace_id}/members", headers=master))["data"]
    found = [member for member in members if str(member["user_id"]) == user_id]
    return str(found[0]["id"]) if found else None


def _workspace_admin_removes_and_adds_back(
    client: TestClient,
    master: dict[str, str],
    signed_in_member: Callable[..., TenancyUser],
    workspace_id: str,
    target_user_id: str,
) -> None:
    """A workspace admin who manages nothing at the organization removes a member and adds them back."""
    wendy_id = signed_in_member(email="wendy@example.com", role="member").id
    _ok(client.post(f"{API_ROOT}/workspaces/{workspace_id}/members/{wendy_id}?role=admin", headers=master))
    # The cookie now speaks for Wendy; a request with no header credential uses it.
    assert client.delete(f"{API_ROOT}/workspaces/{workspace_id}/members/{target_user_id}").status_code == 200
    assert client.post(f"{API_ROOT}/workspaces/{workspace_id}/members/{target_user_id}?role=member").status_code == 201
    client.cookies.clear()


def test_a_ceiling_the_organization_set_on_a_member_stays_when_they_are_removed_and_added_back(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
    signed_in_member: Callable[..., TenancyUser],
) -> None:
    workspace_id, bob_id, bob_membership = _workspace_with_member(client, master_key_header, seed_member)
    budget_id = _org_budget(client, master_key_header)
    _ok(
        client.post(
            f"{API_ROOT}/organizations/me/spend-ceilings",
            json={"budget_id": budget_id, "scope_type": "workspace_member", "scope_id": bob_membership},
            headers=master_key_header,
        )
    )

    _workspace_admin_removes_and_adds_back(client, master_key_header, signed_in_member, workspace_id, bob_id)

    current = _membership_id(client, master_key_header, workspace_id, bob_id)
    assert current == bob_membership
    assert _ceilings_on(client, master_key_header, current), "Bob is back in the workspace with no ceiling"


def test_what_a_member_spent_against_their_ceiling_stays_when_they_are_removed_and_added_back(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
    signed_in_member: Callable[..., TenancyUser],
    db_session: Session,
) -> None:
    """The workspace's member policy does not hand a returning member a fresh ceiling with nothing spent."""
    workspace_id, bob_id, bob_membership = _workspace_with_member(client, master_key_header, seed_member)
    _policy(client, master_key_header, workspace_id, _org_budget(client, master_key_header))
    [ceiling] = _ceilings_on(client, master_key_header, bob_membership)
    row = db_session.get(ScopedBudget, ceiling["id"])
    assert row is not None
    row.current_spend = Decimal("1")
    db_session.commit()

    _workspace_admin_removes_and_adds_back(client, master_key_header, signed_in_member, workspace_id, bob_id)

    current = _membership_id(client, master_key_header, workspace_id, bob_id)
    assert current is not None
    [after] = _ceilings_on(client, master_key_header, current)
    assert after["id"] == ceiling["id"]
    assert after["current_spend"] >= 1, "Bob's allowance was refilled"


def test_an_organization_admin_can_still_remove_a_member_and_manage_the_ceiling_they_leave(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
) -> None:
    """The removed member is gone from the workspace, and the ceiling they leave is listed and deletable."""
    workspace_id, bob_id, bob_membership = _workspace_with_member(client, master_key_header, seed_member)
    _policy(client, master_key_header, workspace_id, _org_budget(client, master_key_header))

    _ok(client.delete(f"{API_ROOT}/workspaces/{workspace_id}/members/{bob_id}", headers=master_key_header))

    assert _membership_id(client, master_key_header, workspace_id, bob_id) is None
    [kept] = _ceilings_on(client, master_key_header, bob_membership)
    _ok(client.delete(f"{API_ROOT}/organizations/me/spend-ceilings/{kept['id']}", headers=master_key_header))
    assert _ceilings_on(client, master_key_header, bob_membership) == []


def test_a_new_member_gets_the_policy_ceiling_with_nothing_spent(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
    db_session: Session,
) -> None:
    workspace_id, _bob_id, bob_membership = _workspace_with_member(client, master_key_header, seed_member)
    _policy(client, master_key_header, workspace_id, _org_budget(client, master_key_header))
    [bobs] = _ceilings_on(client, master_key_header, bob_membership)
    row = db_session.get(ScopedBudget, bobs["id"])
    assert row is not None
    row.current_spend = Decimal("1")
    db_session.commit()

    carol = seed_member(email="carol@example.com", role="member")
    added = _ok(
        client.post(
            f"{API_ROOT}/workspaces/{workspace_id}/members/{carol.user_id}?role=member", headers=master_key_header
        )
    )

    assert str(added["id"]) != bob_membership
    [carols] = _ceilings_on(client, master_key_header, str(added["id"]))
    assert carols["budget_id"] == bobs["budget_id"]
    assert carols["current_spend"] == 0


def test_deleting_the_workspace_deletes_a_removed_members_ceiling(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
    db_session: Session,
) -> None:
    workspace_id, bob_id, bob_membership = _workspace_with_member(client, master_key_header, seed_member)
    budget_id = _org_budget(client, master_key_header)
    _policy(client, master_key_header, workspace_id, budget_id)
    _ok(client.delete(f"{API_ROOT}/workspaces/{workspace_id}/members/{bob_id}", headers=master_key_header))

    _ok(client.delete(f"{API_ROOT}/workspaces/{workspace_id}", headers=master_key_header))

    left = db_session.scalar(
        select(func.count()).select_from(ScopedBudget).where(ScopedBudget.scope_id == bob_membership)
    )
    assert left == 0
    # Nothing left names the budget, so it can go.
    _ok(client.delete(f"{API_ROOT}/organizations/me/budgets/{budget_id}", headers=master_key_header))


def test_deleting_an_account_deletes_the_ceilings_on_its_memberships(
    client: TestClient,
    master_key_header: dict[str, str],
    signed_in_member: Callable[..., TenancyUser],
    db_session: Session,
) -> None:
    """Both the membership the person holds and the one kept from a removal go with the account."""
    bob_id = str(signed_in_member(email="bob@example.com", role="member").id)
    bob_session = client.cookies.get(SESSION_COOKIE_NAME)
    client.cookies.clear()
    budget_id = _org_budget(client, master_key_header)
    memberships = []
    for name in ("kept", "left"):
        workspace_id = _ok(client.post(f"{API_ROOT}/workspaces", json={"name": name}, headers=master_key_header))["id"]
        added = _ok(
            client.post(f"{API_ROOT}/workspaces/{workspace_id}/members/{bob_id}?role=member", headers=master_key_header)
        )
        memberships.append(str(added["id"]))
        _ok(
            client.post(
                f"{API_ROOT}/organizations/me/spend-ceilings",
                json={"budget_id": budget_id, "scope_type": "workspace_member", "scope_id": str(added["id"])},
                headers=master_key_header,
            )
        )
    _ok(client.delete(f"{API_ROOT}/workspaces/{workspace_id}/members/{bob_id}", headers=master_key_header))

    assert bob_session is not None
    client.cookies.set(SESSION_COOKIE_NAME, bob_session)
    deleted = client.request("DELETE", f"{API_ROOT}/auth/account", json={"confirm_email": "bob@example.com"})
    assert deleted.status_code == 204, deleted.text
    client.cookies.clear()

    left = db_session.scalar(
        select(func.count()).select_from(ScopedBudget).where(ScopedBudget.scope_id.in_(memberships))
    )
    assert left == 0
    _ok(client.delete(f"{API_ROOT}/organizations/me/budgets/{budget_id}", headers=master_key_header))
