"""The audit log answers who changed what, through the API, to the people allowed to ask."""

import asyncio
import csv
import io
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from _roster_support import operator_organization_id
from gateway.api.deps.audit import build_audit_service
from gateway.core.change_audit import ChangeActor, set_change_actor
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.audit import AuditEvent
from gateway.models.tenancy import (
    DashboardSession,
    Organization,
    OrganizationMember,
    WorkspaceUpdate,
)
from gateway.models.tenancy import (
    User as TenancyUser,
)
from gateway.repositories.tenancy import WorkspaceRepository
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.tenancy import WorkspaceService

from .conftest import _to_async_url
from .tenancy_helpers import membership_writes

EVENTS = f"{API_ROOT}/organizations/me/audit-events"
ADMIN = "audit-admin@example.com"
MEMBER = "audit-member@example.com"


def _ok(response: Any) -> Any:
    assert response.status_code in (200, 201), response.text
    return response.json()


def test_a_keys_creation_rename_and_revocation_are_listed_newest_first(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    organization_id = operator_organization_id(client, master_key_header)
    key = _ok(client.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master_key_header))
    _ok(client.patch(f"{API_ROOT}/keys/{key['id']}", json={"key_name": "renamed"}, headers=master_key_header))
    assert client.delete(f"{API_ROOT}/keys/{key['id']}", headers=master_key_header).status_code == 204

    page = _ok(
        client.get(EVENTS, params={"resource_type": "api_keys", "resource_id": key["id"]}, headers=master_key_header)
    )

    deleted, renamed, created = page["data"]
    assert [deleted["action"], renamed["action"], created["action"]] == ["delete", "update", "create"]
    assert created["changes"]["key_name"] == {"old": None, "new": "app"}
    assert created["changes"]["key_hash"] == {"old": None, "new": "<set>"}
    assert renamed["changes"] == {"key_name": {"old": "app", "new": "renamed"}}
    assert deleted["changes"]["key_name"] == {"old": "renamed", "new": None}
    assert {event["organization_id"] for event in page["data"]} == {str(organization_id)}
    assert {event["actor"]["kind"] for event in page["data"]} == {"master_key"}


def test_a_page_hands_back_a_cursor_to_the_next_older_page(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    created_ids = [
        _ok(client.post(f"{API_ROOT}/keys", json={"key_name": name}, headers=master_key_header))["id"]
        for name in ("one", "two", "three")
    ]

    first = _ok(client.get(EVENTS, params={"resource_type": "api_keys", "limit": 2}, headers=master_key_header))
    rest = _ok(
        client.get(
            EVENTS,
            params={"resource_type": "api_keys", "limit": 2, "cursor": first["next_cursor"]},
            headers=master_key_header,
        )
    )

    assert len(first["data"]) == 2
    assert first["next_cursor"] is not None
    assert len(rest["data"]) >= 1
    assert [e["id"] for e in rest["data"]] < [e["id"] for e in first["data"]]
    assert not {e["id"] for e in rest["data"]} & {e["id"] for e in first["data"]}
    combined_resource_ids = [e["resource_id"] for e in first["data"] + rest["data"] if e["action"] == "create"]
    assert [rid for rid in combined_resource_ids if rid in created_ids] == list(reversed(created_ids))


def test_a_change_made_through_a_dashboard_session_names_the_person(
    client: TestClient, master_key_header: dict[str, str], signed_in_member: Callable[..., TenancyUser]
) -> None:
    admin = signed_in_member(email=ADMIN, role="admin")
    budget = _ok(client.post(f"{API_ROOT}/organizations/me/budgets", json={"name": "team", "max_budget": 10}))

    page = _ok(client.get(EVENTS, params={"resource_type": "budgets", "resource_id": budget["budget_id"]}))

    [created] = page["data"]
    assert created["action"] == "create"
    assert created["actor"] == {"kind": "session", "user_id": str(admin.id), "email": ADMIN, "key_id": None}
    assert float(created["changes"]["max_budget"]["new"]) == 10


def test_a_member_who_does_not_manage_the_organization_is_refused(
    client: TestClient, master_key_header: dict[str, str], signed_in_member: Callable[..., TenancyUser]
) -> None:
    operator_organization_id(client, master_key_header)
    signed_in_member(email=MEMBER, role="member")

    assert client.get(EVENTS).status_code == 403
    assert client.get(f"{EVENTS}/export").status_code == 403
    assert client.get(f"{API_ROOT}/admin/audit-events").status_code == 404


def test_the_export_is_csv_with_one_row_per_event(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _ok(client.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master_key_header))

    response = client.get(
        f"{EVENTS}/export", params={"resource_type": "api_keys", "resource_id": key["id"]}, headers=master_key_header
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [row["action"] for row in rows] == ["create"]
    assert rows[0]["resource_id"] == key["id"]


def test_the_operator_lists_every_organizations_events(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _ok(client.post(f"{API_ROOT}/keys", json={"key_name": "app"}, headers=master_key_header))

    page = _ok(
        client.get(
            f"{API_ROOT}/admin/audit-events",
            params={"resource_type": "api_keys", "resource_id": key["id"]},
            headers=master_key_header,
        )
    )

    assert [event["action"] for event in page["data"]] == ["create"]


@pytest.mark.asyncio
async def test_retention_deletes_only_events_older_than_the_cutoff(async_db: AsyncSession) -> None:
    now = datetime.now(UTC)
    for age, resource_id in ((timedelta(days=500), "old"), (timedelta(days=1), "recent")):
        async_db.add(
            AuditEvent(
                occurred_at=now - age,
                actor_kind="system",
                resource_type="api_keys",
                resource_id=resource_id,
                action="update",
                changes={},
            )
        )
    await async_db.commit()

    removed = await build_audit_service(UnitOfWork(async_db)).purge(before=now - timedelta(days=400), batch=10)

    left = (await async_db.execute(select(AuditEvent.resource_id))).scalars().all()
    assert removed == 1
    assert left == ["recent"]


def test_filters_narrow_by_workspace_actor_and_time_and_refuse_naive_times(
    client: TestClient, master_key_header: dict[str, str], signed_in_member: Callable[..., TenancyUser]
) -> None:
    admin = signed_in_member(email=ADMIN, role="admin")
    before = datetime.now(UTC) - timedelta(seconds=1)
    budget = _ok(client.post(f"{API_ROOT}/organizations/me/budgets", json={"name": "team", "max_budget": 10}))
    after = datetime.now(UTC) + timedelta(seconds=1)
    workspace_id = uuid.uuid4()

    by_actor = _ok(
        client.get(
            EVENTS,
            params={
                "resource_type": "budgets",
                "resource_id": budget["budget_id"],
                "actor_user_id": str(admin.id),
                "since": before.isoformat(),
                "until": after.isoformat(),
            },
        )
    )
    assert [event["resource_id"] for event in by_actor["data"]] == [budget["budget_id"]]
    for excluding in ({"actor_user_id": str(uuid.uuid4())}, {"since": after.isoformat()}):
        params = {"resource_type": "budgets", "resource_id": budget["budget_id"], **excluding}
        assert _ok(client.get(EVENTS, params=params))["data"] == [], excluding

    by_other_workspace = _ok(client.get(EVENTS, params={"resource_type": "budgets", "workspace_id": str(workspace_id)}))
    assert by_other_workspace["data"] == []

    before_all = _ok(
        client.get(
            EVENTS,
            params={"resource_type": "budgets", "resource_id": budget["budget_id"], "until": before.isoformat()},
        )
    )
    assert before_all["data"] == []

    assert client.get(EVENTS, params={"since": "2026-12-17T10:00:00"}).status_code == 422
    assert client.get(EVENTS, params={"until": "2026-12-17T10:00:00"}).status_code == 422


def test_organization_admins_cannot_read_another_organizations_events_and_operator_can_filter_by_org(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    org_a = operator_organization_id(client, master_key_header)
    key_a = _ok(client.post(f"{API_ROOT}/keys", json={"key_name": "org-a-key"}, headers=master_key_header))

    org_b = Organization(name="Other Org", slug=f"other-{uuid.uuid4().hex[:8]}")
    admin_b = TenancyUser(
        email="other-admin@example.com",
        is_active=True,
        email_verified_at=datetime.now(UTC),
    )
    db_session.add_all([org_b, admin_b])
    db_session.flush()
    admin_b.active_organization_id = org_b.id
    db_session.add(OrganizationMember(organization_id=org_b.id, user_id=admin_b.id, role="admin", status="active"))
    event_b = AuditEvent(
        occurred_at=datetime.now(UTC),
        organization_id=org_b.id,
        actor_kind="system",
        resource_type="api_keys",
        resource_id="org-b-key",
        action="create",
        changes={},
    )
    token = f"session-{uuid.uuid4().hex}"
    db_session.add_all(
        [
            event_b,
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=admin_b.id,
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            ),
        ]
    )
    db_session.commit()

    client.cookies.set(SESSION_COOKIE_NAME, token)
    all_b = _ok(client.get(EVENTS))
    assert {event["organization_id"] for event in all_b["data"]} == {str(org_b.id)}
    assert key_a["id"] not in {event["resource_id"] for event in all_b["data"]}
    page_b = _ok(client.get(EVENTS, params={"resource_type": "api_keys"}))
    assert [event["resource_id"] for event in page_b["data"]] == ["org-b-key"]
    client.cookies.clear()

    admin_page = _ok(
        client.get(
            f"{API_ROOT}/admin/audit-events",
            params={"organization_id": str(org_a), "resource_type": "api_keys", "resource_id": key_a["id"]},
            headers=master_key_header,
        )
    )
    assert [event["organization_id"] for event in admin_page["data"]] == [str(org_a)]

    admin_export = client.get(
        f"{API_ROOT}/admin/audit-events/export",
        params={"organization_id": str(org_b.id), "resource_type": "api_keys"},
        headers=master_key_header,
    )
    assert admin_export.status_code == 200, admin_export.text
    rows = list(csv.DictReader(io.StringIO(admin_export.text)))
    assert [row["resource_id"] for row in rows] == ["org-b-key"]


def test_organization_invitation_create_and_cancel_are_audited_without_token_hash(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    invited = _ok(
        client.post(
            f"{API_ROOT}/organizations/me/member-invitations",
            json={"email": "invitee@example.com", "role": "member"},
            headers=master_key_header,
        )
    )
    invitation_id = invited["invitation"]["id"]
    assert (
        client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}", headers=master_key_header
        ).status_code
        == 204
    )

    page = _ok(
        client.get(
            EVENTS,
            params={"resource_type": "organization_invitation", "resource_id": invitation_id},
            headers=master_key_header,
        )
    )

    deleted, created = page["data"]
    assert [deleted["action"], created["action"]] == ["delete", "create"]
    assert created["changes"]["email"] == {"old": None, "new": "invitee@example.com"}
    assert "token_hash" not in created["changes"]
    assert "token_hash" not in deleted["changes"]


def test_declining_an_invitation_leaves_no_audit_event(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    from gateway.models.organizations import OrganizationInvitation

    invited = _ok(
        client.post(
            f"{API_ROOT}/organizations/me/member-invitations",
            json={"email": "decliner@example.com", "role": "member"},
            headers=master_key_header,
        )
    )
    invitation_id = invited["invitation"]["id"]
    row = db_session.get(OrganizationInvitation, uuid.UUID(invitation_id))
    assert row is not None
    row.declined_at = datetime.now(UTC)
    db_session.commit()

    page = _ok(
        client.get(
            EVENTS,
            params={"resource_type": "organization_invitation", "resource_id": invitation_id},
            headers=master_key_header,
        )
    )
    assert [event["action"] for event in page["data"]] == ["create"]
    assert "declined_at" not in page["data"][0]["changes"]


def test_deleted_actor_account_keeps_user_id_and_clears_email(
    client: TestClient,
    master_key_header: dict[str, str],
    signed_in_member: Callable[..., TenancyUser],
    db_session: Session,
) -> None:
    admin = signed_in_member(email=ADMIN, role="admin")
    budget = _ok(client.post(f"{API_ROOT}/organizations/me/budgets", json={"name": "ephemeral", "max_budget": 5}))

    row = db_session.get(TenancyUser, admin.id)
    assert row is not None
    db_session.delete(row)
    db_session.commit()
    client.cookies.clear()

    page = _ok(
        client.get(
            EVENTS, params={"resource_type": "budgets", "resource_id": budget["budget_id"]}, headers=master_key_header
        )
    )

    [created] = page["data"]
    assert created["actor"]["user_id"] == str(admin.id)
    assert created["actor"]["email"] is None


def test_workspace_settings_are_workspace_scoped_and_concurrent_enable_records_once(
    client: TestClient,
    master_key_header: dict[str, str],
    signed_in_member: Callable[..., TenancyUser],
    postgres_url: str,
) -> None:
    first_admin = signed_in_member(email=ADMIN, role="admin")
    second_admin = signed_in_member(email="audit-admin-2@example.com", role="admin")
    workspace = _ok(client.post(f"{API_ROOT}/workspaces", json={"name": "Audited WS"}, headers=master_key_header))
    workspace_id = uuid.UUID(workspace["id"])

    async def enable_twice_from_stale_read() -> None:
        engine = create_async_engine(_to_async_url(postgres_url))
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with sessions() as session_one, sessions() as session_two:
                # Populate session_two's identity map while trace_content_enabled is still False.
                stale = await WorkspaceRepository(session_two).get(workspace_id)
                assert stale is not None and stale.trace_content_enabled is False

                set_change_actor(ChangeActor("session", user_id=first_admin.id))
                await WorkspaceService(session_one, **membership_writes(session_one)).update_workspace(
                    user=first_admin,
                    workspace_id=workspace_id,
                    workspace_update=WorkspaceUpdate(trace_content_enabled=True),
                )

                set_change_actor(ChangeActor("session", user_id=second_admin.id))
                await WorkspaceService(session_two, **membership_writes(session_two)).update_workspace(
                    user=second_admin,
                    workspace_id=workspace_id,
                    workspace_update=WorkspaceUpdate(trace_content_enabled=True),
                )
        finally:
            await engine.dispose()

    asyncio.run(enable_twice_from_stale_read())

    page = _ok(
        client.get(
            EVENTS,
            params={"resource_type": "workspace", "workspace_id": str(workspace_id)},
            headers=master_key_header,
        )
    )
    transitions = [
        event for event in page["data"] if event["action"] == "update" and "trace_content_enabled" in event["changes"]
    ]
    assert len(transitions) == 1
    assert transitions[0]["changes"]["trace_content_enabled"] == {"old": False, "new": True}
    assert transitions[0]["actor"]["user_id"] == str(first_admin.id)
    assert transitions[0]["workspace_id"] == str(workspace_id)
