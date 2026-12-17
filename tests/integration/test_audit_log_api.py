"""The audit log answers who changed what, through the API, to the people allowed to ask."""

import csv
import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from _roster_support import operator_organization_id
from gateway.api.deps.audit import build_audit_service
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.audit import AuditEvent
from gateway.models.tenancy import User as TenancyUser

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
    for name in ("one", "two", "three"):
        _ok(client.post(f"{API_ROOT}/keys", json={"key_name": name}, headers=master_key_header))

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
    assert [e["id"] for e in rest["data"]] < [e["id"] for e in first["data"]]
    assert not {e["id"] for e in rest["data"]} & {e["id"] for e in first["data"]}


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
