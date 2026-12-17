"""Shared by the Remote API tests: members with Remote keys, and a runner served through the test client."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.tenancy import OrganizationMember, Workspace, WorkspaceMember
from gateway.models.tenancy import User as TenancyUser
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.link import GatewayLink
from otari_agent.remote.projects import Project

REMOTE = f"{API_ROOT}/remote"


@dataclass(frozen=True)
class Member:
    user_id: str
    control: dict[str, str]
    run: dict[str, str]


def _key(client: TestClient, scopes: list[str]) -> dict[str, str]:
    created = client.post(f"{API_ROOT}/organizations/me/keys", json={"key_name": scopes[0], "scopes": scopes})
    assert created.status_code == 200, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def add_member(
    client: TestClient, signed_in_member: Callable[..., TenancyUser], db_session: Session, email: str
) -> Member:
    """Sign a member of the operator's default workspace in, and mint their client and runner keys.

    The client keeps the last member's cookie.
    """
    identity = signed_in_member(email=email)
    membership = db_session.query(OrganizationMember).filter(col(OrganizationMember.user_id) == identity.id).one()
    workspace = (
        db_session.query(Workspace)
        .filter(col(Workspace.organization_id) == membership.organization_id)
        .order_by(col(Workspace.created_at))
        .first()
    )
    assert workspace is not None
    db_session.add(WorkspaceMember(workspace_id=workspace.id, user_id=identity.id, role="member", status="active"))
    db_session.commit()
    return Member(str(identity.id), _key(client, ["remote:control"]), _key(client, ["remote:run"]))


class ThroughTestClient(httpx.AsyncBaseTransport):
    """Hands a runner's requests to the test client, whose app runs on an event loop of its own."""

    def __init__(self, client: TestClient) -> None:
        self._client = client
        self._in_flight: set[object] = set()

    async def drained(self) -> None:
        """Waits for requests a cancelled runner abandoned: their threads run on, and the gateway never hears."""
        while self._in_flight:
            await asyncio.sleep(0.05)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        forwarded = ("authorization", "content-type", "last-event-id")
        headers = {name: value for name, value in request.headers.items() if name in forwarded}
        content = await request.aread()

        token = object()

        def forward() -> Any:
            try:
                return self._client.request(request.method, str(request.url), content=content, headers=headers)
            finally:
                self._in_flight.discard(token)

        self._in_flight.add(token)
        answered = await asyncio.to_thread(forward)
        return httpx.Response(
            answered.status_code, headers={"content-type": answered.headers["content-type"]}, content=answered.content
        )


def runner_link(client: TestClient, member: Member, tmp_path: Path, bridge: ThroughTestClient) -> GatewayLink:
    (tmp_path / "work").mkdir(exist_ok=True)
    http = httpx.AsyncClient(
        base_url=str(client.base_url), headers={"Authorization": member.run[API_KEY_HEADER]}, transport=bridge
    )
    return GatewayLink(
        http,
        label="laptop",
        projects={"prj_otari": Project("prj_otari", tmp_path / "work")},
        adapters=[FakeAdapter()],
        state_path=tmp_path / "runner.json",
        poll_wait=0.2,
    )


async def call(client: TestClient, method: str, path: str, member: Member, **kwargs: Any) -> Any:
    return await asyncio.to_thread(client.request, method, path, headers=member.control, **kwargs)


async def until_state(client: TestClient, member: Member, session_id: str, state: str) -> list[dict[str, Any]]:
    """The session's events, once it is in ``state``."""
    async with asyncio.timeout(15):
        while True:
            snapshot = (await call(client, "GET", f"{REMOTE}/sessions/{session_id}", member)).json()
            if snapshot["state"] == state:
                page = await call(client, "GET", f"{REMOTE}/sessions/{session_id}/events", member)
                return list(page.json()["events"])
            await asyncio.sleep(0.05)
