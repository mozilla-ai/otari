"""Stop a request at a chosen await, and read what it still holds afterwards."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.budgets import BudgetReservation, ScopedBudget
from gateway.models.tools import SandboxContainer
from gateway.models.users import User

from .conftest import ALL_KEY_SCOPES

HELD_USER = "held"


class Request:
    """The request's own task, so a stand-in can cancel it from whichever task the await runs on."""

    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None
        self.stopped = 0

    def remember(self) -> None:
        self.task = self.task or asyncio.current_task()

    def remembering(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def stand_in(*args: Any, **kwargs: Any) -> Any:
            self.remember()
            return original(*args, **kwargs)

        return stand_in

    async def cancel(self) -> None:
        assert self.task is not None
        self.stopped += 1
        self.task.cancel()
        await asyncio.sleep(0.02)

    def stopping(
        self, original: Callable[..., Any], *, how: str = "cancelled", landed: bool = False, nth: int = 1
    ) -> Callable[..., Any]:
        """A stand-in for ``original`` whose ``nth`` call cancels the request or fails. ``landed`` runs
        the call first, so what it wrote is there when the request ends.
        """
        calls = 0

        async def stand_in(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls != nth:
                return await original(*args, **kwargs)
            if landed:
                result = await original(*args, **kwargs)
                await self.cancel()
                return result
            if how == "fails":
                self.stopped += 1
                raise OperationalError("injected", {}, Exception())
            await self.cancel()
            return await original(*args, **kwargs)

        return stand_in


@contextlib.contextmanager
def ending_badly() -> Iterator[None]:
    """The test client raises what the request ended on, cancellation included."""
    with contextlib.suppress(asyncio.CancelledError, concurrent.futures.CancelledError, OperationalError):
        yield


def capped_key(client: TestClient, master_key_header: dict[str, str]) -> dict[str, str]:
    """A key whose user has a budget, under a workspace ceiling, so both kinds of hold are taken."""

    def budget() -> str:
        made = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master_key_header)
        assert made.status_code == 200, made.text
        return str(made.json()["budget_id"])

    user = client.post(
        f"{API_ROOT}/users", json={"user_id": HELD_USER, "budget_id": budget()}, headers=master_key_header
    )
    assert user.status_code == 200, user.text
    workspace_id = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]["id"]
    ceiling = client.post(
        f"{API_ROOT}/scoped-budgets",
        json={"scope_type": "workspace", "scope_id": workspace_id, "budget_id": budget()},
        headers=master_key_header,
    )
    assert ceiling.status_code in (200, 201), ceiling.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": HELD_USER, "user_id": HELD_USER, "scopes": ALL_KEY_SCOPES},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def holdings(db_session_factory: Callable[[], Session]) -> tuple[Decimal, list[str]]:
    """The user's spend and reservation statuses, having checked that no amount is still held."""
    session = db_session_factory()
    try:
        reserved, spend = session.execute(select(User.reserved, User.spend).where(User.user_id == HELD_USER)).one()
        ceiling = session.execute(select(ScopedBudget.reserved_spend, ScopedBudget.reserved_requests)).one()
        statuses = list(session.scalars(select(BudgetReservation.status).where(BudgetReservation.user_id == HELD_USER)))
    finally:
        session.close()
    assert (reserved, *ceiling, statuses.count("active")) == (Decimal(0), Decimal(0), 0, 0)
    return spend, statuses


def claimed_containers(db_session_factory: Callable[[], Session]) -> int:
    session = db_session_factory()
    try:
        claimed = select(func.count()).where(SandboxContainer.in_use_until > datetime.now(UTC))
        return int(session.execute(claimed).scalar_one())
    finally:
        session.close()
