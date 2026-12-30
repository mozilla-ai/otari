"""Moving every vector store of a workspace with one call, against Postgres and a fake tenant database. What each run
then does is covered by ``test_vector_store_reindexing``.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import concurrent.futures
import itertools
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.api.routes import _passthrough
from gateway.api.routes._vector_store_reindex import PassthroughReindexPayments
from gateway.core.config import API_ROOT
from gateway.exceptions.vector_stores_exceptions import ReindexInProgressError, ReindexUnnecessaryError
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Workspace
from gateway.models.users import User
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreJob,
    VectorStoreReindex,
)
from gateway.ports.billing_port import BillingPort
from gateway.rate_limit import UserRateLimiter
from gateway.repositories.vector_stores import (
    PageCut,
    StoreAudience,
    StoreMove,
    VectorStoreRepositories,
    VectorStoreRepository,
    WorkspaceMove,
)
from gateway.services.budgets import refund_reservation, reserve_budget
from gateway.services.vector_stores import VectorStoreReindexing, _workspace_reindexes, start_reindex
from gateway.services.vector_stores._reindexes import already_moving
from gateway.types.key_scope import KeyScope

from .conftest import ALL_KEY_SCOPES
from .hosted_port_helpers import HostedModelProvider, bind_model_provider
from .test_vector_store_ingestion import (
    _STORES,
    Clock,
    _secret_key,  # noqa: F401
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_reindex_routes import _budget, _lose, _new_key, _pause, _price
from .test_vector_store_reindex_routes import _start as _start_one_store
from .test_vector_store_reindexing import (
    _LARGE,
    _SMALL,
    _WIDE,
    TwoModels,
    _drive,
    _on_store,
    _search,
    clock,  # noqa: F401
    embeddings,  # noqa: F401
    filled,  # noqa: F401
    worker,  # noqa: F401
)
from .test_vector_store_search import SearchFakeDatabases, fake_db  # noqa: F401

_ALL = f"{_STORES}/reindexes"


def _post(
    client: TestClient,
    headers: dict[str, str],
    path: str = _ALL,
    *,
    expected: int = 200,
    params: dict[str, Any] | None = None,
    **body: Any,
) -> dict[str, Any]:
    response = client.post(path, json={"embedding_model": _LARGE, **body}, params=params, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return answer


def _estimate(client: TestClient, headers: dict[str, str], **options: Any) -> dict[str, Any]:
    return _post(client, headers, f"{_ALL}/estimate", **options)


def _add(test_db: Session, like: str, *, text_bytes: int | None = None, **values: Any) -> str:
    """Another store beside ``like``, with one searchable file of that size."""
    beside = test_db.get(VectorStore, like)
    assert beside is not None
    store_id = f"vs_{uuid.uuid4().hex}"
    fields: dict[str, Any] = {
        "workspace_id": beside.workspace_id,
        "connection_id": beside.connection_id,
        "created_by": beside.created_by,
        "embedding_model": _SMALL,
        "embedding_dimension": 8,
        "collection_name": f"otari_{store_id}_v1",
        **values,
    }
    test_db.add(VectorStore(id=store_id, **fields))
    test_db.commit()
    if text_bytes is not None:
        _add_file(test_db, store_id, text_bytes=text_bytes)
    return store_id


def _add_file(test_db: Session, store_id: str, *, text_bytes: int) -> None:
    test_db.add(
        VectorStoreFile(
            vector_store_id=store_id,
            file_id=f"file-{uuid.uuid4().hex}",
            status="completed",
            chunking_strategy={"type": "auto"},
            chunk_count=1,
            usage_bytes=text_bytes,
            published_generation=uuid.uuid4(),
        )
    )
    test_db.commit()


def _noted_lock_waits(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    waits: list[int] = []
    limit = VectorStoreRepository.limit_lock_waits

    async def noted(self: VectorStoreRepository, milliseconds: int) -> None:
        waits.append(milliseconds)
        await limit(self, milliseconds)

    monkeypatch.setattr(_workspace_reindexes, "_LOCK_WAIT_MS", 100)
    monkeypatch.setattr(VectorStoreRepository, "limit_lock_waits", noted)
    return waits


def _counts(**counts: int) -> dict[str, int]:
    whole = {"to_move": 0, "moving": 0, "moving_elsewhere": 0, "on_model": 0, **counts}
    return {**whole, "total": sum(whole.values())}


def _standing(answer: dict[str, Any]) -> dict[str, str]:
    return {entry["vector_store_id"]: entry["standing"] for entry in answer["data"]}


def _moving(test_db: Session) -> set[str]:
    test_db.expire_all()
    return set(test_db.execute(select(VectorStoreReindex.vector_store_id)).scalars())


def test_one_call_moves_every_store_and_leaves_alone_those_on_the_model_or_already_moving(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    empty = client.post(_STORES, json={"name": "empty"}, headers=api_key_header).json()["id"]
    done = _add(test_db, ready, embedding_model=_LARGE, embedding_dimension=_WIDE)
    moving = _add(test_db, ready)
    elsewhere = _add(test_db, ready)
    first = _start_one_store(client, api_key_header, moving)["id"]
    other = _start_one_store(client, api_key_header, elsewhere, embedding_dimension=4)["id"]

    started = _post(client, api_key_header)
    assert started["object"] == "vector_store.workspace_reindex"
    assert started["to"] == {"embedding_model": _LARGE, "embedding_dimension": None}
    assert (started["started"], started["has_more"]) == (2, False)
    assert started["store_counts"] == _counts(moving=3, moving_elsewhere=1, on_model=1)
    assert _standing(started) == {
        ready: "moving",
        empty: "moving",
        moving: "moving",
        elsewhere: "moving_elsewhere",
        done: "on_model",
    }
    runs = {entry["vector_store_id"]: entry["reindex"] for entry in started["data"]}
    assert (runs[moving]["id"], runs[elsewhere]["id"], runs[done]) == (first, other, None)
    assert _moving(test_db) == {ready, empty, moving, elsewhere}

    again = _post(client, api_key_header)
    assert (again["started"], again["estimated_cost_usd"], again["store_counts"]) == (0, None, started["store_counts"])
    assert test_db.query(VectorStoreReindex).count() == 4

    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.vector_store_id == elsewhere).values(status="failed"))
    test_db.commit()
    _drive(client, worker, clock)
    assert _estimate(client, api_key_header)["store_counts"] == _counts(moving_elsewhere=1, on_model=4)
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_the_estimate_adds_up_the_stores_left_to_move_and_starts_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 0)
    big, small = _add(test_db, ready, text_bytes=3000, name="big"), _add(test_db, ready, text_bytes=1000)
    done = _add(test_db, ready, text_bytes=999, embedding_model=_LARGE, embedding_dimension=_WIDE)

    estimate = _estimate(client, api_key_header, embedding_dimension=_WIDE)
    assert estimate["object"] == "vector_store.workspace_reindex.estimate"
    assert estimate["store_counts"] == _counts(to_move=3, on_model=1)
    assert (estimate["file_count"], estimate["estimated_tokens"]) == (2, 1000)
    assert estimate["estimated_cost_usd"] == "1000.000000"
    assert estimate["estimated_index_bytes"] == 4000 + 2 * _WIDE * 4
    assert estimate["search_access"] == {"active_keys": 1, "keys_without_model": 0}
    entries = {entry["vector_store_id"]: entry for entry in estimate["data"]}
    assert entries[big] == {
        "vector_store_id": big,
        "name": "big",
        "standing": "to_move",
        "from": {"embedding_model": _SMALL, "embedding_dimension": 8},
        "reindex": None,
        "estimate": {"file_count": 1, "estimated_tokens": 750, "estimated_cost_usd": "750.000000"},
    }
    assert entries[small]["estimate"]["estimated_cost_usd"] == "250.000000"
    assert entries[ready]["estimate"] == {"file_count": 0, "estimated_tokens": 0, "estimated_cost_usd": "0.000000"}
    assert entries[done]["estimate"] is None
    assert (_moving(test_db), embeddings.sent) == (set(), [])


def test_a_start_the_whole_set_does_not_fit_in_the_budget_is_refused_and_moves_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1_000_000)
    _add(test_db, ready, text_bytes=2400)
    _add(test_db, ready, text_bytes=1600)
    # Either store fits alone.
    _budget(client, master_key_header, test_db, 999)
    refused = client.post(_ALL, json={"embedding_model": _LARGE}, headers=api_key_header)
    assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "budget_exceeded")
    assert _moving(test_db) == set()

    _budget(client, master_key_header, test_db, 1001)
    started = _post(client, api_key_header)
    assert (started["started"], started["estimated_cost_usd"]) == (3, "1000.000000")
    test_db.expire_all()
    assert sorted(run.estimated_cost or 0 for run in test_db.query(VectorStoreReindex)) == [0, 400, 600]
    assert test_db.query(User).filter(User.reserved != 0).count() == 0
    # Nothing is left to pay for.
    _budget(client, master_key_header, test_db, 0)
    assert _post(client, api_key_header)["started"] == 0


def test_the_whole_set_is_held_to_the_token_limit(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
) -> None:
    _add(test_db, ready, text_bytes=2400)
    _add(test_db, ready, text_bytes=1600)
    _budget(client, master_key_header, test_db, token_limit=999)
    _post(client, api_key_header, expected=403)
    assert (_moving(test_db), _estimate(client, api_key_header)["estimated_tokens"]) == (set(), 1000)
    _budget(client, master_key_header, test_db, token_limit=1000)
    assert _post(client, api_key_header)["started"] == 3


def test_a_private_store_of_somebody_else_is_neither_moved_nor_shown(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    test_db: Session,
) -> None:
    shared = _add(test_db, ready, visibility="workspace")
    _key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])
    own = _add(test_db, ready, created_by=test_user["user_id"])

    assert _standing(_estimate(client, headers)) == {shared: "to_move", own: "to_move"}
    _estimate(client, headers, params={"after": ready}, expected=404)
    started = _post(client, headers)
    assert (started["started"], started["store_counts"]) == (2, _counts(moving=2))
    assert _moving(test_db) == {shared, own}
    # The key that made ``ready`` reaches its own store and the shared one, which is moving already.
    assert _estimate(client, api_key_header)["store_counts"] == _counts(to_move=1, moving=1)


def test_a_manager_sees_which_stores_are_still_on_the_old_model(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    workspace_id: str,
    test_db: Session,
) -> None:
    moved = _add(test_db, ready, created_by=test_user["user_id"], embedding_model=_LARGE)
    listed = client.get(f"{API_ROOT}/workspaces/{workspace_id}/vector-stores", headers=master_key_header)
    assert listed.status_code == 200, listed.text
    models = {store["id"]: store["embedding_model"] for store in listed.json()["data"]}
    assert models == {ready: _SMALL, moved: _LARGE}


def test_another_workspaces_stores_are_neither_moved_nor_shown(
    client: TestClient, api_key_header: dict[str, str], api_key_obj: dict[str, Any], ready: str, test_db: Session
) -> None:
    shared = _add(test_db, ready, visibility="workspace")
    store = test_db.get(VectorStore, ready)
    assert store is not None
    home = test_db.get(Workspace, store.workspace_id)
    assert home is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=home.organization_id)
    test_db.add(elsewhere)
    test_db.commit()
    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(workspace_id=elsewhere.id))
    test_db.commit()

    assert _estimate(client, api_key_header)["store_counts"] == _counts()
    for beyond in (ready, shared):
        _estimate(client, api_key_header, params={"after": beyond}, expected=404)
    started = _post(client, api_key_header)
    assert (started["started"], started["store_counts"], started["data"]) == (0, _counts(), [])
    assert _moving(test_db) == set()


def test_a_store_that_refuses_does_not_stop_the_others_and_the_next_call_starts_it(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = {ready, *(_add(test_db, ready, text_bytes=100) for _ in range(4))}
    refusing = sorted(stores)[1]
    broken = [refusing]

    async def refused(repos: VectorStoreRepositories, store: VectorStore, **options: Any) -> VectorStoreReindex:
        run = await start_reindex(repos, store, **options)
        if store.id in broken:
            raise OperationalError("insert", {}, Exception("the database refused this one"))
        return run

    monkeypatch.setattr(_workspace_reindexes, "start_reindex", refused)
    started = _post(client, api_key_header)
    assert (started["started"], started["store_counts"]) == (4, _counts(to_move=1, moving=4))
    assert [(entry["vector_store_id"], entry["refusal"]["code"]) for entry in started["refusals"]] == [
        (refusing, "server_error")
    ]
    assert "refused this one" not in str(started)
    # Nothing but that store is left, so a client that repeats the call can see to stop.
    again = _post(client, api_key_header)
    assert (again["started"], len(again["refusals"])) == (0, 1)
    assert _moving(test_db) == stores - {refusing}
    left = _estimate(client, api_key_header, params={"filter": "to_move"})
    assert _standing(left) == {refusing: "to_move"}

    broken.clear()
    assert (_post(client, api_key_header)["started"], _moving(test_db)) == (1, stores)


def test_a_call_that_runs_out_of_time_says_what_is_left_and_the_next_carries_on(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(4):
        _add(test_db, ready)
    ticks = itertools.count(step=8.0)
    monkeypatch.setattr(_workspace_reindexes, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    seen = []
    for _ in range(2):
        answer = _post(client, api_key_header)
        seen.append((answer["started"], answer["store_counts"]["to_move"]))
    assert seen == [(3, 2), (2, 0)]


def test_a_call_whose_time_is_gone_before_the_first_store_still_starts_one(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add(test_db, ready)
    ticks = itertools.count(step=30.0)
    monkeypatch.setattr(_workspace_reindexes, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    assert [_post(client, api_key_header)["started"] for _ in range(3)] == [1, 1, 0]


def _filled_while_asked(monkeypatch: pytest.MonkeyPatch, test_db: Session, store_id: str, times: int) -> list[int]:
    """This store gains a file each time the whole is asked about; what was asked."""
    asked: list[int] = []
    for name in ("admit", "admit_again"):
        ask = getattr(PassthroughReindexPayments, name)

        async def overtaken(self: Any, model: str, *args: Any, ask: Any = ask, **options: Any) -> Any:
            asked.append(options["text_bytes"] if "text_bytes" in options else sum(args[0].values()))
            answer = await ask(self, model, *args, **options)
            if len(asked) <= times:
                _add_file(test_db, store_id, text_bytes=400)
            return answer

        monkeypatch.setattr(PassthroughReindexPayments, name, overtaken)
    return asked


@pytest.mark.parametrize(("times", "expected"), [(1, [0, 400]), (9, [0, 400, 800])])
def test_a_store_that_gains_text_is_asked_about_again_and_then_started(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    times: int,
    expected: list[int],
) -> None:
    _price(client, master_key_header, 1_000_000)
    other = _add(test_db, ready)
    asked = _filled_while_asked(monkeypatch, test_db, other, times)
    started = _post(client, api_key_header)
    assert (started["started"], started["refusals"], asked) == (2, [], expected)
    assert _moving(test_db) == {ready, other}
    assert started["estimated_cost_usd"] == f"{expected[-1] // 4}.000000"


def test_a_store_whose_new_text_does_not_fit_the_budget_is_refused_by_name_and_the_others_start(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 50)
    grown, other = sorted((ready, _add(test_db, ready)))
    _filled_while_asked(monkeypatch, test_db, grown, 1)
    started = _post(client, api_key_header)
    assert [(entry["vector_store_id"], entry["refusal"]["code"]) for entry in started["refusals"]] == [
        (grown, "budget_exceeded")
    ]
    assert (started["started"], _moving(test_db)) == (1, {other})
    # The next call is refused as a whole, so a client that repeats it stops.
    _post(client, api_key_header, expected=403)


def _cancelled_while_giving_back(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The request is cancelled once, while its second check, which passes, gives its hold back."""
    request: asyncio.Task[Any] | None = None
    ask = PassthroughReindexPayments.admit_again
    given_back: list[int] = []

    async def asking(self: Any, *args: Any) -> Any:
        nonlocal request
        request = asyncio.current_task()
        return await ask(self, *args)

    async def cancelled(db: AsyncSession, handle: Any) -> None:
        if request is not None and handle.token_estimate and not given_back:
            given_back.append(handle.token_estimate)
            request.cancel()
            await asyncio.sleep(0)
        await refund_reservation(db, handle)

    monkeypatch.setattr(PassthroughReindexPayments, "admit_again", asking)
    monkeypatch.setattr(_passthrough, "refund_reservation", cancelled)
    return given_back


def test_a_call_cancelled_while_a_passing_check_gives_its_hold_back_starts_no_more_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _budget(client, master_key_header, test_db, token_limit=100_000)
    grown, _other = sorted((ready, _add(test_db, ready)))
    _filled_while_asked(monkeypatch, test_db, grown, 1)
    given_back = _cancelled_while_giving_back(monkeypatch)
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _post(client, api_key_header)
    assert len(given_back) == 1
    assert _moving(test_db) == set()
    assert sum(user.reserved_tokens for user in test_db.query(User)) == 0


def _cancelled_while_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The request is cancelled while the budget refuses its second check."""
    request: asyncio.Task[Any] | None = None
    ask = PassthroughReindexPayments.admit_again

    async def asking(self: Any, *args: Any) -> Any:
        nonlocal request
        request = asyncio.current_task()
        return await ask(self, *args)

    async def refused(*args: Any, **options: Any) -> Any:
        try:
            return await reserve_budget(*args, **options)
        except HTTPException:
            if request is not None:
                request.cancel()
                await asyncio.sleep(0)
            raise

    monkeypatch.setattr(PassthroughReindexPayments, "admit_again", asking)
    monkeypatch.setattr(_passthrough, "reserve_budget", refused)


def test_a_call_cancelled_while_a_second_check_is_refused_starts_no_more_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 50)
    grown, _other = sorted((ready, _add(test_db, ready)))
    _filled_while_asked(monkeypatch, test_db, grown, 1)
    _cancelled_while_refused(monkeypatch)
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _post(client, api_key_header)
    assert _moving(test_db) == set()


def _refund_that_fails(monkeypatch: pytest.MonkeyPatch, *, nth: int) -> list[int]:
    """Giving back the nth token hold of the request breaks on the database; the holds given back or not."""
    holds: list[int] = []

    async def broken(db: AsyncSession, handle: Any) -> None:
        if handle.token_estimate:
            holds.append(handle.token_estimate)
            if len(holds) == nth:
                await db.execute(text("SELECT 1 / 0"))
        await refund_reservation(db, handle)

    monkeypatch.setattr(_passthrough, "refund_reservation", broken)
    return holds


@pytest.mark.parametrize("last", [False, True], ids=["others_follow", "last_store"])
def test_a_second_check_whose_hold_stays_leaves_its_store_and_goes_on(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    last: bool,
) -> None:
    stores = sorted((ready, _add(test_db, ready)))
    grown = stores[-1 if last else 0]
    _budget(client, master_key_header, test_db, token_limit=100_000)
    for store_id in stores:
        _add_file(test_db, store_id, text_bytes=400)
    _filled_while_asked(monkeypatch, test_db, grown, 1)
    holds = _refund_that_fails(monkeypatch, nth=2)
    started = _post(client, api_key_header)
    assert len(holds) == 2
    assert [(entry["vector_store_id"], entry["refusal"]["code"]) for entry in started["refusals"]] == [
        (grown, "check_unavailable")
    ]
    assert (started["started"], _moving(test_db)) == (1, set(stores) - {grown})


@pytest.mark.parametrize(("embedded", "limit", "fits"), [(True, 1000, True), (False, 1000, True), (False, 900, False)])
def test_a_second_check_asks_for_what_the_stores_started_still_have_to_embed(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    embedded: bool,
    limit: int,
    fits: bool,
) -> None:
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, limit)
    first, second = sorted((ready, _add(test_db, ready)))
    _add_file(test_db, first, text_bytes=600 * 4)
    _add_file(test_db, second, text_bytes=300 * 4)
    steps: list[int] = []
    wait = VectorStoreRepository.limit_lock_waits

    async def meanwhile(self: VectorStoreRepository, milliseconds: int) -> None:
        steps.append(milliseconds)
        if len(steps) == 2:
            _add_file(test_db, second, text_bytes=10 * 4)
            if embedded:
                _embedded(test_db, first, cost=600)
        await wait(self, milliseconds)

    monkeypatch.setattr(VectorStoreRepository, "limit_lock_waits", meanwhile)
    started = _post(client, api_key_header)
    assert started["started"] == (2 if fits else 1)
    assert [entry["refusal"]["code"] for entry in started["refusals"]] == ([] if fits else ["budget_exceeded"])


def _embedded(test_db: Session, store_id: str, *, cost: int) -> None:
    """Every file of the store is in the next index, and its embedding was paid for."""
    for file in test_db.query(VectorStoreFile).filter(VectorStoreFile.vector_store_id == store_id):
        test_db.add(
            VectorStoreFilePublication(
                vector_store_id=store_id,
                file_id=file.file_id,
                index_version=2,
                generation=uuid.uuid4(),
                chunk_count=1,
                usage_bytes=file.usage_bytes,
            )
        )
    test_db.execute(update(User).where(User.user_id == "default").values(spend=User.spend + cost))
    test_db.commit()


@pytest.mark.parametrize("path", [_ALL, f"{_ALL}/estimate", f"{_ALL}/resume"], ids=["start", "estimate", "resume"])
def test_a_call_with_nothing_to_do_counts_one_request_against_the_rate_limit(
    client: TestClient, api_key_header: dict[str, str], ready: str, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    limiter = UserRateLimiter(InMemoryRateLimitStore(), 2)
    monkeypatch.setattr(cast(Any, client.app).state, "rate_limiter", limiter)
    # The store is on this model, and nothing is paused.
    body = None if path.endswith("resume") else {"embedding_model": _SMALL}
    statuses = [client.post(path, json=body, headers=api_key_header).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]


def test_a_start_asked_about_more_than_once_and_an_estimate_each_count_one_request_against_the_rate_limit(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = cast(Any, client.app)
    monkeypatch.setattr(app.state, "rate_limiter", UserRateLimiter(InMemoryRateLimitStore(), 1))
    _estimate(client, api_key_header)
    _estimate(client, api_key_header, expected=429)

    monkeypatch.setattr(app.state, "rate_limiter", UserRateLimiter(InMemoryRateLimitStore(), 1))
    asked = _filled_while_asked(monkeypatch, test_db, ready, 9)
    assert _post(client, api_key_header)["started"] == 1
    assert len(asked) == 3
    _add(test_db, ready)
    _estimate(client, api_key_header, expected=429)


class _HoldThatStays:
    """Funds that take a hold, and cannot give it back; the request is cancelled while they try."""

    def __init__(self) -> None:
        self.request: asyncio.Task[Any] | None = None
        self.held: list[str] = []
        self.asked_back: list[str] = []

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        return None

    async def require_funds_on_deposit(self, **_call: Any) -> None:
        return None

    async def concurrency_limit(self, **_call: Any) -> int | None:
        return None

    async def hold_for_call(self, *, amount: Decimal, hold_id: str, **_call: Any) -> Decimal:
        self.request = asyncio.current_task()
        self.held.append(hold_id)
        return amount

    async def release_hold(self, *, hold_id: str, **_call: Any) -> None:
        self.asked_back.append(hold_id)
        assert self.request is not None
        self.request.cancel()
        # Until the cancellation has reached the request, which waits for this.
        for _ in range(3):
            await asyncio.sleep(0)
        raise RuntimeError("the funds service is down")


@pytest.mark.parametrize("path", [_ALL, f"{_ALL}/resume"], ids=["start", "resume"])
def test_nothing_begins_when_a_call_is_cancelled_while_its_hold_cannot_be_given_back(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    if path != _ALL:
        _pause(test_db, _start_one_store(client, api_key_header, ready)["id"])
    _add_file(test_db, ready, text_bytes=400)
    app = cast(Any, client.app)
    others = {name: own for name, own in app.state.config.providers.items() if name != "openai"}
    monkeypatch.setattr(app.state.config, "providers", others)
    bind_model_provider(client, HostedModelProvider("openai"))
    _price(client, master_key_header, 1_000_000)
    funds = _HoldThatStays()
    app.state.container.bind(BillingPort, lambda _session: funds)
    body = {"embedding_model": _LARGE} if path == _ALL else None
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        client.post(path, json=body, headers=api_key_header)
    assert len(funds.held) == 1
    assert funds.asked_back == funds.held
    test_db.expire_all()
    active = [run.status for run in test_db.query(VectorStoreReindex)]
    assert active == ([] if path == _ALL else ["paused"])


def test_a_store_added_after_the_budget_check_waits_for_the_next_call(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    late: list[str] = []

    async def meanwhile(repos: VectorStoreRepositories, store: VectorStore, **options: Any) -> VectorStoreReindex:
        if not late:
            late.append(_add(test_db, ready, text_bytes=100))
        return await start_reindex(repos, store, **options)

    monkeypatch.setattr(_workspace_reindexes, "start_reindex", meanwhile)
    started = _post(client, api_key_header)
    assert (started["started"], started["store_counts"]) == (1, _counts(to_move=1, moving=1))
    assert (_post(client, api_key_header)["started"], _moving(test_db)) == (1, {ready, *late})


def test_a_store_held_by_another_change_is_passed_over(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _add(test_db, ready)
    monkeypatch.setattr(_workspace_reindexes, "_LOCK_WAIT_MS", 100)
    test_db.execute(select(VectorStore.id).where(VectorStore.id == ready).with_for_update())
    started = _post(client, api_key_header)
    test_db.rollback()
    assert (started["started"], started["store_counts"]) == (1, _counts(to_move=1, moving=1))
    assert [(entry["vector_store_id"], entry["refusal"]["code"]) for entry in started["refusals"]] == [
        (ready, "store_busy")
    ]
    assert _moving(test_db) == {other}
    assert _post(client, api_key_header)["started"] == 1


def test_many_busy_stores_do_not_use_up_the_call(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    *busy, free = sorted({ready, *(_add(test_db, ready) for _ in range(5))})
    waits = _noted_lock_waits(monkeypatch)
    test_db.execute(select(VectorStore.id).where(VectorStore.id.in_(busy)).with_for_update())
    started = _post(client, api_key_header)
    test_db.rollback()
    assert (started["started"], len(started["refusals"]), _moving(test_db)) == (1, 5, {free})
    assert waits == [100, 100, 100, 50, 50, 50]


def test_a_model_the_key_cannot_call_is_refused_though_nothing_is_left_to_move(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    # This key reaches no store.
    _post(client, headers, expected=403)
    _start_one_store(client, api_key_header, ready, embedding_dimension=4)
    _post(client, api_key_header, embedding_model="nowhere:some-model", expected=400)
    assert _post(client, api_key_header)["store_counts"] == _counts(moving_elsewhere=1)


def test_hundreds_of_stores_start_in_one_call_and_are_read_a_page_at_a_time(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    stores = {ready}
    for _ in range(229):
        stores.add(_add(test_db, ready, text_bytes=40))
    started = _post(client, api_key_header, params={"limit": 100})
    assert (started["started"], started["store_counts"]) == (230, _counts(moving=230))
    assert (len(started["data"]), started["has_more"]) == (100, True)
    assert _moving(test_db) == stores

    listed = list(_standing(started))
    page = started
    while page["has_more"]:
        page = _estimate(client, api_key_header, params={"limit": 100, "after": page["last_id"]})
        assert page["store_counts"]["total"] == 230
        listed += _standing(page)
    assert (len(listed), set(listed)) == (230, stores)
    back = _estimate(client, api_key_header, params={"limit": 100, "before": listed[100]})
    assert list(_standing(back)) == listed[:100]


@pytest.mark.parametrize("missing", [KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN])
def test_a_start_needs_the_scopes_of_an_attach_and_an_estimate_only_reading(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session, missing: KeyScope
) -> None:
    _key_id, headers = _new_key(
        client, master_key_header, scopes=[scope for scope in ALL_KEY_SCOPES if scope != missing]
    )
    _post(client, headers, expected=403)
    assert _moving(test_db) == set()
    _key_id, reader = _new_key(client, master_key_header, scopes=["vector-stores:read"])
    assert _estimate(client, reader)["store_counts"]["to_move"] == 1


def test_a_model_the_key_cannot_call_is_refused_before_any_store_moves(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    for path in (_ALL, f"{_ALL}/estimate"):
        _post(client, headers, path, expected=403)
        _post(client, api_key_header, path, expected=400, embedding_model="nowhere:model")
        _post(client, api_key_header, path, expected=422, embedding_model="")
    assert _moving(test_db) == set()


def test_search_access_leaves_out_the_keys_that_search_none_of_the_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    test_db: Session,
) -> None:
    _new_key(client, master_key_header, user_id=test_user["user_id"], allowed_models=[_SMALL])
    assert _estimate(client, api_key_header)["search_access"] == {"active_keys": 1, "keys_without_model": 0}
    _add(test_db, ready, visibility="workspace")
    assert _estimate(client, api_key_header)["search_access"] == {"active_keys": 2, "keys_without_model": 1}
    # A key that may use the new model only, and so searches none of the stores until they have moved.
    _new_key(client, master_key_header, allowed_models=[_LARGE])
    assert _estimate(client, api_key_header)["search_access"] == {"active_keys": 2, "keys_without_model": 1}
    # What a store's files were embedded with counts, not what its model's name means now.
    _add(test_db, ready, visibility="workspace", embedding_target=_LARGE)
    assert _post(client, api_key_header)["search_access"] == {"active_keys": 3, "keys_without_model": 1}


def test_a_store_being_deleted_is_left_out(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    _add(test_db, ready, text_bytes=100, removing_at=datetime.now(UTC))
    estimate = _estimate(client, api_key_header)
    assert (estimate["store_counts"], estimate["file_count"]) == (_counts(to_move=1), 0)
    _post(client, api_key_header)
    assert _moving(test_db) == {ready}


def test_a_paused_store_is_reported_and_not_restarted(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    run_id = _post(client, api_key_header)["data"][0]["reindex"]["id"]
    _pause(test_db, run_id)
    again = _post(client, api_key_header)
    assert (again["started"], again["data"][0]["reindex"]) == (0, {"id": run_id, "status": "paused"})


@pytest.mark.parametrize("dimension", [None, 8, 12])
def test_the_whole_workspace_is_sorted_by_the_rule_one_store_is_started_by(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, dimension: int | None
) -> None:
    stores = [
        _add(test_db, ready, embedding_model=model, embedding_dimension=width, embedding_dimension_requested=asked)
        for model in (_SMALL, _LARGE)
        for width, asked in ((None, False), (8, False), (8, True), (12, True))
    ]
    for width in (None, 8, 12):
        for model in (_SMALL, _LARGE):
            stores.append(_add(test_db, ready, embedding_model="openai:text-embedding-ada-002"))
            body: dict[str, Any] = {"embedding_model": model, "embedding_dimension": width}
            _start_one_store(client, api_key_header, stores[-1], **body)
    # A run records the width its model answered with, which is not one that was asked for.
    test_db.execute(
        update(VectorStoreReindex)
        .where(VectorStoreReindex.to_dimension_requested.is_(False))
        .values(to_embedding_dimension=12)
    )
    test_db.commit()

    async def sorted_alone(repos: VectorStoreRepositories, store: VectorStore) -> StoreMove:
        try:
            run = await already_moving(repos, store, model=_LARGE, dimension=dimension)
        except ReindexInProgressError:
            return StoreMove.MOVING_ELSEWHERE
        except ReindexUnnecessaryError:
            # Asked for one store, the model it is moving off counts as already there.
            leaving = await repos.reindexes.active(store.id)
            return StoreMove.ON_MODEL if leaving is None else StoreMove.MOVING_ELSEWHERE
        return StoreMove.TO_MOVE if run is None else StoreMove.MOVING

    async def sorted_together(repos: VectorStoreRepositories, store: VectorStore) -> dict[str, StoreMove]:
        move = WorkspaceMove(StoreAudience.managing(store.workspace_id), _LARGE, dimension)
        rows = await repos.reindexes.page_of_move(move, PageCut(limit=100), standing=None)
        return {row.store_id: row.standing for row in rows}

    together = _on_store(client, ready, sorted_together)
    alone = {store_id: _on_store(client, store_id, sorted_alone) for store_id in stores}
    assert {store_id: together[store_id] for store_id in stores} == alone
    assert set(alone.values()) == set(StoreMove)


def _list(
    client: TestClient, headers: dict[str, str], *, expected: int = 200, **params: Any
) -> tuple[list[str], dict[str, Any]]:
    response = client.get(_ALL, params=params, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return [run["vector_store_id"] for run in answer.get("data", [])], answer


def test_the_re_indexes_of_every_store_are_listed_together(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    stores = [ready, _add(test_db, ready, text_bytes=100), _add(test_db, ready)]
    for minutes, store_id in enumerate(stores):
        run_id = _start_one_store(client, api_key_header, store_id)["id"]
        when = datetime.now(UTC) - timedelta(hours=1) + timedelta(minutes=minutes)
        test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == run_id).values(created_at=when))
        test_db.commit()
    _pause(test_db, run_id)

    found, answer = _list(client, api_key_header)
    assert (found, answer["has_more"]) == (stores[::-1], False)
    assert [run["file_counts"]["total"] for run in answer["data"]] == [0, 1, 2]
    for run in answer["data"]:
        alone = client.get(f"{_STORES}/{run['vector_store_id']}/reindexes/{run['id']}", headers=api_key_header)
        assert alone.json() == run
    found, answer = _list(client, api_key_header, filter="paused")
    assert (found, answer["data"][0]["error"]["code"]) == ([stores[2]], "budget")

    found, answer = _list(client, api_key_header, limit=2)
    assert (found, answer["has_more"]) == (stores[:0:-1], True)
    assert _list(client, api_key_header, limit=2, after=answer["last_id"])[0] == [ready]
    assert _list(client, api_key_header, order="asc")[0] == stores
    _list(client, api_key_header, after="vsri_none", expected=404)
    _list(client, api_key_header, after="a\x00b", expected=404)
    _list(client, api_key_header, filter="lost", expected=422)


def test_the_list_counts_the_files_of_each_run_apart(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _lose(test_db, fake_db, ready, filled[1])
    beside = _add(test_db, ready)
    _start_one_store(client, api_key_header, ready)
    _drive(client, worker, clock)
    _add_file(test_db, beside, text_bytes=100)
    _start_one_store(client, api_key_header, beside)
    counts = {run["vector_store_id"]: run["file_counts"] for run in _list(client, api_key_header)[1]["data"]}
    assert counts[ready] == {"in_progress": 0, "completed": 1, "failed": 1, "cancelled": 0, "total": 2}
    assert counts[beside] == {"in_progress": 1, "completed": 0, "failed": 0, "cancelled": 0, "total": 1}


def test_the_list_shows_no_run_of_a_store_the_key_does_not_reach(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    test_db: Session,
) -> None:
    shared = _add(test_db, ready, visibility="workspace")
    _post(client, api_key_header)
    _key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])
    assert _list(client, headers)[0] == [shared]
    private = test_db.query(VectorStoreReindex).filter(VectorStoreReindex.vector_store_id == ready).one()
    _list(client, headers, after=private.id, expected=404)
