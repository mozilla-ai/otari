"""The re-index routes, against Postgres and a fake tenant database. ``test_vector_store_reindexing`` covers what the
workers do, and lends its helpers.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import pytest
from any_llm.exceptions import ContextLengthExceededError, InvalidRequestError
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.api.routes import _passthrough
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.api.routes._vector_store_reindex import PassthroughReindexPayments
from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.pricing import OrganizationModelPricing
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreReindex
from gateway.ports.billing_port import BillingPort, InsufficientFundsError
from gateway.rate_limit import UserRateLimiter
from gateway.repositories.vector_stores import VectorStoreFileRepository
from gateway.services import catalog
from gateway.services.budgets import reconcile_reservation
from gateway.services.vector_stores import EmbeddingPrice, VectorStoreReindexing
from gateway.types.key_scope import KeyScope

from ._vector_database_fake import run_removals
from .conftest import ALL_KEY_SCOPES
from .hosted_port_helpers import HostedModelProvider, bind_model_provider
from .test_vector_store_ingestion import (
    _STORES,
    Clock,
    _attach,
    _file,
    _secret_key,  # noqa: F401
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_reindexing import (
    _LARGE,
    _SMALL,
    _WIDE,
    TwoModels,
    _collection,
    _drive,
    _ends_late,
    _search,
    _steer,
    _store_row,
    _work,
    clock,  # noqa: F401
    embeddings,  # noqa: F401
    filled,  # noqa: F401
    worker,  # noqa: F401
)
from .test_vector_store_search import SearchFakeDatabases, fake_db  # noqa: F401


def _runs(store_id: str) -> str:
    return f"{_STORES}/{store_id}/reindexes"


def _start(
    client: TestClient, headers: dict[str, str], store_id: str, *, expected: int = 200, **body: Any
) -> dict[str, Any]:
    response = client.post(_runs(store_id), json={"embedding_model": _LARGE, **body}, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return answer


def _get(client: TestClient, headers: dict[str, str], store_id: str, run_id: str) -> dict[str, Any]:
    response = client.get(f"{_runs(store_id)}/{run_id}", headers=headers)
    assert response.status_code == 200, response.text
    answer: dict[str, Any] = response.json()
    return answer


def _act(
    client: TestClient,
    headers: dict[str, str],
    store_id: str,
    run_id: str,
    action: str,
    *,
    expected: int = 200,
    **body: Any,
) -> dict[str, Any]:
    response = client.post(f"{_runs(store_id)}/{run_id}/{action}", json=body or None, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return answer


def _new_key(
    client: TestClient, master: dict[str, str], *, scopes: list[str] | None = None, **options: Any
) -> tuple[str, dict[str, str]]:
    body = {"key_name": "another", "scopes": scopes or ALL_KEY_SCOPES, **options}
    created = client.post(f"{API_ROOT}/keys", json=body, headers=master)
    assert created.status_code == 200, created.text
    return created.json()["id"], {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _budget(
    client: TestClient, master: dict[str, str], test_db: Session, limit: float | None = None, **limits: int
) -> None:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": limit, **limits}, headers=master)
    assert budget.status_code == 200, budget.text
    test_db.execute(update(User).where(User.user_id == "default").values(budget_id=budget.json()["budget_id"]))
    test_db.commit()


def _price(client: TestClient, master: dict[str, str], per_million: float) -> None:
    body = {"model_key": _LARGE, "input_price_per_million": per_million, "output_price_per_million": 0.0}
    assert client.post(f"{API_ROOT}/pricing", json=body, headers=master).status_code == 200


def _pause(test_db: Session, run_id: str) -> None:
    test_db.execute(
        update(VectorStoreReindex)
        .where(VectorStoreReindex.id == run_id)
        .values(status="paused", reason="budget", error="Raise it.", pauses=1)
    )
    test_db.commit()


def _lose(test_db: Session, fake_db: SearchFakeDatabases, store_id: str, file_id: str) -> None:
    """Its text is in no database and whoever attached it is gone, so it can only fail."""
    old = fake_db.state.collections[f"otari_{store_id}_v1"]
    for point_id in [point.id for point in old.values() if point.metadata["file_id"] == file_id]:
        del old[point_id]
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(attached_by=None))
    test_db.commit()


def test_a_re_index_is_started_followed_and_its_old_index_deleted(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    assert client.get(f"{_STORES}/{ready}", headers=api_key_header).json()["reindex"] is None
    started = _start(client, api_key_header, ready)
    assert started["object"] == "vector_store.reindex"
    assert (started["vector_store_id"], started["status"], started["error"]) == (ready, "queued", None)
    assert started["from"] == {"embedding_model": _SMALL, "embedding_dimension": 8}
    assert started["to"] == {"embedding_model": _LARGE, "embedding_dimension": None}
    assert started["file_counts"] == {"in_progress": 2, "completed": 0, "failed": 0, "cancelled": 0, "total": 2}
    assert started["skip_failed_files"] is False
    assert started["search_access"] == {"active_keys": 1, "keys_without_model": 0}
    assert (started["completed_at"], started["old_index_kept_until"]) == (None, None)
    run_id = started["id"]
    assert _get(client, api_key_header, ready, run_id) == {**started, "search_access": None}
    refused = _act(client, api_key_header, ready, run_id, "delete_old_index", expected=409)
    assert "queued" in refused["detail"]

    _drive(client, worker, clock)
    done = _get(client, api_key_header, ready, run_id)
    assert (done["status"], done["to"]["embedding_dimension"]) == ("completed", _WIDE)
    assert done["file_counts"] == {"in_progress": 0, "completed": 2, "failed": 0, "cancelled": 0, "total": 2}
    assert done["old_index_kept_until"] - done["completed_at"] == timedelta(days=7).total_seconds()
    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert (store["embedding_model"], store["reindex"]) == (_LARGE, {"id": run_id, "status": "completed"})
    listed = client.get(_STORES, headers=api_key_header).json()["data"]
    assert [entry["reindex"] for entry in listed] == [{"id": run_id, "status": "completed"}]

    assert _collection(fake_db, ready, 1)
    deleted = _act(client, api_key_header, ready, run_id, "delete_old_index")
    assert (deleted["status"], deleted["old_index_kept_until"]) == ("completed", None)
    assert _act(client, api_key_header, ready, run_id, "delete_old_index") == deleted
    assert run_removals(client, fake_db) == 1
    assert _collection(fake_db, ready, 1) is None
    assert _search(client, api_key_header, ready) == (200, set(filled))
    _drive(client, worker, clock, rounds=1)
    leading = select(VectorStoreJob.status).where(VectorStoreJob.kind == "reindex_store")
    assert test_db.execute(leading).scalar_one() == "succeeded"


def test_asking_twice_answers_one_re_index_and_another_model_is_refused(
    client: TestClient, api_key_header: dict[str, str], ready: str, filled: tuple[str, str]
) -> None:
    first = _start(client, api_key_header, ready)
    assert _start(client, api_key_header, ready)["id"] == first["id"]
    assert first["id"] in _start(client, api_key_header, ready, embedding_dimension=4, expected=409)["detail"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"embedding_model": _SMALL}, 400),
        ({"embedding_model": "nowhere:model"}, 400),
        ({"embedding_model": ""}, 422),
        ({"embedding_model": "a\x00b"}, 422),
        ({"embedding_dimension": 0}, 422),
    ],
    ids=["the-same", "unknown", "empty", "nul", "no-dimension"],
)
def test_a_target_a_store_cannot_move_to_is_refused_before_anything_starts(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, body: dict[str, Any], status: int
) -> None:
    _start(client, api_key_header, ready, expected=status, **body)
    assert test_db.query(VectorStoreReindex).count() == 0


def test_a_start_that_does_not_fit_the_budget_is_refused_and_spends_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    size = sum(row.usage_bytes for row in test_db.query(VectorStoreFile))
    _price(client, master_key_header, 1_000_000)
    whole = (size + 3) // 4
    billed = test_db.query(UsageLog).filter(UsageLog.status == "success").count()
    spent = sum(user.spend for user in test_db.query(User))
    _budget(client, master_key_header, test_db, float(spent) + whole - 1)
    refused = client.post(_runs(ready), json={"embedding_model": _LARGE}, headers=api_key_header)
    assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "budget_exceeded")
    assert test_db.query(VectorStoreReindex).count() == 0

    _budget(client, master_key_header, test_db, float(spent) + whole + 1)
    started = _start(client, api_key_header, ready)
    test_db.expire_all()
    assert test_db.query(User).filter(User.reserved != 0).count() == 0
    assert test_db.query(UsageLog).filter(UsageLog.status == "success").count() == billed
    assert embeddings.sent == []
    # Asking again for the one that runs is not a new cost to check.
    _budget(client, master_key_header, test_db, 0)
    assert _start(client, api_key_header, ready)["id"] == started["id"]


def test_two_starts_at_once_make_one_re_index(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other start lands while this one asks what it may spend, with the store not locked."""
    admit = PassthroughReindexPayments.admit
    first: list[str] = []

    async def overtaken(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        price = await admit(self, model, text_bytes=text_bytes)
        if not first:
            first.append("")
            answer = await asyncio.to_thread(_start, client, api_key_header, ready)
            first[0] = answer["id"]
        return price

    monkeypatch.setattr(PassthroughReindexPayments, "admit", overtaken)
    assert _start(client, api_key_header, ready)["id"] == first[0]
    assert test_db.query(VectorStoreReindex).count() == 1


def test_a_model_the_key_may_not_use_is_refused(
    client: TestClient, master_key_header: dict[str, str], ready: str, filled: tuple[str, str], test_db: Session
) -> None:
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    assert _start(client, headers, ready, expected=403)["detail"]
    assert test_db.query(VectorStoreReindex).count() == 0


@pytest.mark.parametrize("missing", [KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN])
def test_starting_and_resuming_need_the_scopes_of_an_attach(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    missing: KeyScope,
) -> None:
    scopes = [scope for scope in ALL_KEY_SCOPES if scope != missing]
    _key_id, headers = _new_key(client, master_key_header, scopes=scopes)
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    for path, body in ((_runs(ready), {"embedding_model": _LARGE}), (f"{_runs(ready)}/{run_id}/resume", None)):
        refused = client.post(path, json=body, headers=headers)
        assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "key_scope_missing")
        assert f'scope="{missing.value}"' in refused.headers["WWW-Authenticate"]
    assert _get(client, headers, ready, run_id)["status"] == "paused"
    # Stopping one spends nothing.
    _act(client, headers, ready, run_id, "cancel", expected=403 if missing == KeyScope.VECTOR_STORES_WRITE else 200)


def test_any_key_reaching_a_shared_store_re_indexes_it_and_a_private_one_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
) -> None:
    _key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])
    _start(client, headers, ready, expected=404)
    shared = client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
    assert shared.status_code == 200
    run_id = _start(client, headers, ready)["id"]
    assert _get(client, api_key_header, ready, run_id)["status"] == "queued"


def test_a_re_index_is_only_found_under_its_own_store(
    client: TestClient, api_key_header: dict[str, str], ready: str, filled: tuple[str, str]
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    other = client.post(_STORES, json={"name": "other"}, headers=api_key_header).json()["id"]
    for path in (
        f"{_runs(other)}/{run_id}",
        f"{_runs(other)}/{run_id}/files",
        f"{_runs(ready)}/vsri_none",
        f"{_runs(ready)}/a%00b",
    ):
        assert client.get(path, headers=api_key_header).status_code == 404
    for action in ("resume", "cancel", "delete_old_index"):
        _act(client, api_key_header, other, run_id, action, expected=404)
    assert client.get(_runs(other), params={"after": run_id}, headers=api_key_header).status_code == 404
    assert _get(client, api_key_header, ready, run_id)["status"] == "queued"


def test_search_access_counts_the_keys_that_search_the_store_now(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    _new_key(client, master_key_header, allowed_models=[_SMALL])
    _new_key(client, master_key_header, allowed_models=["openai:*"])
    _new_key(client, master_key_header, allowed_models=[_SMALL], scopes=["vector-stores:read", "inference:run"])
    _new_key(client, master_key_header, allowed_models=[_SMALL], user_id=test_user["user_id"])
    # It cannot search the store as it is, so it loses nothing.
    _new_key(client, master_key_header, allowed_models=[_LARGE])
    off, _headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    expired, _headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    test_db.execute(update(APIKey).where(APIKey.id == off).values(is_active=False))
    test_db.execute(
        update(APIKey).where(APIKey.id == expired).values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
    )
    test_db.commit()
    assert _start(client, api_key_header, ready)["search_access"] == {"active_keys": 3, "keys_without_model": 1}
    client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
    assert _start(client, api_key_header, ready)["search_access"] == {"active_keys": 4, "keys_without_model": 2}

    # A key with no list of its own has its user's. A blocked user searches nothing.
    test_db.execute(update(User).where(User.user_id == "default").values(allowed_models=[_LARGE]))
    test_db.execute(update(User).where(User.user_id == test_user["user_id"]).values(blocked=True))
    test_db.commit()
    assert _start(client, api_key_header, ready)["search_access"] == {"active_keys": 2, "keys_without_model": 1}


def test_a_paused_re_index_says_why_and_the_key_that_resumes_it_pays(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    _act(client, api_key_header, ready, run_id, "resume", expected=409)
    _pause(test_db, run_id)
    paused = _get(client, api_key_header, ready, run_id)
    assert (paused["status"], paused["error"]) == ("paused", {"code": "budget", "message": "Raise it."})
    second, headers = _new_key(client, master_key_header)

    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 1)
    _act(client, headers, ready, run_id, "resume", expected=403)
    assert _get(client, api_key_header, ready, run_id)["status"] == "paused"
    test_db.execute(update(User).values(budget_id=None))
    test_db.commit()

    resumed = _act(client, headers, ready, run_id, "resume")
    assert (resumed["status"], resumed["error"]) == ("queued", None)
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, run_id)["status"] == "completed"
    payers = select(UsageLog.api_key_id).where(UsageLog.model == "text-embedding-3-large", UsageLog.status == "success")
    assert set(test_db.execute(payers).scalars()) == {second}


def test_a_file_that_fails_is_counted_and_left_out_once_that_is_asked(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _lose(test_db, fake_db, ready, filled[1])
    run_id = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    paused = _get(client, api_key_header, ready, run_id)
    assert (paused["status"], paused["error"]["code"]) == ("paused", "files_failed")
    assert paused["file_counts"] == {"in_progress": 0, "completed": 1, "failed": 1, "cancelled": 0, "total": 2}

    # What is left costs nothing without the file, and does not fit with it.
    _price(client, master_key_header, 1_000_000)
    spent = sum(user.spend for user in test_db.query(User))
    _budget(client, master_key_header, test_db, float(spent) + 1)
    _act(client, api_key_header, ready, run_id, "resume", expected=403)
    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    _drive(client, worker, clock)
    done = _get(client, api_key_header, ready, run_id)
    # What that resume left out is no allowance for later failures.
    assert done["skip_failed_files"] is False
    assert (done["status"], done["file_counts"]["completed"], done["file_counts"]["failed"]) == ("completed", 1, 1)
    assert _file(client, api_key_header, ready, filled[1])["status"] == "failed"


def test_cancelling_keeps_the_store_as_it_is(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    # Prepares the new index, then queues the files.
    for _ in range(2):
        assert _steer(client, worker)
    cancelled = _act(client, api_key_header, ready, run_id, "cancel")
    assert (cancelled["status"], cancelled["error"]) == ("cancelled", None)
    assert cancelled["file_counts"] == {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 2, "total": 2}
    assert _act(client, api_key_header, ready, run_id, "cancel") == cancelled
    _act(client, api_key_header, ready, run_id, "resume", expected=409)
    run_removals(client, fake_db)
    assert _collection(fake_db, ready, 2) is None
    assert _store_row(test_db, ready).embedding_model == _SMALL
    assert _search(client, api_key_header, ready) == (200, set(filled))

    again = _start(client, api_key_header, ready)["id"]
    assert again != run_id
    _drive(client, worker, clock)
    refused = _act(client, api_key_header, ready, again, "cancel", expected=409)
    assert "completed" in refused["detail"]


def test_deleting_the_old_index_shows_a_file_still_only_in_it_as_failed(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    run_id = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    _ends_late(test_db, late, completed=True)
    _act(client, api_key_header, ready, run_id, "delete_old_index")
    shown = _file(client, api_key_header, ready, late)
    assert (shown["status"], "left out" in shown["last_error"]["message"]) == ("failed", True)
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": late}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _work(client, worker)
    assert late in _search(client, api_key_header, ready)[1]


def test_re_indexes_are_listed_a_page_at_a_time(
    client: TestClient, api_key_header: dict[str, str], ready: str, filled: tuple[str, str], test_db: Session
) -> None:
    made = []
    for age in (3, 2, 1):
        run_id = _start(client, api_key_header, ready)["id"]
        _act(client, api_key_header, ready, run_id, "cancel")
        at = datetime.now(UTC) - timedelta(hours=age)
        test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == run_id).values(created_at=at))
        test_db.commit()
        made.append(run_id)

    def page(**params: Any) -> tuple[list[str], bool]:
        answer = client.get(_runs(ready), params=params, headers=api_key_header)
        assert answer.status_code == 200, answer.text
        body = answer.json()
        ids = [run["id"] for run in body["data"]]
        assert (body["first_id"], body["last_id"]) == (ids[0], ids[-1])
        return ids, body["has_more"]

    assert page() == (made[::-1], False)
    assert page(limit=2) == ([made[2], made[1]], True)
    assert page(limit=2, after=made[1]) == ([made[0]], False)
    assert page(limit=1, before=made[0]) == ([made[1]], True)
    assert page(order="asc", limit=2) == ([made[0], made[1]], True)
    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert store["reindex"] == {"id": made[2], "status": "cancelled"}


def test_a_store_being_deleted_is_not_re_indexed(
    client: TestClient, api_key_header: dict[str, str], ready: str, filled: tuple[str, str], test_db: Session
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(removing_at=datetime.now(UTC)))
    test_db.commit()
    _start(client, api_key_header, ready, expected=409)
    _estimate(client, api_key_header, ready, expected=409)
    for action in ("resume", "cancel", "delete_old_index"):
        _act(client, api_key_header, ready, run_id, action, expected=409)


def _estimate(
    client: TestClient, headers: dict[str, str], store_id: str, *, expected: int = 200, **body: Any
) -> dict[str, Any]:
    response = client.post(f"{_runs(store_id)}/estimate", json={"embedding_model": _LARGE, **body}, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return answer


def test_an_estimate_prices_a_re_index_and_starts_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1_000_000)
    # Priced though the budget has nothing left: that is what the caller asks before raising it.
    _budget(client, master_key_header, test_db, 0)
    rows = test_db.query(VectorStoreFile).all()
    size, chunks = sum(row.usage_bytes for row in rows), sum(row.chunk_count for row in rows)
    usage = test_db.query(UsageLog).count()

    estimate = _estimate(client, api_key_header, ready, embedding_dimension=12)
    tokens = (size + 3) // 4
    assert estimate == {
        "object": "vector_store.reindex.estimate",
        "vector_store_id": ready,
        "from": {"embedding_model": _SMALL, "embedding_dimension": 8},
        "to": {"embedding_model": _LARGE, "embedding_dimension": 12},
        "file_count": 2,
        "estimated_tokens": tokens,
        "estimated_cost_usd": f"{tokens}.000000",
        "estimated_index_bytes": size + chunks * 12 * 4,
        # Four fifths of the 8,191 the model takes, since Otari's counts are estimates.
        "passages_split_above_tokens": 6552,
        "search_access": {"active_keys": 1, "keys_without_model": 0},
    }
    assert _estimate(client, api_key_header, ready)["estimated_index_bytes"] is None
    test_db.expire_all()
    assert (test_db.query(VectorStoreReindex).count(), test_db.query(UsageLog).count()) == (0, usage)
    assert (embeddings.sent, test_db.query(User).filter(User.reserved != 0).count()) == ([], 0)


def test_an_estimate_is_refused_where_the_start_would_be_for_another_reason_than_money(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str
) -> None:
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    _estimate(client, headers, ready, expected=403)
    _estimate(client, api_key_header, ready, expected=400, embedding_model=_SMALL)
    _estimate(client, api_key_header, ready, expected=400, embedding_model="nowhere:model")
    _estimate(client, api_key_header, "vs_none", expected=404)


def test_an_estimate_needs_only_to_read_the_store(
    client: TestClient, master_key_header: dict[str, str], ready: str, filled: tuple[str, str]
) -> None:
    _key_id, headers = _new_key(client, master_key_header, scopes=["vector-stores:read"])
    assert _estimate(client, headers, ready)["file_count"] == 2
    _start(client, headers, ready, expected=403)


class _NoMoney:
    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        return None

    async def require_funds_on_deposit(self, **_call: Any) -> None:
        raise InsufficientFundsError(Decimal(0))


def test_an_estimate_gives_the_hosted_price_and_checks_the_model_whatever_the_balance(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deployment pays for this model, at its own price: the organization's one is for calls on its own key."""
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "providers", {name: own for name, own in config.providers.items() if name != "openai"})
    bind_model_provider(client, HostedModelProvider("openai"))
    cast(Any, client.app).state.container.bind(BillingPort, lambda _session: _NoMoney())
    _price(client, master_key_header, 1_000_000)
    organization = test_db.query(Organization).one()
    test_db.add(
        OrganizationModelPricing(
            organization_id=organization.id,
            model_key=_LARGE,
            effective_from=datetime.now(UTC) - timedelta(days=1),
            input_price_per_million=Decimal(5_000_000),
            output_price_per_million=Decimal(0),
        )
    )
    test_db.commit()
    estimate = _estimate(client, api_key_header, ready)
    assert estimate["estimated_cost_usd"] == f"{estimate['estimated_tokens']}.000000"
    assert client.post(_runs(ready), json={"embedding_model": _LARGE}, headers=api_key_header).status_code == 402
    monkeypatch.setattr("gateway.services.catalog._model_type.listed_model_type", lambda _instance, _model: "chat")
    _estimate(client, api_key_header, ready, expected=400, embedding_model="openai:gpt-4o")


def test_a_model_with_no_price_is_estimated_at_null_and_not_started_where_prices_are_required(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cast(Any, client.app).state.config, "require_pricing", True)
    assert _estimate(client, api_key_header, ready)["estimated_cost_usd"] is None
    _start(client, api_key_header, ready, expected=402)


def test_an_estimate_for_a_re_index_under_way_is_of_what_is_left(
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
    _start(client, api_key_header, ready)
    _drive(client, worker, clock)
    assert _estimate(client, api_key_header, ready)["file_count"] == 1
    _estimate(client, api_key_header, ready, expected=400, embedding_model=_SMALL)
    # Another model is answered too, though it could not start now.
    assert _estimate(client, api_key_header, ready, embedding_dimension=4)["file_count"] == 2


def test_a_re_index_adds_up_what_its_calls_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1000)
    expected = _estimate(client, api_key_header, ready)["estimated_cost_usd"]
    started = _start(client, api_key_header, ready)
    assert (started["estimated_cost_usd"], started["cost_usd"]) == (expected, None)
    _drive(client, worker, clock)
    billed = select(UsageLog.cost).where(UsageLog.model == "text-embedding-3-large", UsageLog.status == "success")
    costs = [cost for cost in test_db.execute(billed).scalars() if cost is not None]
    # The samples that measure the model are part of it.
    assert len(costs) > len(filled)
    done = _get(client, api_key_header, ready, started["id"])
    assert done["cost_usd"] == f"{sum(costs):.6f}"
    assert done["estimated_cost_usd"] == expected


def test_the_files_of_a_re_index_say_how_each_fared(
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
    run_id = _start(client, api_key_header, ready)["id"]

    def files(**params: Any) -> list[dict[str, Any]]:
        answer = client.get(f"{_runs(ready)}/{run_id}/files", params=params, headers=api_key_header)
        assert answer.status_code == 200, answer.text
        data: list[dict[str, Any]] = answer.json()["data"]
        return data

    # Not queued yet, and part of it all the same, as in its file_counts.
    assert {entry["id"]: entry["status"] for entry in files()} == dict.fromkeys(filled, "in_progress")
    _drive(client, worker, clock)
    [failed] = files(filter="failed")
    assert (failed["id"], failed["object"], failed["reindex_id"]) == (filled[1], "vector_store.reindex.file", run_id)
    assert (failed["skipped"], failed["last_error"]["code"]) == (False, "invalid_file")
    assert failed["last_error"]["message"]
    [brought] = files(filter="completed")
    assert (brought["id"], brought["skipped"], brought["last_error"]) == (filled[0], False, None)
    assert files(filter="cancelled") == []

    newest = files(limit=1)
    assert files(limit=1, after=newest[0]["id"]) == [entry for entry in files() if entry != newest[0]]
    assert files(order="asc") == files()[::-1]
    path = f"{_runs(ready)}/{run_id}/files"
    assert client.get(path, params={"after": "file-none"}, headers=api_key_header).status_code == 404
    assert client.get(path, params={"filter": "skipped"}, headers=api_key_header).status_code == 422

    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    assert [entry["skipped"] for entry in files(filter="failed")] == [True]
    _drive(client, worker, clock)
    assert {entry["id"]: (entry["status"], entry["skipped"]) for entry in files()} == {
        filled[0]: ("completed", False),
        filled[1]: ("failed", True),
    }


def test_the_files_of_a_cancelled_re_index_are_cancelled(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    for _ in range(2):
        assert _steer(client, worker)
    _act(client, api_key_header, ready, run_id, "cancel")
    answer = client.get(f"{_runs(ready)}/{run_id}/files", params={"filter": "cancelled"}, headers=api_key_header)
    assert {entry["id"] for entry in answer.json()["data"]} == set(filled)


@pytest.mark.parametrize(
    ("options", "left_out"),
    [
        ({}, {"first"}),
        ({"skip_failed_files": True}, {"first", "second"}),
        ({"retry_skipped_files": True}, set()),
        ({"skip_failed_files": True, "retry_skipped_files": True}, {"second"}),
    ],
    ids=["plain", "skip-new", "retry-old", "both"],
)
def test_a_resume_keeps_skipped_files_out_unless_asked(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, bool],
    left_out: set[str],
) -> None:
    """One file fails and is skipped, another fails after that, and then the model takes both."""
    texts = {"first": "A first harbor note.", "second": "A second harbor note."}
    named = {_attach(client, api_key_header, ready, content=text.encode()): name for name, text in texts.items()}
    _work(client, worker)
    refused = {"first"}

    def fails(model: str, sent: list[str]) -> Exception | None:
        if model == _LARGE and any(texts[name] in text for name in refused for text in sent):
            return InvalidRequestError("content policy", provider_name="openai")
        return None

    embeddings.fails = fails
    run_id = _start(client, api_key_header, ready)["id"]
    second = next(file_id for file_id, name in named.items() if name == "second")
    for _ in range(2):
        assert _steer(client, worker)
    # Kept back until the first one is skipped.
    held = update(VectorStoreJob).where(VectorStoreJob.file_id == second, VectorStoreJob.kind == "reindex_file")
    test_db.execute(held.values(run_after=clock() + timedelta(days=1)))
    test_db.commit()
    _work(client, worker)
    _pause(test_db, run_id)
    refused.add("second")
    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    _drive(client, worker, clock)
    paused = _get(client, api_key_header, ready, run_id)
    assert (paused["status"], paused["file_counts"]["failed"]) == ("paused", 2)

    refused.clear()
    asked: list[int] = []

    async def noted(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        asked.append(text_bytes)
        return EmbeddingPrice(None)

    for ask in ("admit", "price"):
        monkeypatch.setattr(PassthroughReindexPayments, ask, noted)
    sizes = {name: _file(client, api_key_header, ready, file_id)["usage_bytes"] for file_id, name in named.items()}
    _act(client, api_key_header, ready, run_id, "resume", **options)
    assert asked == [sum(size for name, size in sizes.items() if name not in left_out)]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, run_id)["status"] == "completed"
    failed = {
        name for file_id, name in named.items() if _file(client, api_key_header, ready, file_id)["status"] == "failed"
    }
    assert failed == left_out


def test_a_start_and_a_resume_are_held_to_the_token_limit_whatever_the_model_costs(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    size = sum(row.usage_bytes for row in test_db.query(VectorStoreFile))
    whole = (size + 3) // 4
    used = sum(user.current_tokens for user in test_db.query(User))

    def limit(tokens: int) -> None:
        _budget(client, master_key_header, test_db, token_limit=used + tokens)

    limit(whole - 1)
    refused = client.post(_runs(ready), json={"embedding_model": _LARGE}, headers=api_key_header)
    assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "budget_exceeded")
    # A free model is held to it too.
    _price(client, master_key_header, 0)
    _start(client, api_key_header, ready, expected=403)
    assert _estimate(client, api_key_header, ready)["estimated_tokens"] == whole
    limit(whole)
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    limit(whole - 1)
    _act(client, api_key_header, ready, run_id, "resume", expected=403)
    limit(whole)
    _act(client, api_key_header, ready, run_id, "resume")
    test_db.expire_all()
    assert test_db.query(User).filter(User.reserved_tokens != 0).count() == 0


def test_a_request_limit_is_asked_for_one_more_request_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    used = sum(user.current_requests for user in test_db.query(User))
    _budget(client, master_key_header, test_db, request_limit=used)
    _start(client, api_key_header, ready, expected=403)
    _budget(client, master_key_header, test_db, request_limit=used + 1)
    _start(client, api_key_header, ready)


def test_a_resume_with_nothing_left_to_embed_needs_no_budget(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _lose(test_db, fake_db, ready, filled[1])
    _price(client, master_key_header, 1)
    run_id = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    _budget(client, master_key_header, test_db, 0)
    _act(client, api_key_header, ready, run_id, "resume", expected=403)
    _key_id, barred = _new_key(client, master_key_header, allowed_models=[_SMALL])
    _act(client, barred, ready, run_id, "resume", expected=403, skip_failed_files=True)
    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, run_id)["status"] == "completed"


def test_a_resume_before_the_model_is_measured_needs_a_budget_for_that(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    _price(client, master_key_header, 1)
    _budget(client, master_key_header, test_db, 0)
    _act(client, api_key_header, ready, run_id, "resume", expected=403)


def test_a_resume_pays_for_a_file_that_failed_after_the_pause_though_it_skips_the_others(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lose(test_db, fake_db, ready, filled[1])
    run_id = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    late = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[1])
    test_db.execute(late.values(failed_after_pauses=1))
    test_db.commit()
    asked: list[int] = []

    async def noted(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        asked.append(text_bytes)
        return EmbeddingPrice(None)

    monkeypatch.setattr(PassthroughReindexPayments, "admit", noted)
    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    assert asked == [_file(client, api_key_header, ready, filled[1])["usage_bytes"]]
    job = select(VectorStoreJob.status).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[1])
    assert test_db.execute(job).scalar_one() == "queued"


def test_the_allowance_a_re_index_started_with_is_shown_and_asking_again_does_not_change_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
) -> None:
    run_id = _start(client, api_key_header, ready, skip_failed_files=True)["id"]
    _key_id, headers = _new_key(client, master_key_header)
    assert _get(client, headers, ready, run_id)["skip_failed_files"] is True
    again = _start(client, headers, ready)
    assert (again["id"], again["skip_failed_files"]) == (run_id, True)


def test_an_upload_that_ends_while_files_are_counted_does_not_unbalance_the_counts(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    run_id = _start(client, api_key_header, ready)["id"]
    count = VectorStoreFileRepository.count_completed

    async def then_one_more(self: VectorStoreFileRepository, store_id: str) -> int:
        counted = await count(self, store_id)
        _ends_late(test_db, late, completed=True)
        return counted

    monkeypatch.setattr(VectorStoreFileRepository, "count_completed", then_one_more)
    counts = _get(client, api_key_header, ready, run_id)["file_counts"]
    assert counts == {"in_progress": 2, "completed": 0, "failed": 0, "cancelled": 0, "total": 2}


def test_a_model_already_in_use_is_refused_as_such_while_another_re_index_is_under_way(
    client: TestClient, api_key_header: dict[str, str], ready: str, filled: tuple[str, str]
) -> None:
    _start(client, api_key_header, ready)
    for ask in (_start, _estimate):
        assert "already uses" in ask(client, api_key_header, ready, expected=400, embedding_model=_SMALL)["detail"]


def test_a_key_with_no_user_is_answered_as_a_search_answers_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
    key_id, nobody = _new_key(client, master_key_header)
    test_db.execute(update(APIKey).where(APIKey.id == key_id).values(user_id=None))
    test_db.commit()
    search = client.post(f"{_STORES}/{ready}/search", json={"query": "harbor"}, headers=nobody)
    assert search.json()["detail"] == "API key has no associated user"
    for ask in (_start, _estimate):
        assert ask(client, nobody, ready, expected=search.status_code) == search.json()
    assert test_db.query(VectorStoreReindex).count() == 0


def test_a_file_with_a_passage_too_long_for_the_new_model_fails_as_an_upload_does(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
) -> None:
    long = _attach(client, api_key_header, ready, content=b"zzzz " * 20)
    _work(client, worker)

    def too_long(*models: str) -> None:
        embeddings.fails = lambda model, texts: (
            ContextLengthExceededError("too long", provider_name="openai")
            if model in models and any("z" in text for text in texts)
            else None
        )

    too_long(_LARGE)
    run_id = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    path = f"{_runs(ready)}/{run_id}/files"
    [failed] = client.get(path, params={"filter": "failed"}, headers=api_key_header).json()["data"]
    assert failed["id"] == long
    _act(client, api_key_header, ready, run_id, "cancel")
    too_long(_SMALL)
    upload = _attach(client, api_key_header, ready, content=b"zzzz " * 20)
    _work(client, worker)
    refused = _file(client, api_key_header, ready, upload)["last_error"]
    assert failed["last_error"] == refused
    assert refused["code"] == "invalid_file"


def test_the_old_index_stays_while_another_re_index_can_still_need_it(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    first = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    second = _start(client, api_key_header, ready, embedding_model=_SMALL)["id"]
    assert second in _act(client, api_key_header, ready, first, "delete_old_index", expected=409)["detail"]
    _pause(test_db, second)
    _act(client, api_key_header, ready, first, "delete_old_index", expected=409)
    _act(client, api_key_header, ready, second, "cancel")
    deleted = _act(client, api_key_header, ready, first, "delete_old_index")
    assert deleted["old_index_kept_until"] is None
    # Once it is deleted, asking again changes nothing, whatever is under way.
    _start(client, api_key_header, ready, embedding_model=_SMALL)
    assert _act(client, api_key_header, ready, first, "delete_old_index") == deleted


@pytest.mark.parametrize("status", ["in_progress", "paused", "failed", "cancelled"])
def test_only_a_completed_re_index_has_an_old_index_to_delete(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    status: str,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == run_id).values(status=status))
    test_db.commit()
    assert status in _act(client, api_key_header, ready, run_id, "delete_old_index", expected=409)["detail"]


@pytest.mark.parametrize("who", ["another-workspace", "not-the-owner"])
def test_a_store_a_key_does_not_reach_is_missing_on_every_route(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    who: str,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    if who == "another-workspace":
        # Shared with its own workspace, and the key is the owner's.
        client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
        elsewhere = Workspace(name="Elsewhere", organization_id=test_db.query(Organization).one().id)
        test_db.add(elsewhere)
        test_db.commit()
        _key_id, headers = _new_key(client, master_key_header, workspace_id=str(elsewhere.id))
    else:
        _key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])

    def answers(store_id: str) -> list[tuple[int, Any]]:
        runs, body = _runs(store_id), {"embedding_model": _LARGE}
        sent = [client.post(path, json=body, headers=headers) for path in (runs, f"{runs}/estimate")]
        sent += [client.get(path, headers=headers) for path in (runs, f"{runs}/{run_id}", f"{runs}/{run_id}/files")]
        for action in ("resume", "cancel", "delete_old_index", "roll_back"):
            sent.append(client.post(f"{runs}/{run_id}/{action}", headers=headers))
        return [(answer.status_code, answer.json()) for answer in sent]

    hidden = answers(ready)
    assert [status for status, _body in hidden] == [404] * 9
    assert hidden == answers("vs_none")
    assert _get(client, api_key_header, ready, run_id)["status"] == "paused"


def test_a_cancelled_re_index_keeps_what_it_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1000)
    run_id = _start(client, api_key_header, ready)["id"]
    for _ in range(2):
        assert _steer(client, worker)
    _work(client, worker)
    cancelled = _act(client, api_key_header, ready, run_id, "cancel")
    billed = select(UsageLog.cost).where(UsageLog.model == "text-embedding-3-large", UsageLog.status == "success")
    spent = sum(cost for cost in test_db.execute(billed).scalars() if cost is not None)
    assert spent > 0
    assert cancelled["cost_usd"] == f"{spent:.6f}"


def test_a_key_that_may_not_use_the_model_does_not_resume(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    _pause(test_db, run_id)
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL])
    refused = client.post(f"{_runs(ready)}/{run_id}/resume", headers=headers)
    assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "model_not_allowed")
    assert _get(client, api_key_header, ready, run_id)["status"] == "paused"


_OLD = "old:text-embedding-3-large"


@pytest.fixture
def named(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Points ``docs-embed`` at a model, or at none, with or without the provider ``old`` configured."""
    config = cast(Any, client.app).state.config
    providers = dict(config.providers)

    def point(target: str | None, *, old: bool = True) -> None:
        extra = {"old": {"provider_type": "openai", "api_key": "sk-test-old"}} if old else {}
        monkeypatch.setattr(config, "providers", providers | extra)
        monkeypatch.setattr(config, "aliases", {} if target is None else {"docs-embed": target})

    point(_OLD)
    return point


@pytest.mark.parametrize("now", [_SMALL, None], ids=["repointed", "deleted"])
def test_a_resume_asks_for_the_model_the_new_index_is_made_with_whatever_its_name_reaches_now(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    named: Callable[..., None],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    now: str | None,
) -> None:
    run_id = _start(client, api_key_header, ready, embedding_model="docs-embed")["id"]
    assert _steer(client, worker)
    _pause(test_db, run_id)
    named(now)
    embeddings.sent.clear()
    _key_id, barred = _new_key(client, master_key_header, allowed_models=[_SMALL])
    _act(client, barred, ready, run_id, "resume", expected=403)
    _act(client, api_key_header, ready, run_id, "resume")
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, run_id)["status"] == "completed"
    assert {model for model, _texts in embeddings.sent} == {_LARGE}


def test_a_resume_is_refused_once_the_model_of_the_new_index_is_gone_though_nothing_is_left_to_embed(
    client: TestClient,
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    run_id = _start(client, api_key_header, ready, embedding_model="docs-embed")["id"]
    for _ in range(2):
        assert _steer(client, worker)
    _work(client, worker)
    _pause(test_db, run_id)
    named(_SMALL, old=False)
    _act(client, api_key_header, ready, run_id, "resume", expected=400)
    assert _get(client, api_key_header, ready, run_id)["status"] == "paused"
    named(None)
    _act(client, api_key_header, ready, run_id, "resume")


def test_the_files_of_a_re_index_are_listed_a_page_at_a_time(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    ids = [*filled, _attach(client, api_key_header, ready, content=b"A third harbor note.")]
    _work(client, worker)
    for age, file_id in zip((3, 2, 1), ids, strict=True):
        at = datetime.now(UTC) - timedelta(hours=age)
        test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(created_at=at))
    test_db.commit()
    run_id = _start(client, api_key_header, ready)["id"]

    def page(**params: Any) -> tuple[list[str], bool]:
        body = client.get(f"{_runs(ready)}/{run_id}/files", params=params, headers=api_key_header).json()
        listed = [entry["id"] for entry in body["data"]]
        assert (body["first_id"], body["last_id"]) == ((listed[0], listed[-1]) if listed else (None, None))
        return listed, body["has_more"]

    assert page() == (ids[::-1], False)
    assert page(limit=2) == ([ids[2], ids[1]], True)
    assert page(limit=2, after=ids[1]) == ([ids[0]], False)
    assert page(limit=1, before=ids[0]) == ([ids[1]], True)
    assert page(limit=2, before=ids[0]) == ([ids[2], ids[1]], False)
    assert page(order="asc", limit=2) == ([ids[0], ids[1]], True)
    assert page(filter="failed") == ([], False)


@pytest.mark.parametrize("gone", ["key", "user"])
@pytest.mark.parametrize("asked", ["start", "resume"])
def test_a_key_or_user_deleted_while_its_budget_is_checked_changes_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    asked: str,
    gone: str,
) -> None:
    client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
    key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])
    run_id = ""
    if asked == "resume":
        run_id = _start(client, api_key_header, ready)["id"]
        _pause(test_db, run_id)
    admit = PassthroughReindexPayments.admit

    async def then_gone(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        price = await admit(self, model, text_bytes=text_bytes)
        test_db.execute(delete(APIKey).where(APIKey.id == key_id))
        if gone == "user":
            test_db.execute(delete(UsageLog).where(UsageLog.user_id == test_user["user_id"]))
            test_db.execute(delete(User).where(User.user_id == test_user["user_id"]))
        test_db.commit()
        return price

    monkeypatch.setattr(PassthroughReindexPayments, "admit", then_gone)
    if asked == "start":
        _start(client, headers, ready, expected=401)
        assert test_db.query(VectorStoreReindex).count() == 0
    else:
        _act(client, headers, ready, run_id, "resume", expected=401)
        assert _get(client, api_key_header, ready, run_id)["status"] == "paused"


def test_a_catalog_id_is_counted_by_the_offering_its_calls_are_billed_for(
    client: TestClient, master_key_header: dict[str, str], ready: str, filled: tuple[str, str]
) -> None:
    """The cheapest offering makes no embeddings, and the next one is not allowed to this key."""
    unable, barred = "anthropic:text-embedding-3-large", "mistral:text-embedding-3-large"
    names = (unable, barred, _LARGE)
    rows = [
        catalog.OfferingRow(name, name.partition(":")[0], name.partition(":")[0], cost)
        for cost, name in enumerate(names, 1)
    ]
    named = "acme/text-embedding-3-large"
    catalog.set_selector_index(catalog.build_selector_index(rows, {named: ("text-embedding-3-large", names)}))
    try:
        _key_id, headers = _new_key(client, master_key_header, allowed_models=[_SMALL, _LARGE])
        estimate = _estimate(client, headers, ready, embedding_model=named)
    finally:
        catalog.reset_selector_index()
    # The key itself keeps its search: it is allowed the offering its calls reach.
    assert estimate["search_access"] == {"active_keys": 2, "keys_without_model": 0}
    assert estimate["passages_split_above_tokens"] == 6552


def test_a_call_cancelled_while_it_is_charged_still_reports_its_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    workspace_id: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _price(client, master_key_header, 1_000_000)
    app = cast(Any, client.app)
    reconcile = reconcile_reservation
    calls: list[asyncio.Task[Any]] = []
    costs: list[Decimal | None] = []

    async def cancelled_meanwhile(*args: Any, **kwargs: Any) -> None:
        calls[0].cancel()
        await reconcile(*args, **kwargs)

    async def send() -> None:
        return None

    async def billed(cost: Decimal | None) -> None:
        costs.append(cost)

    async def embed() -> None:
        embedder = GatewayEmbedder(app, app.state.config)
        acting = await embedder.identify(api_key_obj["id"], uuid.UUID(workspace_id), api_key_obj["user_id"])
        call = embedder.embed(acting, _LARGE, ["harbor"], None, before_sending=send, billed=billed)
        calls.append(asyncio.create_task(call))
        with pytest.raises(asyncio.CancelledError):
            await calls[0]

    monkeypatch.setattr(_passthrough, "reconcile_reservation", cancelled_meanwhile)
    portal = client.portal
    assert portal is not None
    portal.call(embed)
    charged = test_db.execute(select(UsageLog.cost).where(UsageLog.status == "success")).scalar_one()
    assert charged
    assert costs == [charged]


def test_a_start_whose_hold_is_not_given_back_is_refused(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fails(*_args: Any) -> None:
        raise RuntimeError("the database went away")

    with monkeypatch.context() as patched:
        patched.setattr(_passthrough, "refund_reservation", fails)
        assert "Retry later" in _start(client, api_key_header, ready, expected=503)["detail"]
    assert test_db.query(VectorStoreReindex).count() == 0
    _start(client, api_key_header, ready)


@pytest.mark.parametrize("now", [_SMALL, None], ids=["repointed", "deleted"])
def test_an_estimate_of_a_re_index_under_way_is_for_the_model_its_index_is_made_with(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    named: Callable[..., None],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    now: str | None,
) -> None:
    price = {"model_key": _OLD, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
    assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
    _new_key(client, master_key_header, allowed_models=[_SMALL])
    _start(client, api_key_header, ready, embedding_model="docs-embed")
    assert _steer(client, worker)
    before = _estimate(client, api_key_header, ready, embedding_model="docs-embed")
    assert before["estimated_cost_usd"] == f"{before['estimated_tokens']}.000000"
    assert before["search_access"] == {"active_keys": 2, "keys_without_model": 1}
    named(now)
    assert _estimate(client, api_key_header, ready, embedding_model="docs-embed") == before


def _uploads_end_while_asked(monkeypatch: pytest.MonkeyPatch, test_db: Session, late: list[str]) -> list[int]:
    """One of these files becomes searchable each time a key is asked what it may spend; the sizes asked about."""
    asked: list[int] = []
    for name in ("admit", "price"):
        ask = getattr(PassthroughReindexPayments, name)

        async def overtaken(
            self: PassthroughReindexPayments, model: str, *, text_bytes: int, ask: Any = ask
        ) -> EmbeddingPrice:
            asked.append(text_bytes)
            price: EmbeddingPrice = await ask(self, model, text_bytes=text_bytes)
            if late:
                _ends_late(test_db, late.pop(0), completed=True)
            return price

        monkeypatch.setattr(PassthroughReindexPayments, name, overtaken)
    return asked


def test_a_start_asks_again_for_an_upload_that_ended_while_it_asked(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes = {file_id: _file(client, api_key_header, ready, file_id)["usage_bytes"] for file_id in filled}
    _price(client, master_key_header, 1_000_000)
    spent = sum(user.spend for user in test_db.query(User))
    _ends_late(test_db, filled[0], completed=False)
    # Enough for the file that is ready, and not for both.
    _budget(client, master_key_header, test_db, float(spent) + (sizes[filled[1]] + 3) // 4 + 1)
    asked = _uploads_end_while_asked(monkeypatch, test_db, [filled[0]])
    _start(client, api_key_header, ready, expected=403)
    assert asked == [sizes[filled[1]], sum(sizes.values())]
    assert test_db.query(VectorStoreReindex).count() == 0


def test_a_start_goes_on_when_uploads_keep_ending_while_it_asks(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = [_attach(client, api_key_header, ready, content=f"Harbor note {n}.".encode()) for n in range(4)]
    _work(client, worker)
    for file_id in late:
        _ends_late(test_db, file_id, completed=False)
    asked = _uploads_end_while_asked(monkeypatch, test_db, late)
    _start(client, api_key_header, ready)
    assert len(asked) == 3
    assert asked == sorted(set(asked))


def test_a_resume_with_nothing_left_asks_what_the_key_may_spend_once_an_upload_ends(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A harbor note that ends late.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    run_id = _start(client, api_key_header, ready)["id"]
    for _ in range(2):
        assert _steer(client, worker)
    _work(client, worker)
    _pause(test_db, run_id)
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 0)
    asked = _uploads_end_while_asked(monkeypatch, test_db, [late])
    _act(client, api_key_header, ready, run_id, "resume", expected=403)
    assert [size > 0 for size in asked] == [False, True]
    assert _get(client, api_key_header, ready, run_id)["status"] == "paused"


@pytest.mark.parametrize("action", ["start", "resume"])
def test_asking_again_for_a_late_upload_counts_one_request_against_the_rate_limit(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    if action == "resume":
        run_id = _start(client, api_key_header, ready)["id"]
        _pause(test_db, run_id)
    _ends_late(test_db, filled[0], completed=False)
    asked = _uploads_end_while_asked(monkeypatch, test_db, [filled[0]])
    monkeypatch.setattr(cast(Any, client.app).state, "rate_limiter", UserRateLimiter(InMemoryRateLimitStore(), 1))
    if action == "start":
        _start(client, api_key_header, ready)
    else:
        _act(client, api_key_header, ready, run_id, "resume")
    assert len(asked) == 2
    _estimate(client, api_key_header, ready, expected=429)
