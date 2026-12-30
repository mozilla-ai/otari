"""Going back to the index a re-index left, through the routes and the workers. Shares the helpers of
``test_vector_store_reindex_routes`` and ``test_vector_store_reindexing``.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import timedelta
from typing import Any, cast

import pytest
from any_llm.exceptions import InvalidRequestError
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from any_vector import DimensionMismatchError
from gateway.api.routes._vector_store_reindex import PassthroughReindexPayments
from gateway.core.config import API_ROOT
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreJob,
    VectorStoreLeftover,
    VectorStoreReindex,
    VectorStoreReindexReason,
)
from gateway.ports.billing_port import BillingPort
from gateway.services.vector_stores import EmbeddingPrice, VectorStoreReindexing
from gateway.services.vector_stores._reindexing import _WHY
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
    _worker,
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_reindex_routes import (
    _OLD,
    _act,
    _budget,
    _get,
    _new_key,
    _NoMoney,
    _pause,
    _runs,
    _start,
    _uploads_end_while_asked,
    named,  # noqa: F401
)
from .test_vector_store_reindexing import (
    _LARGE,
    _SHORT,
    _SMALL,
    _WIDE,
    TwoModels,
    _call,
    _collection,
    _drive,
    _ends_late,
    _files_in,
    _on_store,
    _run,
    _search,
    _served,
    _steer,
    _store_row,
    _work,
    clock,  # noqa: F401
    embeddings,  # noqa: F401
    filled,  # noqa: F401
    worker,  # noqa: F401
)
from .test_vector_store_search import SearchFakeDatabase, SearchFakeDatabases, fake_db  # noqa: F401

_WEEK = timedelta(days=7, minutes=1)


@pytest.fixture
def moved(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
) -> str:
    """A store that changed to the large model a moment ago: the id of the re-index."""
    run_id: str = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    left = _get(client, api_key_header, ready, run_id)
    assert left["status"] == "completed", left["error"]
    embeddings.sent.clear()
    return run_id


def _back(client: TestClient, headers: dict[str, str], store_id: str, run_id: str, *, expected: int = 200) -> Any:
    return _act(client, headers, store_id, run_id, "roll_back", expected=expected)


def _uses(test_db: Session, store_id: str) -> tuple[int, str]:
    store = _store_row(test_db, store_id)
    return store.index_version, store.embedding_model


_INDEX_FIELDS = (
    "index_version",
    "collection_name",
    "collection_created",
    "embedding_model",
    "embedding_target",
    "embedding_dimension",
    "embedding_dimension_requested",
    "embedding_text_limit",
    "next_index_version",
    "next_embedding_model",
    "next_embedding_dimension",
)


def test_a_store_goes_back_at_once_when_no_file_was_added(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    test_db.execute(update(VectorStore).values(embedding_text_limit=1234))
    test_db.commit()
    before = {field: getattr(_store_row(test_db, ready), field) for field in _INDEX_FIELDS}
    first = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (2, _LARGE)
    embeddings.sent.clear()

    back = _back(client, api_key_header, ready, first)
    assert (back["id"] != first, back["rolls_back"], back["status"]) == (True, first, "in_progress")
    assert back["from"] == {"embedding_model": _LARGE, "embedding_dimension": _WIDE}
    assert back["to"] == {"embedding_model": _SMALL, "embedding_dimension": 8}
    assert back["file_counts"] == {"in_progress": 0, "completed": 2, "failed": 0, "cancelled": 0, "total": 2}
    assert back["search_access"] == {"active_keys": 1, "keys_without_model": 0}
    assert _back(client, api_key_header, ready, first)["id"] == back["id"]
    assert _steer(client, worker)

    assert {field: getattr(_store_row(test_db, ready), field) for field in _INDEX_FIELDS} == before
    assert embeddings.sent == []
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert embeddings.sent == [(_SMALL, ["harbor"])]
    done = _back(client, api_key_header, ready, first)
    assert (done["id"], done["status"]) == (back["id"], "completed")
    assert done["old_index_kept_until"] - done["completed_at"] == timedelta(days=7).total_seconds()
    assert _get(client, api_key_header, ready, first)["old_index_kept_until"] is None
    shown = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert (shown["embedding_model"], shown["reindex"]) == (_SMALL, {"id": back["id"], "status": "completed"})
    assert test_db.query(VectorStoreReindex).count() == 2


def test_the_index_a_store_went_back_to_is_never_deleted_and_the_other_is_on_time(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _drive(client, worker, clock)
    refused = _act(client, api_key_header, ready, moved, "delete_old_index", expected=409)
    assert "went back" in refused["detail"]
    assert _collection(fake_db, ready, 2)
    kept = _on_store(client, ready, lambda repos, store: repos.reindexes.kept_indexes(store.id))
    assert kept == [(2, f"otari_{ready}_v2")]

    clock.now += _WEEK
    _drive(client, worker, clock)
    assert _run(test_db, back).old_index_removed_at is not None
    assert _run(test_db, moved).old_index_removed_at is None
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))
    assert _collection(fake_db, ready, 2) is None
    assert _files_in(fake_db, ready, 1) == set(filled)
    assert _search(client, api_key_header, ready) == (200, set(filled))
    led = select(VectorStoreJob.status).where(VectorStoreJob.kind == "reindex_store").distinct()
    assert set(test_db.execute(led).scalars()) == {"cancelled", "succeeded"}


def test_the_index_a_store_went_back_from_can_be_deleted_at_once(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _act(client, api_key_header, ready, back, "delete_old_index", expected=409)
    _drive(client, worker, clock)
    _act(client, api_key_header, ready, back, "delete_old_index")
    assert run_removals(client, fake_db) == 1
    assert _collection(fake_db, ready, 2) is None
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert _back(client, api_key_header, ready, back, expected=409)["detail"].startswith("The index this re-index left")


def test_files_added_since_are_embedded_with_the_earlier_model_before_the_store_goes_back(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    added = _attach(client, api_key_header, ready, content=b"A harbor note added since.")
    _work(client, worker)
    assert _served(test_db, added) == {2}
    embeddings.sent.clear()
    payer, headers = _new_key(client, master_key_header)

    back = _back(client, headers, ready, moved)
    assert back["file_counts"] == {"in_progress": 1, "completed": 2, "failed": 0, "cancelled": 0, "total": 3}
    assert _steer(client, worker)
    # Not before the file is in: every search still finds it.
    assert _uses(test_db, ready) == (2, _LARGE)
    assert _search(client, api_key_header, ready) == (200, {*filled, added})
    _drive(client, worker, clock)

    assert _uses(test_db, ready) == (1, _SMALL)
    assert embeddings.passages(_SMALL) == ["A harbor note added since."]
    assert _files_in(fake_db, ready, 1) == {*filled, added}
    assert _search(client, api_key_header, ready) == (200, {*filled, added})
    billed = select(func.count()).select_from(UsageLog).where(UsageLog.api_key_id == payer)
    assert test_db.execute(billed.where(UsageLog.model == "text-embedding-3-small")).scalar_one() == 1
    assert _get(client, api_key_header, ready, back["id"])["file_counts"]["completed"] == 1


def test_a_file_uploading_as_the_store_goes_back_ends_in_the_index_it_uses(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    waiting = _attach(client, api_key_header, ready, content=b"A harbor note still waiting.")
    _back(client, api_key_header, ready, moved)
    assert _steer(client, worker)
    assert _uses(test_db, ready) == (1, _SMALL)
    _work(client, worker)
    assert _served(test_db, waiting) == {1}
    assert _search(client, api_key_header, ready) == (200, {*filled, waiting})


@pytest.fixture
def left_out(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> tuple[str, str, dict[str, Any]]:
    """The re-index, a file it left out, and what that file was before."""
    file_id = filled[1]
    before = _recorded(test_db, file_id)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai") if model == _LARGE and _SHORT in texts else None
    )
    run_id: str = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    _act(client, api_key_header, ready, run_id, "resume", skip_failed_files=True)
    _drive(client, worker, clock)
    left = _get(client, api_key_header, ready, run_id)
    assert left["status"] == "completed", left["error"]
    shown = _file(client, api_key_header, ready, file_id)
    assert (shown["status"], shown["usage_bytes"]) == ("failed", 0)
    assert _search(client, api_key_header, ready) == (200, {filled[0]})
    embeddings.sent.clear()
    return run_id, file_id, before


def _recorded(test_db: Session, file_id: str) -> dict[str, Any]:
    test_db.expire_all()
    row = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    job = test_db.execute(
        select(VectorStoreJob).where(VectorStoreJob.file_id == file_id, VectorStoreJob.kind == "ingest_file")
    ).scalar_one()
    publication = select(VectorStoreFilePublication.generation).where(
        VectorStoreFilePublication.file_id == file_id, VectorStoreFilePublication.index_version == 1
    )
    return {
        "status": row.status,
        "error": (row.last_error_code, row.last_error_message),
        "chunk_count": row.chunk_count,
        "usage_bytes": row.usage_bytes,
        "served": test_db.execute(publication).scalar_one(),
        "job": (job.status, job.generation, job.kept_until, job.last_error),
    }


@pytest.mark.parametrize("since", ["nothing", "waiting again", "failed again", "ingested again"])
def test_a_file_the_re_index_left_out_is_searchable_again_and_not_ingested_twice(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    left_out: tuple[str, str, dict[str, Any]],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    since: str,
) -> None:
    run_id, file_id, before = left_out

    def attach_again() -> int:
        answer = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
        return answer.status_code

    if since != "nothing":
        assert attach_again() == 200
    if since == "ingested again":
        embeddings.fails = lambda _model, _texts: None
    if since in ("failed again", "ingested again"):
        _work(client, worker)
        assert _recorded(test_db, file_id)["status"] == ("failed" if since == "failed again" else "completed")
    embeddings.sent.clear()

    _back(client, api_key_header, ready, run_id)
    assert _steer(client, worker)

    now = _recorded(test_db, file_id)
    if since == "ingested again":
        # Its upload ended well, in the other index: only what the earlier one serves counts here.
        now["job"] = before["job"]
    assert now == before
    assert _work(client, worker) == 0
    assert embeddings.sent == []
    assert attach_again() == 409
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_an_upload_running_as_its_file_is_restored_writes_nothing_more(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    left_out: tuple[str, str, dict[str, Any]],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id, file_id, before = left_out
    second = _worker(client, fake_db, clock=clock)
    client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    _back(client, api_key_header, ready, run_id)
    embeddings.fails = lambda _model, _texts: None
    embed = worker._embedder.embed

    async def overtaken(*args: Any, **kwargs: Any) -> Any:
        vectors = await embed(*args, **kwargs)
        assert await second.steer_once()  # type: ignore[attr-defined]
        return vectors

    worker._embedder.embed = overtaken  # type: ignore[method-assign]
    _call(client, worker.run_once)
    assert _uses(test_db, ready) == (1, _SMALL)
    assert _recorded(test_db, file_id) == before
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_a_store_can_go_forward_again_and_the_first_re_index_is_then_out_of_date(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _drive(client, worker, clock)
    forward = _back(client, api_key_header, ready, back)
    assert forward["rolls_back"] == back
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (2, _LARGE)
    assert embeddings.sent == []
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert "latest" in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    _back(client, api_key_header, ready, forward["id"])
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    # A new index still gets a number no index had.
    third = _start(client, api_key_header, ready)["id"]
    assert _run(test_db, third).to_index_version == 3


def test_going_back_is_refused_unless_the_re_index_completed(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    test_db: Session,
) -> None:
    run_id = _start(client, api_key_header, ready)["id"]
    assert "queued" in _back(client, api_key_header, ready, run_id, expected=409)["detail"]
    _act(client, api_key_header, ready, run_id, "cancel")
    assert "cancelled" in _back(client, api_key_header, ready, run_id, expected=409)["detail"]
    assert test_db.query(VectorStoreReindex).count() == 1


@pytest.mark.parametrize("gone", ["deleted", "expired"])
def test_going_back_is_refused_once_the_old_index_is_gone_or_its_time_is_over(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    clock: Clock,
    test_db: Session,
    gone: str,
) -> None:
    if gone == "deleted":
        _act(client, api_key_header, ready, moved, "delete_old_index")
    else:
        # No worker has come by to delete it yet.
        test_db.execute(update(VectorStoreReindex).values(old_index_kept_until=clock() - timedelta(days=1)))
        test_db.commit()
    assert "its time is over" in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    assert _uses(test_db, ready) == (2, _LARGE)


def test_going_back_is_refused_while_another_re_index_runs_and_after_it_completed(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    second = _start(client, api_key_header, ready, embedding_model=_SMALL)["id"]
    assert second in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    _drive(client, worker, clock)
    assert "latest" in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    _back(client, api_key_header, ready, second)
    # One going back is a re-index under way like any other.
    _start(client, api_key_header, ready, expected=409, embedding_model=_SMALL, embedding_dimension=4)
    _drive(client, worker, clock)
    _back(client, api_key_header, ready, moved)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)


def test_a_store_being_deleted_does_not_go_back(
    client: TestClient, api_key_header: dict[str, str], ready: str, moved: str, clock: Clock, test_db: Session
) -> None:
    test_db.execute(update(VectorStore).values(removing_at=clock()))
    test_db.commit()
    assert "being deleted" in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    assert test_db.query(VectorStoreReindex).count() == 1


def test_another_workspaces_key_does_not_find_the_re_index(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    moved: str,
    test_db: Session,
) -> None:
    shared = client.post(f"{_STORES}/{ready}", json={"visibility": "workspace"}, headers=api_key_header)
    assert shared.status_code == 200
    created = client.post(f"{API_ROOT}/workspaces", json={"name": "elsewhere"}, headers=master_key_header)
    assert created.status_code in (200, 201), created.text
    _key_id, headers = _new_key(client, master_key_header, workspace_id=created.json()["id"])
    _back(client, headers, ready, moved, expected=404)
    other = client.post(_STORES, json={"name": "other"}, headers=api_key_header).json()["id"]
    _back(client, api_key_header, other, moved, expected=404)
    _back(client, api_key_header, ready, "vsri_none", expected=404)
    assert test_db.query(VectorStoreReindex).count() == 1


@pytest.mark.parametrize("missing", [KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN])
def test_going_back_needs_the_scopes_of_a_start(
    client: TestClient, master_key_header: dict[str, str], ready: str, moved: str, test_db: Session, missing: KeyScope
) -> None:
    scopes = [scope for scope in ALL_KEY_SCOPES if scope != missing]
    _key_id, headers = _new_key(client, master_key_header, scopes=scopes)
    _back(client, headers, ready, moved, expected=403)
    assert test_db.query(VectorStoreReindex).count() == 1


def test_a_key_that_may_not_use_the_earlier_model_does_not_go_back(
    client: TestClient, master_key_header: dict[str, str], ready: str, moved: str, test_db: Session
) -> None:
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_LARGE])
    _back(client, headers, ready, moved, expected=403)
    assert test_db.query(VectorStoreReindex).count() == 1


def test_a_spent_budget_stops_going_back_only_if_files_are_to_be_embedded(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    added = _attach(client, api_key_header, ready, content=b"A harbor note added since.")
    _work(client, worker)
    price = {"model_key": _SMALL, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
    assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
    test_db.expire_all()
    _budget(client, master_key_header, test_db, float(sum(user.spend for user in test_db.query(User))) + 1)
    _back(client, api_key_header, ready, moved, expected=403)
    assert test_db.query(VectorStoreReindex).count() == 1

    assert client.delete(f"{_STORES}/{ready}/files/{added}", headers=api_key_header).status_code == 200
    _back(client, api_key_header, ready, moved)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)


def test_going_back_to_an_index_that_was_never_made_needs_a_budget_to_make_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    first = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    price = {"model_key": _SMALL, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
    assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
    _budget(client, master_key_header, test_db, 0)
    _back(client, api_key_header, ready, first, expected=403)
    assert test_db.query(VectorStoreReindex).count() == 1


@pytest.mark.parametrize("while_", ["paused", "cancelled"])
def test_the_old_index_outlasts_its_time_only_while_the_store_is_going_back(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    while_: str,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _pause(test_db, back)
    refused = _act(client, api_key_header, ready, moved, "delete_old_index", expected=409)
    assert back in refused["detail"]
    if while_ == "cancelled":
        _act(client, api_key_header, ready, back, "cancel")
        assert _run(test_db, moved).old_index_removed_at is None
        assert _collection(fake_db, ready, 1)
    clock.now += _WEEK
    _drive(client, worker, clock)
    if while_ == "paused":
        assert _run(test_db, moved).old_index_removed_at is None
        _act(client, api_key_header, ready, back, "resume")
        _drive(client, worker, clock)
        assert _uses(test_db, ready) == (1, _SMALL)
        assert _search(client, api_key_header, ready) == (200, set(filled))
    else:
        assert _run(test_db, moved).old_index_removed_at is not None
        run_removals(client, fake_db, since=clock())
        assert _collection(fake_db, ready, 1) is None
        assert _uses(test_db, ready) == (2, _LARGE)
        assert _search(client, api_key_header, ready) == (200, set(filled))


def test_a_cancelled_return_can_be_asked_for_again(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _act(client, api_key_header, ready, back, "cancel")
    assert test_db.query(VectorStoreLeftover).count() == 0
    again = _back(client, api_key_header, ready, moved)["id"]
    assert again != back
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_an_old_index_deleted_from_outside_leaves_the_store_where_it_is(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    del fake_db.state.collections[f"otari_{ready}_v1"]
    del fake_db.state.dimensions[f"otari_{ready}_v1"]
    _drive(client, worker, clock)
    shown = _get(client, api_key_header, ready, back)
    assert (shown["status"], shown["error"]["code"]) == ("failed", "vector_database")
    assert "go back to was deleted" in shown["error"]["message"]
    assert _uses(test_db, ready) == (2, _LARGE)
    assert _search(client, api_key_header, ready) == (200, set(filled))


@pytest.mark.parametrize("deleted", ["going back", "after"])
def test_deleting_the_store_drops_both_indexes(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    deleted: str,
) -> None:
    _back(client, api_key_header, ready, moved)
    if deleted == "after":
        _drive(client, worker, clock)
    assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
    names = test_db.execute(select(VectorStoreLeftover.collection_names)).scalar_one()
    assert sorted(names) == [f"otari_{ready}_v1", f"otari_{ready}_v2"]
    run_removals(client, fake_db)
    assert _collection(fake_db, ready, 1) is None
    assert _collection(fake_db, ready, 2) is None


def test_a_store_that_never_had_a_file_goes_back(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    first = _start(client, api_key_header, ready)["id"]
    _drive(client, worker, clock)
    assert _back(client, api_key_header, ready, first)["status"] == "queued"
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    added = _attach(client, api_key_header, ready)
    _work(client, worker)
    assert _search(client, api_key_header, ready) == (200, {added})


@pytest.mark.parametrize("other", ["delete_old_index", "roll_back"])
def test_what_lands_while_a_return_is_being_priced_is_seen(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    moved: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    other: str,
) -> None:
    price = PassthroughReindexPayments.price
    landed: list[dict[str, Any]] = []

    async def overtaken(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        answer = await price(self, model, text_bytes=text_bytes)
        if not landed:
            landed.append({})
            landed[0] = await asyncio.to_thread(_act, client, api_key_header, ready, moved, other)
        return answer

    monkeypatch.setattr(PassthroughReindexPayments, "price", overtaken)
    if other == "delete_old_index":
        _back(client, api_key_header, ready, moved, expected=409)
        assert test_db.query(VectorStoreReindex).count() == 1
        assert _store_row(test_db, ready).next_index_version is None
    else:
        assert _back(client, api_key_header, ready, moved)["id"] == landed[0]["id"]
        assert test_db.query(VectorStoreReindex).count() == 2


def test_a_cleanup_already_under_way_leaves_the_index_the_store_went_back_to(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job of the first re-index is claimed with its week over, and the store goes back before it acts."""
    back = _back(client, api_key_header, ready, moved)["id"]
    clock.now += _WEEK
    leading = update(VectorStoreJob).where(VectorStoreJob.kind == "reindex_store")
    test_db.execute(leading.where(VectorStoreJob.reindex_id == back).values(run_after=clock() - timedelta(minutes=1)))
    test_db.execute(leading.where(VectorStoreJob.reindex_id == moved).values(run_after=clock() - timedelta(days=1)))
    test_db.commit()
    second = _worker(client, fake_db, clock=clock)
    follow_up = worker._follow_up

    async def overtaken(step: Any) -> timedelta:
        assert step.reindex_id == moved
        assert await second.steer_once()  # type: ignore[attr-defined]
        return await follow_up(step)

    monkeypatch.setattr(worker, "_follow_up", overtaken)
    assert _steer(client, worker)
    assert _uses(test_db, ready) == (1, _SMALL)
    assert test_db.query(VectorStoreLeftover).count() == 0
    assert _run(test_db, moved).old_index_removed_at is None
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_a_file_that_cannot_go_back_pauses_the_return_until_somebody_decides(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    added = _attach(client, api_key_header, ready, content=b"A harbor note added since.")
    _work(client, worker)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _SMALL and "added since" in " ".join(texts)
        else None
    )
    back = _back(client, api_key_header, ready, moved)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, back)["status"] == "paused"
    assert _uses(test_db, ready) == (2, _LARGE)
    failed = client.get(f"{_runs(ready)}/{back}/files", params={"filter": "failed"}, headers=api_key_header).json()
    assert [entry["id"] for entry in failed["data"]] == [added]
    _act(client, api_key_header, ready, back, "resume", skip_failed_files=True)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    assert _file(client, api_key_header, ready, added)["status"] == "failed"
    # The index left behind has it, so going forward again finds it.
    _back(client, api_key_header, ready, back)
    _drive(client, worker, clock)
    assert _search(client, api_key_header, ready) == (200, {*filled, added})


def _add(client: TestClient, headers: dict[str, str], store_id: str, worker: VectorStoreReindexing, text: str) -> str:
    """A file attached and searchable."""
    file_id = _attach(client, headers, store_id, content=text.encode())
    _work(client, worker)
    shown = _file(client, headers, store_id, file_id)
    assert shown["status"] == "completed", shown["last_error"]
    return file_id


def _remove(client: TestClient, headers: dict[str, str], store_id: str, file_id: str) -> None:
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=headers).status_code == 200


def _aliased(client: TestClient, headers: dict[str, str]) -> str:
    """A store whose model is a name an operator can point elsewhere."""
    created = client.post(_STORES, json={"name": "aliased", "embedding_model": "docs-embed"}, headers=headers)
    assert created.status_code == 200, created.text
    return str(created.json()["id"])


def _aliased_with_an_index(client: TestClient, master: dict[str, str], headers: dict[str, str], workspace: str) -> str:
    """The same, on a default dimension: its index is made with the store, before any model is reached."""
    defaults = {"default_embedding_model": "docs-embed", "default_embedding_dimension": _WIDE}
    connection = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "api_key": "qdrant-fake-secret-1234"}
    url = f"{API_ROOT}/workspaces/{workspace}/vector-database"
    assert client.put(url, json=connection | defaults, headers=master).status_code == 200
    return _aliased(client, headers)


@pytest.mark.parametrize("now", ["repointed", "deleted", "gone"])
def test_going_back_is_to_the_model_the_index_was_made_with_whatever_its_name_reaches_now(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    now: str,
) -> None:
    store_id = _aliased(client, api_key_header)
    file_id = _add(client, api_key_header, store_id, worker, "A harbor note.")
    assert _store_row(test_db, store_id).embedding_target == _OLD
    run_id = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)

    named({"repointed": _SMALL, "deleted": None, "gone": _SMALL}[now], old=now != "gone")
    if now == "gone":
        # Nothing is to be embedded, and no search would work afterwards.
        _back(client, api_key_header, store_id, run_id, expected=400)
        assert _uses(test_db, store_id) == (2, _SMALL)
        assert test_db.query(VectorStoreReindex).count() == 1
        return
    _key_id, barred = _new_key(client, master_key_header, allowed_models=[_SMALL])
    _back(client, barred, store_id, run_id, expected=403)
    back = _back(client, api_key_header, store_id, run_id)
    assert back["search_access"] == {"active_keys": 2, "keys_without_model": 1}
    _drive(client, worker, clock)
    assert _store_row(test_db, store_id).embedding_target == _OLD
    assert _search(client, api_key_header, store_id) == (200, {file_id})


def test_an_index_made_for_a_cancelled_return_is_filled_with_the_same_model_by_the_next(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    """The store had no file before its re-index, so nothing said what the name of its model reached."""
    store_id = _aliased(client, api_key_header)
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    files = {_add(client, api_key_header, store_id, worker, f"Harbor note {name}.") for name in ("one", "two")}
    back = _back(client, api_key_header, store_id, first)["id"]
    for _ in range(2):
        while _steer(client, worker):
            pass
        clock.now += timedelta(seconds=6)
    assert _call(client, worker.run_once)
    assert len(_files_in(fake_db, store_id, 1)) == 1
    _act(client, api_key_header, store_id, back, "cancel")

    # Of the same dimension, so only the record tells them apart.
    named(_LARGE)
    embeddings.sent.clear()
    assert _back(client, api_key_header, store_id, first)["status"] == "in_progress"
    _drive(client, worker, clock)
    store = _store_row(test_db, store_id)
    assert (store.index_version, store.embedding_target, store.embedding_dimension) == (1, _OLD, _WIDE)
    assert len(embeddings.passages(_LARGE)) == 1
    assert _files_in(fake_db, store_id, 1) == files
    assert _search(client, api_key_header, store_id) == (200, files)


@pytest.mark.parametrize("attached_anew", [False, True])
def test_a_file_left_out_stays_so_when_the_store_goes_forward_again(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    left_out: tuple[str, str, dict[str, Any]],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    attached_anew: bool,
) -> None:
    run_id, file_id, before = left_out
    back = _back(client, api_key_header, ready, run_id)["id"]
    _drive(client, worker, clock)
    assert _recorded(test_db, file_id) == before
    if attached_anew:
        embeddings.fails = lambda _model, _texts: None
        _remove(client, api_key_header, ready, file_id)
        assert client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header).is_success
        _work(client, worker)
    else:
        price = {"model_key": _LARGE, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
        assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
        _budget(client, master_key_header, test_db, 0)
    embeddings.sent.clear()

    forward = _back(client, api_key_header, ready, back)
    assert forward["skip_failed_files"] is False
    assert forward["file_counts"]["failed"] == (0 if attached_anew else 1)
    listed = client.get(f"{_runs(ready)}/{forward['id']}/files", params={"filter": "failed"}, headers=api_key_header)
    first = client.get(f"{_runs(ready)}/{run_id}/files", params={"filter": "failed"}, headers=api_key_header)
    if not attached_anew:
        [now], [then] = listed.json()["data"], first.json()["data"]
        assert (now["id"], now["skipped"], now["last_error"]) == (file_id, True, then["last_error"])
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, forward["id"])["status"] == "completed"
    if attached_anew:
        assert embeddings.passages(_LARGE) == [_SHORT]
        assert _search(client, api_key_header, ready) == (200, set(filled))
        return
    assert embeddings.sent == []
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    # And so on: each way finds what it left.
    again = _back(client, api_key_header, ready, forward["id"])["id"]
    _drive(client, worker, clock)
    assert _recorded(test_db, file_id) == before
    _back(client, api_key_header, ready, again)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (2, _LARGE)
    assert embeddings.sent == []


def test_what_a_start_allowed_holds_when_the_store_goes_forward_again(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    for number in range(8):
        _attach(client, api_key_header, ready, content=f"Harbor note {number}.".encode())
    _work(client, worker)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai") if model == _LARGE and _SHORT in texts else None
    )
    first = _start(client, api_key_header, ready, skip_failed_files=True)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, first)["status"] == "completed"
    back = _back(client, api_key_header, ready, first)
    # The permission was given for the other model.
    assert back["skip_failed_files"] is False
    _drive(client, worker, clock)
    embeddings.sent.clear()
    forward = _back(client, api_key_header, ready, back["id"])
    assert (forward["skip_failed_files"], forward["file_counts"]["failed"]) == (True, 1)
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, forward["id"])["status"] == "completed"
    assert _uses(test_db, ready) == (2, _LARGE)
    assert embeddings.sent == []


def test_the_return_under_way_is_found_though_a_cancelled_one_is_dated_after_it(
    client: TestClient, api_key_header: dict[str, str], ready: str, moved: str, test_db: Session
) -> None:
    cancelled = _back(client, api_key_header, ready, moved)["id"]
    _act(client, api_key_header, ready, cancelled, "cancel")
    ahead = _run(test_db, cancelled).created_at + timedelta(hours=1)
    test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == cancelled).values(created_at=ahead))
    test_db.commit()
    back = _back(client, api_key_header, ready, moved)["id"]
    assert back != cancelled
    assert _back(client, api_key_header, ready, moved)["id"] == back
    shown = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()["reindex"]
    assert shown == {"id": back, "status": "in_progress"}


@pytest.mark.parametrize("when", ["before", "during", "after"])
def test_a_file_removed_around_a_return_does_not_come_back(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    when: str,
) -> None:
    added = _add(client, api_key_header, ready, worker, "A harbor note added since.")
    if when == "before":
        _remove(client, api_key_header, ready, filled[0])
    back = _back(client, api_key_header, ready, moved)["id"]
    if when == "during":
        assert _steer(client, worker)
        _remove(client, api_key_header, ready, filled[0])
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, back)["status"] == "completed"
    if when == "after":
        _remove(client, api_key_header, ready, filled[0])
    _drive(client, worker, clock)
    assert _search(client, api_key_header, ready) == (200, {filled[1], added})
    assert client.get(f"{_STORES}/{ready}/files/{filled[0]}", headers=api_key_header).status_code == 404
    run_removals(client, fake_db)
    for version in (1, 2):
        assert _files_in(fake_db, ready, version) == {filled[1], added}


def test_a_return_asked_for_again_keeps_what_was_copied_and_ends_with_each_chunk_once(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    whole = _add(client, api_key_header, ready, worker, "A harbor note copied whole.")
    half = _attach(client, api_key_header, ready)
    _work(client, worker)
    chunks = _recorded_chunks(test_db, half)
    assert chunks > 2
    slow = cast(VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1))
    back = _back(client, api_key_header, ready, moved)["id"]
    assert _steer(client, slow)
    others = update(VectorStoreJob).where(VectorStoreJob.kind == "reindex_file", VectorStoreJob.file_id == half)
    test_db.execute(others.values(run_after=clock() + timedelta(seconds=1)))
    test_db.commit()
    assert _call(client, slow.run_once)
    assert _served(test_db, whole) == {1, 2}

    clock.now += timedelta(seconds=2)
    embed = slow._embedder.embed
    calls = 0

    async def cut_short(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 3:
            await asyncio.to_thread(_act, client, api_key_header, ready, back, "cancel")
        return await embed(*args, **kwargs)

    slow._embedder.embed = cut_short  # type: ignore[method-assign]
    assert _call(client, slow.run_once)
    assert calls == 3
    assert _get(client, api_key_header, ready, back)["status"] == "cancelled"
    embeddings.sent.clear()

    _back(client, api_key_header, ready, moved)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    assert "A harbor note copied whole." not in embeddings.passages(_SMALL)
    assert _search(client, api_key_header, ready) == (200, {*filled, whole, half})
    run_removals(client, fake_db)
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))
    held = [point for point in (_collection(fake_db, ready, 1) or {}).values() if point.metadata["file_id"] == half]
    assert len(held) == _recorded_chunks(test_db, half) == chunks


def _recorded_chunks(test_db: Session, file_id: str) -> int:
    test_db.expire_all()
    return test_db.execute(select(VectorStoreFile.chunk_count).where(VectorStoreFile.file_id == file_id)).scalar_one()


def test_a_file_removed_and_attached_again_since_is_embedded_once_for_the_earlier_index(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _remove(client, api_key_header, ready, filled[1])
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": filled[1]}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _work(client, worker)
    assert _served(test_db, filled[1]) == {2}
    _back(client, api_key_header, ready, moved)
    _drive(client, worker, clock)
    assert embeddings.passages(_SMALL) == [_SHORT]
    assert _search(client, api_key_header, ready) == (200, set(filled))
    run_removals(client, fake_db)
    held = [p for p in (_collection(fake_db, ready, 1) or {}).values() if p.metadata["file_id"] == filled[1]]
    assert len(held) == 1


@pytest.mark.parametrize("why", ["no price", "no balance"])
def test_going_back_answers_402_only_if_files_are_to_be_embedded(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    added = _add(client, api_key_header, ready, worker, "A harbor note added since.")
    app = cast(Any, client.app)
    config = app.state.config
    if why == "no price":
        monkeypatch.setattr(config, "require_pricing", True)
    else:
        others = {name: own for name, own in config.providers.items() if name != "openai"}
        monkeypatch.setattr(config, "providers", others)
        bind_model_provider(client, HostedModelProvider("openai"))
        app.state.container.bind(BillingPort, lambda _session: _NoMoney())
    _back(client, api_key_header, ready, moved, expected=402)
    assert test_db.query(VectorStoreReindex).count() == 1
    _remove(client, api_key_header, ready, added)
    _back(client, api_key_header, ready, moved)


def test_going_forward_again_embeds_only_the_files_added_since(
    client: TestClient,
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    _drive(client, worker, clock)
    added = _add(client, api_key_header, ready, worker, "A harbor note added since.")
    embeddings.sent.clear()
    _back(client, api_key_header, ready, back)
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (2, _LARGE)
    assert embeddings.sent == [(_LARGE, ["A harbor note added since."])]
    assert _search(client, api_key_header, ready) == (200, {*filled, added})


def test_an_old_index_deleted_from_outside_as_files_are_copied_to_it_ends_the_return(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    added = _add(client, api_key_header, ready, worker, "A harbor note added since.")
    back = _back(client, api_key_header, ready, moved)["id"]
    assert _steer(client, worker)
    del fake_db.state.collections[f"otari_{ready}_v1"]
    del fake_db.state.dimensions[f"otari_{ready}_v1"]
    _work(client, worker)
    shown = _get(client, api_key_header, ready, back)
    assert (shown["status"], shown["error"]["code"]) == ("failed", "vector_database")
    assert "go back to was deleted" in shown["error"]["message"]
    assert _uses(test_db, ready) == (2, _LARGE)
    assert _search(client, api_key_header, ready) == (200, {*filled, added})


def test_an_old_index_whose_time_runs_out_while_the_return_is_priced_is_not_gone_back_to(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    moved: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    price = PassthroughReindexPayments.price

    async def slowly(self: PassthroughReindexPayments, model: str, *, text_bytes: int) -> EmbeddingPrice:
        answer = await price(self, model, text_bytes=text_bytes)
        run = _run(test_db, moved)
        run.old_index_kept_until = run.created_at - timedelta(days=1)
        test_db.commit()
        return answer

    monkeypatch.setattr(PassthroughReindexPayments, "price", slowly)
    assert "its time is over" in _back(client, api_key_header, ready, moved, expected=409)["detail"]
    assert test_db.query(VectorStoreReindex).count() == 1


@pytest.mark.parametrize("reason", ["embedding_model", "embedding_dimension", "vector_database"])
def test_why_a_re_index_paused_is_true_of_a_return_too(reason: str) -> None:
    assert "new" not in _WHY[VectorStoreReindexReason(reason)].split()


def test_a_return_with_nothing_to_embed_asks_what_the_key_may_spend_once_an_upload_ends(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    moved: str,
    worker: VectorStoreReindexing,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = _add(client, api_key_header, ready, worker, "A harbor note that ends late.")
    _ends_late(test_db, late, completed=False)
    price = {"model_key": _SMALL, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
    assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
    _budget(client, master_key_header, test_db, 0)
    asked = _uploads_end_while_asked(monkeypatch, test_db, [late])
    _back(client, api_key_header, ready, moved, expected=403)
    assert [size > 0 for size in asked] == [False, True]
    assert test_db.query(VectorStoreReindex).count() == 1


@pytest.mark.parametrize("case", ["repointed", "deleted", "no budget"])
def test_a_return_to_a_store_whose_first_upload_only_pinned_its_model_is_to_that_model(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    case: str,
) -> None:
    """The model is recorded before the index is made, so an upload that stops in between leaves only the first."""
    store_id = _aliased(client, api_key_header)
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(embedding_target=_OLD))
    test_db.commit()
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    assert (_run(test_db, first).from_embedding_target, _run(test_db, first).from_embedding_dimension) == (_OLD, None)
    embeddings.sent.clear()
    if case == "no budget":
        price = {"model_key": _OLD, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
        assert client.post(f"{API_ROOT}/pricing", json=price, headers=master_key_header).status_code == 200
        _budget(client, master_key_header, test_db, 0)
        # No file is to be embedded, but the samples are.
        _back(client, api_key_header, store_id, first, expected=403)
        assert test_db.query(VectorStoreReindex).count() == 1
        return
    named(_SMALL if case == "repointed" else None)
    _key_id, barred = _new_key(client, master_key_header, allowed_models=[_SMALL])
    back = _back(client, api_key_header, store_id, first)["id"]
    # A resume before the index is made asks for the same model.
    _pause(test_db, back)
    _act(client, barred, store_id, back, "resume", expected=403)
    _act(client, api_key_header, store_id, back, "resume")
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, back)["status"] == "completed"
    store = _store_row(test_db, store_id)
    assert (store.index_version, store.embedding_target, store.embedding_dimension) == (1, _OLD, _WIDE)
    assert {model for model, _texts in embeddings.sent} == {_LARGE}


@pytest.mark.parametrize("made_before", [False, True], ids=["made by the return", "made with the store"])
def test_a_return_cancelled_as_its_index_is_made_leaves_one_the_next_can_use(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    named: Callable[..., None],
    workspace_id: str,
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    made_before: bool,
) -> None:
    embeddings.reads[_LARGE] = 420
    if made_before:
        store_id = _aliased_with_an_index(client, master_key_header, api_key_header, workspace_id)
    else:
        store_id = _aliased(client, api_key_header)
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    back = _back(client, api_key_header, store_id, first)["id"]
    create = SearchFakeDatabase._create_collection

    async def cancelled_meanwhile(self: SearchFakeDatabase, *args: Any, **kwargs: Any) -> Any:
        made = await create(self, *args, **kwargs)
        await asyncio.to_thread(_act, client, api_key_header, store_id, back, "cancel")
        return made

    with monkeypatch.context() as patched:
        patched.setattr(SearchFakeDatabase, "_create_collection", cancelled_meanwhile)
        _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, back)["status"] == "cancelled"
    assert _collection(fake_db, store_id, 1) == {}

    if not made_before:
        named("openai:text-embedding-ada-002")
    embeddings.sent.clear()
    again = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, again)["status"] == "completed"
    store = _store_row(test_db, store_id)
    assert (store.index_version, store.embedding_target, store.embedding_dimension) == (1, _OLD, _WIDE)
    # Measured again, as the cancelled one never recorded what it found.
    assert {model for model, _texts in embeddings.sent} == {_LARGE}
    assert store.embedding_text_limit is not None


def test_a_return_never_completes_onto_an_index_its_model_does_not_fit(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    named: Callable[..., None],
    workspace_id: str,
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_id = _aliased_with_an_index(client, master_key_header, api_key_header, workspace_id)
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    undone = _run(test_db, first)
    assert (undone.from_embedding_target, undone.from_embedding_dimension) == (None, _WIDE)

    named("openai:text-embedding-ada-002")
    create = SearchFakeDatabase._create_collection
    calls = 0

    async def times_out_once(self: SearchFakeDatabase, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError
        return await create(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(SearchFakeDatabase, "_create_collection", times_out_once)
        for tries in (2, 3):
            back = _back(client, api_key_header, store_id, first)
            assert back["status"] == "queued"
            _drive(client, worker, clock, rounds=40)
            assert calls == tries
            shown = _get(client, api_key_header, store_id, back["id"])
            assert (shown["status"], shown["error"]["code"]) == ("failed", "vector_database")
            for told in ("refused an index of 8 dimensions", "If docs-embed was pointed at another model"):
                assert told in shown["error"]["message"]
            store = _store_row(test_db, store_id)
            assert (store.index_version, store.embedding_target, store.embedding_dimension) == (2, _SMALL, 8)

    named(_OLD)
    again = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, again)["status"] == "completed"
    store = _store_row(test_db, store_id)
    assert (store.index_version, store.embedding_target, store.embedding_dimension) == (1, _OLD, _WIDE)
    file_id = _add(client, api_key_header, store_id, worker, _SHORT)
    assert _search(client, api_key_header, store_id) == (200, {file_id})


def test_a_return_whose_index_was_refused_does_not_hold_the_next_to_its_model(
    client: TestClient,
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_id = _aliased(client, api_key_header)
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)

    async def refused(*_args: Any, **_kwargs: Any) -> None:
        raise DimensionMismatchError("fake", None, expected=8, actual=12)

    back = _back(client, api_key_header, store_id, first)["id"]
    with monkeypatch.context() as patched:
        patched.setattr(SearchFakeDatabase, "_create_collection", refused)
        _drive(client, worker, clock)
    error = _get(client, api_key_header, store_id, back)["error"]
    assert error["message"] == "The vector database refused an index of 12 dimensions."
    named("openai:text-embedding-ada-002")
    again = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, again)["status"] == "completed"
    assert _store_row(test_db, store_id).embedding_target == "openai:text-embedding-ada-002"


def test_a_return_whose_index_has_another_size_says_what_to_do(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    store_id = _aliased(client, api_key_header)
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(embedding_target=_OLD))
    test_db.commit()
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    # Made by the first upload, which stopped before recording it, when the model answered with fewer values.
    fake_db.state.collections[f"otari_{store_id}_v1"] = {}
    fake_db.state.dimensions[f"otari_{store_id}_v1"] = 8
    back = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    shown = _get(client, api_key_header, store_id, back)
    assert (shown["status"], shown["error"]["code"]) == ("failed", "vector_database")
    message = shown["error"]["message"]
    assert "refused an index of 12 dimensions" in message
    for told in (_OLD, "Re-index the store to the earlier model", "delete the old index"):
        assert told in message
    # Its model is recorded, so where the name points changes nothing.
    assert "docs-embed" not in message


@pytest.mark.parametrize("refused_by", ["Otari", "the provider"])
def test_a_return_to_a_dimension_asked_for_fails_when_its_model_has_another(
    client: TestClient,
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    refused_by: str,
) -> None:
    body = {"name": "asked", "embedding_model": "docs-embed", "embedding_dimension": _WIDE}
    created = client.post(_STORES, json=body, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    before = {field: getattr(_store_row(test_db, store_id), field) for field in _INDEX_FIELDS}

    named("openai:text-embedding-ada-002")
    if refused_by == "the provider":
        embeddings.refuses_dimensions = True
    back = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    error = _get(client, api_key_header, store_id, back)["error"]
    assert error["code"] == "embedding_dimension"
    for told in (
        "not 12." if refused_by == "Otari" else "does not take the embedding_dimension",
        "If docs-embed was pointed at another model",
        "re-index the store to the earlier model",
        "delete the old index",
    ):
        assert told in error["message"]
    assert {field: getattr(_store_row(test_db, store_id), field) for field in _INDEX_FIELDS} == before

    named(_OLD)
    embeddings.refuses_dimensions = False
    again = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, again)["status"] == "completed"
    assert _uses(test_db, store_id) == (1, "docs-embed")


def test_a_return_to_the_model_in_use_under_another_name_is_refused(
    client: TestClient,
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    named(_LARGE)
    store_id = _aliased(client, api_key_header)
    first = _start(client, api_key_header, store_id, embedding_model=_LARGE)["id"]
    _drive(client, worker, clock)
    embeddings.sent.clear()
    detail = _back(client, api_key_header, store_id, first, expected=409)["detail"]
    assert "already on that model" in detail
    assert "docs-embed" in detail
    assert _LARGE in detail
    assert test_db.query(VectorStoreReindex).count() == 1
    assert embeddings.sent == []

    # Another model by now, so there is something to go back to.
    named(_SMALL)
    back = _back(client, api_key_header, store_id, first)["id"]
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, back)["status"] == "completed"
    assert _store_row(test_db, store_id).embedding_target == _SMALL
