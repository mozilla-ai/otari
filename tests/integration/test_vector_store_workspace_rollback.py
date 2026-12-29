"""The calls for a whole workspace, on stores that go back to the index a re-index left."""

# ruff: noqa: F811

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from gateway.models.vector_stores import VectorStore

from ._vector_database_fake import run_removals
from .test_vector_store_ingestion import (
    Clock,
    _secret_key,  # noqa: F401
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_reindex_rollback import (
    _WEEK,
    _add,
    _aliased,
    _back,
    _uses,
    left_out,  # noqa: F401
    moved,  # noqa: F401
)
from .test_vector_store_reindex_routes import (
    _OLD,
    _budget,
    _get,
    _new_key,
    _pause,
    _price,
    _start,
    named,  # noqa: F401
)
from .test_vector_store_reindexing import (
    _LARGE,
    _SHORT,
    _SMALL,
    TwoModels,
    _collection,
    _drive,
    _run,
    _search,
    clock,  # noqa: F401
    embeddings,  # noqa: F401
    filled,  # noqa: F401
    worker,  # noqa: F401
)
from .test_vector_store_search import SearchFakeDatabases, fake_db  # noqa: F401
from .test_vector_store_workspace_reindex import _counts, _estimate, _list, _post, _standing
from .test_vector_store_workspace_resume import _counted, _outcomes, _resume

from gateway.services.vector_stores import VectorStoreReindexing  # isort: skip


@pytest.mark.parametrize("now", [_SMALL, None], ids=["repointed", "removed"])
def test_a_store_going_back_is_resumed_with_the_model_it_goes_back_to_whatever_its_name_reaches_now(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    named: Callable[..., None],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    now: str | None,
) -> None:
    store_id = _aliased(client, api_key_header)
    # On the model by name, so nothing is left to start.
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(embedding_model="docs-embed"))
    # As a first upload leaves it that stops before the index is made.
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(embedding_target=_OLD))
    test_db.commit()
    first = _start(client, api_key_header, store_id, embedding_model=_SMALL)["id"]
    _drive(client, worker, clock)
    back = _back(client, api_key_header, store_id, first)["id"]
    _pause(test_db, back)
    named(now)
    assert _run(test_db, back).to_embedding_target is None
    _key_id, barred = _new_key(client, master_key_header, allowed_models=[_SMALL])

    shown = _estimate(client, api_key_header, embedding_model="docs-embed", params={"filter": "moving"})
    assert _standing(shown) == {store_id: "moving"}
    # The store is searched with the small model today, and this key may not use the old one.
    assert shown["search_access"]["keys_without_model"] == 1
    refused = _resume(client, barred)
    assert (_counted(refused), _outcomes(refused)) == ((0, 1, 0), {back: "model_not_allowed"})
    assert _counted(_resume(client, api_key_header)) == (1, 0, 0)
    _drive(client, worker, clock)
    assert _get(client, api_key_header, store_id, back)["status"] == "completed"
    assert _run(test_db, back).to_embedding_target == _OLD


def test_a_start_after_going_back_makes_a_new_index_at_full_price(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    embeddings: TwoModels,
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _price(client, master_key_header, 1_000_000)
    full = _post(client, api_key_header)
    _drive(client, worker, clock)
    moved = full["data"][0]["reindex"]["id"]
    whole = sorted(embeddings.passages(_LARGE))
    back = _back(client, api_key_header, ready, moved)["id"]
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (1, _SMALL)
    embeddings.sent.clear()

    again = _post(client, api_key_header)
    assert (again["started"], again["estimated_cost_usd"]) == (1, full["estimated_cost_usd"])
    third = again["data"][0]["reindex"]["id"]
    assert _run(test_db, third).to_index_version == 3
    assert "being re-indexed" in _back(client, api_key_header, ready, back, expected=409)["detail"]
    _drive(client, worker, clock)
    assert _uses(test_db, ready) == (3, _LARGE)
    assert sorted(embeddings.passages(_LARGE)) == whole
    assert "latest" in _back(client, api_key_header, ready, back, expected=409)["detail"]

    assert _collection(fake_db, ready, 2)
    clock.now += _WEEK
    _drive(client, worker, clock)
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))
    assert _collection(fake_db, ready, 2) is None
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_a_store_going_back_is_moving_to_the_earlier_model_and_no_start_touches_it(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    test_db: Session,
) -> None:
    back = _back(client, api_key_header, ready, moved)["id"]
    for model, standing in ((_SMALL, "moving"), (_LARGE, "moving_elsewhere")):
        assert _standing(_estimate(client, api_key_header, embedding_model=model)) == {ready: standing}
        started = _post(client, api_key_header, embedding_model=model)
        assert (started["started"], started["store_counts"]) == (0, _counts(**{standing: 1}))
        assert started["data"][0]["reindex"] == {"id": back, "status": "in_progress"}


def test_a_resume_that_retries_skipped_files_pays_for_those_a_first_re_index_left_out(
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
) -> None:
    run_id, _file_id, _before = left_out
    back = _back(client, api_key_header, ready, run_id)["id"]
    _drive(client, worker, clock)
    forward = _back(client, api_key_header, ready, back)["id"]
    _pause(test_db, forward)
    embeddings.fails = lambda _model, _texts: None
    embeddings.sent.clear()
    _price(client, master_key_header, 1_000_000)
    _budget(client, master_key_header, test_db, 0)

    _resume(client, api_key_header, retry_skipped_files=True, expected=403)
    assert _counted(_resume(client, api_key_header)) == (1, 0, 0)
    _pause(test_db, forward)
    _budget(client, master_key_header, test_db, 1000)
    assert _counted(_resume(client, api_key_header, retry_skipped_files=True)) == (1, 0, 0)
    _drive(client, worker, clock)
    assert _get(client, api_key_header, ready, forward)["status"] == "completed"
    assert embeddings.passages(_LARGE) == [_SHORT]
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_the_list_shows_a_store_going_back_and_counts_its_files(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    filled: tuple[str, str],
    moved: str,
    worker: VectorStoreReindexing,
) -> None:
    _add(client, api_key_header, ready, worker, "A harbor note added since.")
    back = _back(client, api_key_header, ready, moved)["id"]
    _found, answer = _list(client, api_key_header)
    shown = answer["data"][0]
    assert [run["id"] for run in answer["data"]] == [back, moved]
    assert (shown["rolls_back"], shown["to"]["embedding_model"]) == (moved, _SMALL)
    assert shown["file_counts"] == {"in_progress": 1, "completed": 2, "failed": 0, "cancelled": 0, "total": 3}
    assert shown == _get(client, api_key_header, ready, back)
