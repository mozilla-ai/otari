"""Moving a store to another embedding model, against Postgres and a fake tenant database.

A run is driven one step at a time: ``_steer`` for the job that leads it, ``_work`` for the files. Embedding calls go
through the embeddings route's scaffold as in ``test_vector_store_ingestion``, whose helpers these tests share.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import gc
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import replace
from datetime import timedelta
from functools import partial
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.exceptions import ContextLengthExceededError, InvalidRequestError, ProviderError, RateLimitError
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.orm import Session

from any_vector import AuthenticationError, Record, _postgres_replies
from any_vector import ProviderError as VectorDatabaseError
from any_vector.providers import pgvector
from gateway.api.deps.vector_stores import get_vector_store_search
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import create_unit_of_work
from gateway.exceptions.vector_stores_exceptions import (
    ReindexInProgressError,
    ReindexNotPausedError,
    ReindexOverError,
    ReindexUnnecessaryError,
    WorkspacePostgresDisabledError,
)
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageLog
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    VectorStore,
    VectorStoreChunk,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreJob,
    VectorStoreLeftover,
    VectorStoreReindex,
    VectorStoreReindexReason,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.repositories.vector_stores.vector_store_chunk_repository import VectorStoreChunkRepository
from gateway.repositories.vector_stores.vector_store_job_repository import VectorStoreJobRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository
from gateway.services.vector_stores import (
    ReindexPayer,
    StoreCaller,
    VectorStoreReindexing,
    _ingestion,
    _reindexing,
    cancel_reindex,
    resume_reindex,
    start_reindex,
)
from gateway.services.vector_stores._backlog import VectorStoreBacklog
from gateway.services.vector_stores._removals import stage_store_removal
from gateway.services.vector_stores._search import UnsearchedFiles

from ._vector_database_fake import FakeVectorDatabase, run_removals
from .test_vector_store_ingestion import (
    _DIMENSION,
    _STORES,
    Clock,
    Embeddings,
    _attach,
    _connect,
    _file,
    _secret_key,  # noqa: F401
    _vector_of,
    _worker,
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_ingestion import (
    _store as _new_store,
)
from .test_vector_store_search import SearchFakeDatabases, fake_db  # noqa: F401

_SMALL = "openai:text-embedding-3-small"
_LARGE = "openai:text-embedding-3-large"
_WIDE = 12
_SHORT = "A note about the harbor and nothing else."


class TwoModels(Embeddings):
    """The small model answers with 8 values, the large one with 12. ``reads`` cuts a model's input silently."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[str, list[str]]] = []
        self.reads: dict[str, int] = {}
        self.fails: Callable[[str, list[str]], Exception | None] = lambda _model, _texts: None

    async def __call__(self, **kwargs: Any) -> Any:
        model = f"{kwargs.get('provider')}:{kwargs['model']}"
        inputs = kwargs["inputs"]
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        error = self.fails(model, texts)
        if error is not None:
            raise error
        self.sent.append((model, texts))
        self.dimension = _WIDE if model == _LARGE else _DIMENSION
        seen = [text[: self.reads.get(model, len(text))] for text in texts]
        return await super().__call__(**{**kwargs, "inputs": seen})

    def passages(self, model: str) -> list[str]:
        """What a model was sent, the samples that measure it aside."""
        return [text for used, texts in self.sent if used == model for text in texts if "river" not in text]


@pytest.fixture
def embeddings() -> Iterator[TwoModels]:
    fake = TwoModels()
    with patch("gateway.api.routes.embeddings.aembedding", new=fake):
        yield fake


@pytest.fixture
def clock() -> Clock:
    """Ahead of the database's own clock, which dates the jobs the API queues."""
    clock = Clock()
    clock.now += timedelta(minutes=1)
    return clock


@pytest.fixture
def worker(client: TestClient, fake_db: SearchFakeDatabases, clock: Clock) -> VectorStoreReindexing:
    return cast(VectorStoreReindexing, _worker(client, fake_db, clock=clock))


def _call[T](client: TestClient, step: Callable[[], Awaitable[T]]) -> T:
    portal = client.portal
    assert portal is not None
    return portal.call(step)


def _on_store[T](
    client: TestClient, store_id: str, act: Callable[[VectorStoreRepositories, VectorStore], Awaitable[T]]
) -> T:
    async def acting() -> T:
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            store = await repos.stores.by_id_locked(store_id)
            assert store is not None
            return await act(repos, store)

    return _call(client, acting)


def _start(client: TestClient, store_id: str, key: dict[str, Any], *, model: str = _LARGE, **options: Any) -> str:
    async def start(repos: VectorStoreRepositories, store: VectorStore) -> str:
        payer = ReindexPayer(key["id"], key["user_id"])
        options.setdefault("dimension", None)
        return (await start_reindex(repos, store, model=model, payer=payer, **options)).id

    return _on_store(client, store_id, start)


def _resume(client: TestClient, store_id: str, run_id: str, key: dict[str, Any], clock: Clock, **options: Any) -> None:
    async def resume(repos: VectorStoreRepositories, _store: VectorStore) -> None:
        run = await repos.reindexes.locked(run_id)
        assert run is not None
        await resume_reindex(repos, run, payer=ReindexPayer(key["id"], key["user_id"]), now=clock(), **options)

    _on_store(client, store_id, resume)


def _cancel(client: TestClient, store_id: str, run_id: str, clock: Clock) -> None:
    async def cancel(repos: VectorStoreRepositories, store: VectorStore) -> None:
        run = await repos.reindexes.locked(run_id)
        assert run is not None
        await cancel_reindex(repos, store, run, now=clock(), late_until=clock() + timedelta(hours=1))

    _on_store(client, store_id, cancel)


def _steer(client: TestClient, worker: VectorStoreReindexing) -> bool:
    return _call(client, worker.steer_once)


def _work(client: TestClient, worker: VectorStoreReindexing) -> int:
    done = 0
    while _call(client, worker.run_once):
        done += 1
        assert done < 100
    return done


def _drive(client: TestClient, worker: VectorStoreReindexing, clock: Clock, *, rounds: int = 12) -> None:
    """Every job that is due, a few seconds at a time."""
    for _ in range(rounds):
        while _steer(client, worker):
            pass
        _work(client, worker)
        clock.now += timedelta(seconds=6)


def _run(test_db: Session, run_id: str) -> VectorStoreReindex:
    test_db.expire_all()
    run = test_db.get(VectorStoreReindex, run_id)
    assert run is not None
    return run


def _store_row(test_db: Session, store_id: str) -> VectorStore:
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    return store


def _collection(databases: SearchFakeDatabases, store_id: str, version: int) -> dict[str, Any] | None:
    return databases.state.collections.get(f"otari_{store_id}_v{version}")


def _files_in(databases: SearchFakeDatabases, store_id: str, version: int) -> set[str]:
    return {point.metadata["file_id"] for point in (_collection(databases, store_id, version) or {}).values()}


def _served(test_db: Session, file_id: str) -> set[int]:
    test_db.expire_all()
    publications = select(VectorStoreFilePublication.index_version).where(VectorStoreFilePublication.file_id == file_id)
    return set(test_db.execute(publications).scalars())


def _search(client: TestClient, headers: dict[str, str], store_id: str) -> tuple[int, set[str]]:
    response = client.post(f"{_STORES}/{store_id}/search", json={"query": "harbor"}, headers=headers)
    return response.status_code, {hit["file_id"] for hit in response.json().get("data", [])}


@pytest.fixture
def filled(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
) -> tuple[str, str]:
    """Two files searchable with the small model: one of several passages, one of a single one."""
    files = (
        _attach(client, api_key_header, ready, attributes={"team": "docs"}),
        _attach(client, api_key_header, ready, content=_SHORT.encode(), name="harbor.txt"),
    )
    assert _work(client, worker) == 2
    embeddings.sent.clear()
    return files


def test_a_store_moves_to_another_model_and_stays_searchable(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = dict(_collection(fake_db, ready, 1) or {})
    # The text comes back from the store's own database, not from the files.
    monkeypatch.setattr(
        "gateway.services.vector_stores._ingestion.file_extractors.extract_text_sync",
        lambda *_args: pytest.fail("read a file"),
    )
    run_id = _start(client, ready, api_key_obj)

    assert _steer(client, worker) is True
    assert _run(test_db, run_id).status == "in_progress"
    assert _steer(client, worker) is True
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert _call(client, worker.run_once) is True
    # One file is ready in the next index and one is not: the search still sees both, in the old one.
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert {model for model, texts in embeddings.sent if texts == ["harbor"]} == {_SMALL}
    _drive(client, worker, clock)

    run = _run(test_db, run_id)
    assert (run.status, run.error, run.to_embedding_dimension) == ("completed", None, _WIDE)
    store = _store_row(test_db, ready)
    assert (store.index_version, store.embedding_model, store.embedding_dimension) == (2, _LARGE, _WIDE)
    assert (store.embedding_target, store.next_index_version) == (_LARGE, None)
    new = _collection(fake_db, ready, 2) or {}
    assert sorted(point.text for point in new.values()) == sorted(point.text for point in old.values())
    assert all(point.vector == _vector_of(point.text, _WIDE, _LARGE) for point in new.values())
    kept = {"chunk_index", "start_char", "end_char", "filename", "file_id", "vector_store_id", "team"}
    passages = {(p.text, *((key, p.metadata.get(key)) for key in sorted(kept))) for p in old.values()}
    assert {(p.text, *((key, p.metadata.get(key)) for key in sorted(kept))) for p in new.values()} == passages
    assert _collection(fake_db, ready, 1) == old
    assert all(_served(test_db, file_id) == {1, 2} for file_id in filled)
    embeddings.sent.clear()
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert embeddings.sent == [(_LARGE, ["harbor"])]
    billed = select(func.count()).select_from(UsageLog).where(UsageLog.model == "text-embedding-3-large")
    assert test_db.execute(billed).scalar_one() == 4
    assert _file(client, api_key_header, ready, filled[0])["status"] == "completed"


def test_asking_twice_starts_one_run_and_another_target_is_refused(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
) -> None:
    run_id = _start(client, ready, api_key_obj)
    assert _start(client, ready, api_key_obj) == run_id
    with pytest.raises(ReindexInProgressError):
        _start(client, ready, api_key_obj, dimension=4)


def test_the_model_the_store_has_is_refused(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
) -> None:
    with pytest.raises(ReindexUnnecessaryError):
        _start(client, ready, api_key_obj, model=_SMALL, dimension=_DIMENSION)


def test_a_file_attached_during_a_run_is_searchable_at_once_and_moves_too(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reindexing, "_CLOSING_FILES", 0)
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")

    # The upload goes ahead of the two files waiting.
    assert _call(client, worker.run_once) is True
    assert _served(test_db, late) == {1}
    assert _search(client, api_key_header, ready)[1] == {*filled, late}
    _drive(client, worker, clock)

    assert _run(test_db, run_id).status == "completed"
    assert _files_in(fake_db, ready, 2) == {*filled, late}
    assert _search(client, api_key_header, ready)[1] == {*filled, late}


def test_an_upload_running_when_the_store_moves_starts_over_in_the_new_index(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _work(client, worker)
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    test_db.execute(update(VectorStoreReindex).values(closing_since=None))
    test_db.commit()
    clock.now += timedelta(seconds=6)

    async def move() -> None:
        embeddings.before = None
        assert await worker.steer_once()

    embeddings.before = move
    assert _call(client, worker.run_once) is True

    assert _run(test_db, run_id).status == "completed"
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == late)).scalar_one()
    assert (job.status, job.attempts - job.uncounted_attempts) == ("queued", 0)
    _work(client, worker)
    assert _served(test_db, late) == {2}
    assert late not in _files_in(fake_db, ready, 1)
    assert _search(client, api_key_header, ready)[1] == {*filled, late}


@pytest.mark.parametrize("too_many", [False, True], ids=["last-try-fails", "tries-already-spent"])
def test_an_upload_gets_its_tries_back_when_the_store_moves_under_it(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    too_many: bool,
) -> None:
    """Claimed on the old index with no try to spare, its attempt goes on against the new one."""
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _work(client, worker)
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    spent = worker._limits.max_attempts - (0 if too_many else 1)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.file_id == late).values(attempts=spent))
    test_db.execute(update(VectorStoreReindex).values(closing_since=None))
    test_db.commit()
    clock.now += timedelta(seconds=6)
    read = worker._target

    async def moved_first(claim: Any) -> Any:
        assert await worker.steer_once()
        return await read(claim)

    monkeypatch.setattr(worker, "_target", moved_first)
    if not too_many:
        embeddings.fails = lambda _model, _texts: ProviderError("crashed", provider_name="openai")
    assert _call(client, worker.run_once) is True
    assert _run(test_db, run_id).status == "completed"
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == late)).scalar_one()
    assert (job.status, job.attempts - job.uncounted_attempts) == (("succeeded" if too_many else "queued"), 0)


def test_a_file_an_older_worker_ends_in_the_old_index_is_brought_over_after_the_move(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == late).values(status="in_progress"))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    # The version before publications writes the file's row alone, for the index it began on.
    test_db.execute(delete(VectorStoreFilePublication).where(VectorStoreFilePublication.file_id == late))
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == late).values(status="completed"))
    test_db.commit()
    assert late not in _search(client, api_key_header, ready)[1]

    _drive(client, worker, clock, rounds=15)

    assert _search(client, api_key_header, ready)[1] == {*filled, late}


def test_what_an_older_worker_published_is_recorded_before_the_store_moves(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    test_db.execute(delete(VectorStoreFilePublication))
    test_db.commit()
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _store_row(test_db, ready).index_version == 2
    assert all(_served(test_db, file_id) == {1, 2} for file_id in filled)


def test_text_missing_from_the_database_is_read_from_the_file_again(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    old = fake_db.state.collections[f"otari_{ready}_v1"]
    texts = sorted(point.text for point in old.values())
    old.pop(next(point.id for point in old.values() if point.metadata["file_id"] == filled[0]))
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert sorted(point.text for point in (_collection(fake_db, ready, 2) or {}).values()) == texts


def test_a_model_that_ignores_the_end_of_a_text_gets_shorter_ones(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    embeddings.reads[_LARGE] = 420
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)

    assert _run(test_db, run_id).status == "completed"
    assert embeddings.passages(_LARGE)
    assert all(len(text) <= 420 for text in embeddings.passages(_LARGE))
    new = _collection(fake_db, ready, 2) or {}
    parts = {point.metadata.get("chunk_part") for point in new.values()}
    assert {"0", "1"} <= parts
    whole = " ".join(point.text for point in (_collection(fake_db, ready, 1) or {}).values()).split()
    assert set(" ".join(point.text for point in new.values()).split()) == set(whole)
    assert _file(client, api_key_header, ready, filled[0])["status"] == "completed"
    # The next upload meets the same model.
    embeddings.sent.clear()
    _attach(client, api_key_header, ready, content=("subject matter " * 300).encode())
    _work(client, worker)
    assert embeddings.passages(_LARGE) and all(len(text) <= 420 for text in embeddings.passages(_LARGE))


def test_parts_a_model_needed_are_cut_again_only_if_the_next_one_needs_it(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    embeddings.reads[_LARGE] = 420
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    parts = sorted(point.text for point in (_collection(fake_db, ready, 2) or {}).values())
    _start(client, ready, api_key_obj, model=_SMALL, dimension=None)
    _drive(client, worker, clock)
    assert _store_row(test_db, ready).index_version == 3
    assert sorted(point.text for point in (_collection(fake_db, ready, 3) or {}).values()) == parts


def test_a_file_that_cannot_be_brought_over_pauses_the_run_until_somebody_decides(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    old = fake_db.state.collections[f"otari_{ready}_v1"]
    lost = next(point for point in old.values() if point.metadata["file_id"] == filled[1])
    del old[lost.id]
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == filled[1]).values(attached_by=None))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "files_failed")
    assert _store_row(test_db, ready).index_version == 1
    spent = len(embeddings.sent)

    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    # The file that worked is not embedded again.
    assert len(embeddings.sent) == spent

    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _search(client, api_key_header, ready)[1] == {filled[0]}


def test_failures_accepted_from_the_start_are_at_most_one_file_in_ten(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    def lose(file_id: str) -> None:
        old = fake_db.state.collections[f"otari_{ready}_v1"]
        for point_id in [point.id for point in old.values() if point.metadata["file_id"] == file_id]:
            del old[point_id]
        test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(attached_by=None))
        test_db.commit()

    lose(filled[1])
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    _cancel(client, ready, run_id, clock)
    for number in range(8):
        _attach(client, api_key_header, ready, content=f"Harbor note {number}.".encode())
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_key_that_can_no_longer_pay_pauses_the_run_and_another_carries_on(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(is_active=False))
    test_db.commit()
    _work(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason, run.closing_since) == ("paused", "api_key", None)
    assert embeddings.passages(_LARGE) == []
    waiting = select(VectorStoreJob).where(VectorStoreJob.kind == "reindex_file")
    assert {(job.status, job.attempts - job.uncounted_attempts) for job in test_db.execute(waiting).scalars()} == {
        ("queued", 0)
    }
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "paused"

    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(is_active=True))
    test_db.commit()
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_rate_limit_holds_back_the_run_and_not_the_uploads(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reindexing, "_CLOSING_FILES", 0)
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    embeddings.fails = lambda model, _texts: RateLimitError("slow down") if model == _LARGE else None
    assert _call(client, worker.run_once) is True
    # The other file does not try its luck.
    assert _call(client, worker.run_once) is False
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    assert _call(client, worker.run_once) is True
    assert _served(test_db, late) == {1}

    embeddings.fails = lambda _model, _texts: None
    clock.now += timedelta(minutes=2)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_model_that_is_down_pauses_the_run_once_no_file_passes(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    embeddings.fails = lambda _model, _texts: ProviderError("down", provider_name="openai")
    for _ in range(12):
        _work(client, worker)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")

    embeddings.fails = lambda _model, _texts: None
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_database_that_refuses_the_connection_pauses_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    fake_db.state.upsert_error = AuthenticationError("fake", 401)
    _call(client, worker.run_once)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "vector_database")


@pytest.mark.parametrize("case", ["unknown model", "another width", "same model"])
def test_a_target_that_cannot_work_fails_before_anything_is_embedded(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    case: str,
) -> None:
    if case == "unknown model":
        run_id = _start(client, ready, api_key_obj, model="nowhere:embed")
    elif case == "another width":
        run_id = _start(client, ready, api_key_obj, dimension=5)
    else:
        test_db.execute(update(VectorStore).values(embedding_model="an-alias"))
        test_db.commit()
        run_id = _start(client, ready, api_key_obj, model=_SMALL)
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    reasons = {
        "unknown model": "embedding_model",
        "another width": "embedding_dimension",
        "same model": "nothing_to_change",
    }
    assert (run.status, run.reason) == ("failed", reasons[case]), run.error
    assert embeddings.passages(_LARGE) == []
    store = _store_row(test_db, ready)
    assert (store.index_version, store.next_index_version) == (1, None)
    # A new run may start, in an index of its own.
    assert _run(test_db, _start(client, ready, api_key_obj)).to_index_version == 3


def test_a_cancelled_run_leaves_the_store_alone_and_its_index_number_is_not_used_again(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _call(client, worker.run_once)
    assert _collection(fake_db, ready, 2)
    _cancel(client, ready, run_id, clock)
    _cancel(client, ready, run_id, clock)
    with pytest.raises(ReindexNotPausedError):
        _resume(client, ready, run_id, api_key_obj, clock)
    run_removals(client, fake_db, since=clock())
    _drive(client, worker, clock)

    assert _collection(fake_db, ready, 2) is None
    assert _run(test_db, run_id).status == "cancelled"
    assert _store_row(test_db, ready).index_version == 1
    assert _search(client, api_key_header, ready) == (200, set(filled))
    recorded = select(VectorStoreChunk.index_version).distinct()
    assert set(test_db.execute(recorded).scalars()) == {1}
    again = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, again).status == "completed"
    assert _store_row(test_db, ready).index_version == 3
    with pytest.raises(ReindexOverError):
        _cancel(client, ready, again, clock)


def test_a_run_cancelled_while_a_file_is_embedded_writes_nothing_more(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)

    async def cancel() -> None:
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            store = await repos.stores.by_id_locked(ready)
            run = await repos.reindexes.locked(run_id)
            assert store is not None and run is not None
            await cancel_reindex(repos, store, run, now=clock(), late_until=clock() + timedelta(hours=1))

    embeddings.before = cancel
    upserts = fake_db.state.upserts
    assert _call(client, worker.run_once) is True
    assert fake_db.state.upserts == upserts
    assert _run(test_db, run_id).status == "cancelled"


def test_uploads_wait_for_the_last_files_and_never_longer_than_five_minutes(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    assert _run(test_db, run_id).closing_since is not None
    test_db.execute(update(VectorStoreReindex).values(wait_until=clock() + timedelta(hours=1)))
    test_db.commit()
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    assert _work(client, worker) == 0
    # Even with no worker left to end it.
    clock.now += timedelta(minutes=5, seconds=1)
    assert _work(client, worker) == 1
    assert _served(test_db, late) == {1}
    _steer(client, worker)
    run = _run(test_db, run_id)
    assert run.closing_since is None and run.close_after is not None
    clock.now += timedelta(minutes=1)
    _steer(client, worker)
    assert _run(test_db, run_id).closing_since is None


def test_a_file_resumes_where_a_dead_worker_left_it(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = cast(
        VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    )
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    calls = 0

    def die(model: str, _texts: list[str]) -> Exception | None:
        nonlocal calls
        calls += model == _LARGE
        return ProviderError("down", provider_name="openai") if calls == 3 else None

    embeddings.fails = die
    _work(client, worker)
    clock.now += timedelta(minutes=1)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    passages = embeddings.passages(_LARGE)
    assert len(passages) == len(set(passages)) == len(_collection(fake_db, ready, 2) or {})


def test_the_old_index_goes_after_a_week_and_the_store_stays(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    clock.now += timedelta(days=6, hours=23)
    _drive(client, worker, clock, rounds=1)
    run_removals(client, fake_db, since=clock())
    assert _collection(fake_db, ready, 1)
    clock.now += timedelta(hours=1)
    _drive(client, worker, clock, rounds=1)
    run_removals(client, fake_db, since=clock())
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))

    assert _collection(fake_db, ready, 1) is None
    assert _run(test_db, run_id).old_index_removed_at is not None
    assert all(_served(test_db, file_id) == {2} for file_id in filled)
    assert _search(client, api_key_header, ready) == (200, set(filled))
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    clock.now += timedelta(days=30)
    assert _steer(client, worker) is False
    # The rows still name the index that is gone; another move reads the live one.
    _start(client, ready, api_key_obj, model=_SMALL)
    _drive(client, worker, clock)
    assert _store_row(test_db, ready).index_version == 3
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_chunks_kept_for_a_failed_file_do_not_outlive_their_index(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = cast(
        VectorStoreReindexing,
        _worker(
            client,
            fake_db,
            clock=clock,
            vector_store_ingestion_embedding_batch=1,
            vector_store_ingestion_max_attempts=1,
            vector_store_ingestion_kept_chunks_days=60,
        ),
    )
    sent = 0

    def once(_model: str, _texts: list[str]) -> Exception | None:
        nonlocal sent
        sent += 1
        return ProviderError("down", provider_name="openai") if sent == 2 else None

    embeddings.fails = once
    failed = _attach(client, api_key_header, ready)
    _work(client, worker)
    embeddings.fails = lambda _model, _texts: None
    row = test_db.get(VectorStoreFile, (ready, failed))
    assert row is not None and row.status == "failed" and row.chunk_count == 1
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    clock.now += timedelta(days=8)
    _drive(client, worker, clock, rounds=1)
    clock.now += timedelta(days=60)
    assert _call(client, worker.sweep_kept) is False
    attached = client.post(f"{_STORES}/{ready}/files", json={"file_id": failed}, headers=api_key_header)
    assert attached.status_code == 200, attached.text
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == failed)).scalar_one()
    assert job.kept_until is None
    _work(client, worker)
    assert _file(client, api_key_header, ready, failed)["status"] == "completed"
    assert _served(test_db, failed) == {2}


@pytest.mark.parametrize("when", ["during", "after"])
@pytest.mark.parametrize("how", ["delete", "forget"])
def test_a_deleted_or_forgotten_store_names_every_index_it_has(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    workspace_id: str,
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    when: str,
    how: str,
) -> None:
    _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _call(client, worker.run_once)
    if when == "after":
        _drive(client, worker, clock)
        assert _store_row(test_db, ready).index_version == 2
    if how == "delete":
        assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
        run_removals(client, fake_db, since=clock())
        assert fake_db.state.collections == {}
    else:
        forgotten = client.post(
            f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{ready}/forget", headers=master_key_header
        )
        assert forgotten.status_code == 200, forgotten.text
        record = test_db.execute(select(ForgottenVectorStore)).scalar_one()
        assert set(record.collection_names) == {f"otari_{ready}_v1", f"otari_{ready}_v2"}
    _drive(client, worker, clock, rounds=1)
    assert test_db.execute(select(VectorStoreReindex)).first() is None


@pytest.mark.parametrize("when", ["during", "after"])
def test_a_removed_file_leaves_every_index(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    when: str,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _work(client, worker)
    if when == "after":
        _drive(client, worker, clock)
        assert _store_row(test_db, ready).index_version == 2
    removed = client.delete(f"{_STORES}/{ready}/files/{filled[0]}", headers=api_key_header)
    assert removed.status_code == 200, removed.text
    run_removals(client, fake_db, since=clock())
    assert _files_in(fake_db, ready, 1) == _files_in(fake_db, ready, 2) == {filled[1]}
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_store_with_no_file_moves_at_once(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock, rounds=1)
    assert _run(test_db, run_id).status == "completed"
    assert _store_row(test_db, ready).embedding_model == _LARGE


def test_a_file_completed_as_the_store_is_about_to_move_is_not_left_behind(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == late).values(status="in_progress"))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _work(client, worker)
    moving = worker._move

    async def completed_first(step: Any) -> bool:
        async with create_unit_of_work() as uow, uow:
            row = await VectorStoreRepositories.on(uow).files.in_store_locked(ready, late)
            assert row is not None
            row.status = "completed"
        return await moving(step)

    monkeypatch.setattr(worker, "_move", completed_first)
    clock.now += timedelta(seconds=6)
    _steer(client, worker)
    assert _run(test_db, run_id).status == "in_progress"
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _served(test_db, late) == {1, 2}


def test_a_re_index_leaves_the_last_slot_to_uploads(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
) -> None:
    beside = cast(VectorStoreReindexing, _worker(client, fake_db, clock=clock, name="worker-2"))
    beside._slots = worker._slots
    _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    second: list[bool] = []

    async def meanwhile() -> None:
        embeddings.before = None
        second.append(await beside.run_once())

    embeddings.before = meanwhile
    assert _call(client, worker.run_once) is True
    assert second == [False]
    assert _call(client, beside.run_once) is True


def test_a_re_index_uploads_keep_waiting_gets_a_turn(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reindexing, "_CLOSING_FILES", 0)
    worker = cast(VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_concurrency=1))
    _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    uploads = [_attach(client, api_key_header, ready, content=f"Harbor {n}.".encode()) for n in range(3)]

    def ended() -> tuple[int, int]:
        test_db.expire_all()
        copied = [file_id for file_id in filled if _served(test_db, file_id) == {1, 2}]
        return len([file_id for file_id in uploads if _served(test_db, file_id)]), len(copied)

    _call(client, worker.run_once)
    assert ended() == (1, 0)
    clock.now += timedelta(minutes=10, seconds=1)
    _call(client, worker.run_once)
    assert ended() == (1, 1)
    # With a single slot the next turn is an upload's, however long the other file has waited.
    _call(client, worker.run_once)
    assert ended() == (2, 1)


def test_a_dead_steering_job_is_taken_over(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.kind == "reindex_store")
        .values(status="running", attempts=1, heartbeat_at=clock(), claimed_by="dead")
    )
    test_db.commit()
    assert _steer(client, worker) is False
    clock.now += timedelta(hours=1)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_the_files_of_a_re_index_are_counted_apart_from_uploads(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
) -> None:
    _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    clock.now += timedelta(seconds=30)
    backlog = _call(client, VectorStoreBacklog(create_unit_of_work, lease=timedelta(minutes=5), clock=clock).read)
    assert (backlog.files_waiting, backlog.reindex_waiting, backlog.reindex_running) == (0, 2, 0)
    assert backlog.reindex_oldest_seconds >= 30


def test_a_resume_while_the_steering_job_parks_itself_is_not_missed(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    test_db.execute(update(VectorStoreReindex).values(status="paused", reason="budget"))
    test_db.commit()
    resting = worker._rest

    async def resumed_first(step: Any, wait: timedelta, *, after: str) -> None:
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            run = await repos.reindexes.locked(run_id)
            assert run is not None
            await resume_reindex(repos, run, payer=ReindexPayer(api_key_obj["id"], api_key_obj["user_id"]), now=clock())
        await resting(step, wait, after=after)

    with monkeypatch.context() as patched:
        patched.setattr(worker, "_rest", resumed_first)
        assert _steer(client, worker) is True
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_the_workers_loops_carry_a_run_to_its_end(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reindexing, "_STEP_EVERY", timedelta(0))
    run_id = _start(client, ready, api_key_obj)

    async def until_moved() -> None:
        loops = asyncio.create_task(
            _ingestion.VectorStoreIngestion.run_workers(
                lambda: worker, concurrency=1, poll_interval=0.001, steering=lambda: worker
            )
        )
        try:
            async with asyncio.timeout(20):
                while True:
                    async with create_unit_of_work() as uow, uow:
                        run = await VectorStoreRepositories.on(uow).reindexes.by_id(run_id)
                        assert run is not None
                        if run.status == "completed":
                            return
                    await asyncio.sleep(0.01)
        finally:
            loops.cancel()
            await asyncio.gather(loops, return_exceptions=True)

    _call(client, until_moved)
    assert _store_row(test_db, ready).index_version == 2


def _written_by_an_older_worker(test_db: Session) -> None:
    """An instance from before publications records what is served on the file's row alone."""
    test_db.execute(delete(VectorStoreFilePublication))
    test_db.commit()


def _ends_late(test_db: Session, file_id: str, *, completed: bool) -> None:
    status = "completed" if completed else "in_progress"
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(status=status))
    test_db.commit()


def _only(test_db: Session, file_id: str, clock: Clock) -> None:
    """Leave this file's copy as the only one due."""
    others = update(VectorStoreJob).where(VectorStoreJob.kind == "reindex_file", VectorStoreJob.file_id != file_id)
    test_db.execute(others.values(run_after=clock() + timedelta(days=1)))
    test_db.commit()


async def _pause(run_id: str) -> None:
    async with create_unit_of_work() as uow, uow:
        run = await VectorStoreRepositories.on(uow).reindexes.locked(run_id)
        assert run is not None
        run.status = "paused"


def _down(model: str, _texts: list[str]) -> Exception | None:
    return ProviderError("down", provider_name="openai") if model == _LARGE else None


async def _backend(db: Any) -> int:
    return cast(int, (await db.execute(text("SELECT pg_backend_pid()"))).scalar_one())


async def _until_blocked(waiting: list[int], holding: int) -> None:
    """Until the one session waits for a lock the other one holds."""
    blocked = text("SELECT :holding = ANY(pg_blocking_pids(:waiting))")
    async with asyncio.timeout(10):
        while True:
            if waiting:
                async with create_unit_of_work() as uow, uow:
                    db = VectorStoreRepositories.on(uow).stores.db
                    if (await db.execute(blocked, {"holding": holding, "waiting": waiting[0]})).scalar_one():
                        return
            await asyncio.sleep(0.01)


def test_a_copy_that_fails_leaves_what_an_older_worker_published(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _written_by_an_older_worker(test_db)
    served = dict(_collection(fake_db, ready, 1) or {})
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    embeddings.fails = _down
    for _ in range(12):
        _work(client, worker)
        clock.now += timedelta(minutes=16)

    assert _run(test_db, run_id).status == "paused"
    assert _collection(fake_db, ready, 1) == served
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_a_copy_that_fails_leaves_what_another_run_wrote(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = cast(
        VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    )
    late = _attach(client, api_key_header, ready, content=_long(3))
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    first = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, first).status == "completed"
    _ends_late(test_db, late, completed=True)
    clock.now += timedelta(minutes=2)
    # The first run queues the late file, and the second starts before it is brought over.
    _steer(client, worker)
    of_first = update(VectorStoreJob).where(VectorStoreJob.reindex_id == first, VectorStoreJob.file_id == late)
    test_db.execute(of_first.values(run_after=clock() + timedelta(days=1)))
    test_db.commit()
    second = _start(client, ready, api_key_obj, model=_SMALL)
    _steer(client, worker)
    _steer(client, worker)
    _only(test_db, late, clock)
    beside = cast(VectorStoreReindexing, _worker(client, fake_db, clock=clock, name="worker-2"))
    calls = 0

    async def first_run_gives_up() -> None:
        nonlocal calls
        calls += 1
        if calls < 2:
            return
        embeddings.before = None
        async with create_unit_of_work() as uow, uow:
            await VectorStoreRepositories.on(uow).jobs.db.execute(of_first.values(run_after=clock()))
        embeddings.fails = lambda model, texts: (
            InvalidRequestError("content policy", provider_name="openai")
            if model == _LARGE and "harbor1 " in " ".join(texts)
            else None
        )
        assert await beside.run_once()
        # The call this one interrupts is the small model's.
        embeddings.dimension = _DIMENSION

    embeddings.before = first_run_gives_up
    assert _call(client, worker.run_once) is True

    assert _run(test_db, second).status == "in_progress"
    assert 3 in _served(test_db, late)
    jobs = select(VectorStoreJob.status).where(VectorStoreJob.reindex_id == first, VectorStoreJob.file_id == late)
    assert test_db.execute(jobs).scalar_one() == "failed"

    def passages(version: int) -> int:
        points = (_collection(fake_db, ready, version) or {}).values()
        return sum(point.metadata["file_id"] == late for point in points)

    assert passages(3) == passages(1) > 1


def test_a_text_the_provider_refuses_fails_its_file_and_not_the_run(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai") if model == _LARGE and _SHORT in texts else None
    )
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _search(client, api_key_header, ready)[1] == {filled[0]}


@pytest.mark.parametrize("resumed", [False, True])
def test_a_file_being_copied_when_its_run_pauses_stops_spending_and_carries_on(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
    resumed: bool,
) -> None:
    worker = cast(
        VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    )
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    copied = {column.key: getattr(key, column.key) for column in APIKey.__mapper__.column_attrs}
    test_db.add(APIKey(**{**copied, "id": "another", "key_hash": "another"}))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    _only(test_db, filled[0], clock)

    async def pause() -> None:
        embeddings.before = None
        await _pause(run_id)
        if resumed:
            async with create_unit_of_work() as uow, uow:
                repos = VectorStoreRepositories.on(uow)
                run = await repos.reindexes.locked(run_id)
                assert run is not None
                await resume_reindex(repos, run, payer=ReindexPayer("another", api_key_obj["user_id"]), now=clock())

    embeddings.before = pause
    _call(client, worker.run_once)
    # The call that was out is paid for and kept.
    assert len(embeddings.passages(_LARGE)) == 1
    if not resumed:
        _resume(client, ready, run_id, {**api_key_obj, "id": "another"}, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    passages = embeddings.passages(_LARGE)
    assert len(passages) == len(set(passages))
    paid = select(UsageLog.api_key_id).where(UsageLog.model == "text-embedding-3-large").order_by(UsageLog.timestamp)
    test_db.expire_all()
    keys = list(test_db.execute(paid).scalars())
    # The three samples, then one passage; everything after is the new key's.
    assert keys[:4] == [api_key_obj["id"]] * 4 and set(keys[4:]) == {"another"}


def test_a_rate_limit_met_with_a_replaced_key_does_not_hold_back_the_new_one(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    copied = {column.key: getattr(key, column.key) for column in APIKey.__mapper__.column_attrs}
    test_db.add(APIKey(**{**copied, "id": "another", "key_hash": "another"}))
    test_db.commit()
    run_id = _prepared(client, worker, ready, api_key_obj)

    async def replace_the_key() -> None:
        embeddings.before = None
        await _pause(run_id)
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            run = await repos.reindexes.locked(run_id)
            assert run is not None
            await resume_reindex(repos, run, payer=ReindexPayer("another", api_key_obj["user_id"]), now=clock())
        raise RateLimitError("slow down")

    embeddings.before = replace_the_key
    assert _call(client, worker.run_once) is True
    run = _run(test_db, run_id)
    assert (run.status, run.wait_until, run.rate_limited_since) == ("in_progress", None, None)
    assert _work(client, worker) == 2


@pytest.mark.parametrize("in_the_comparison", [False, True])
def test_a_busy_gateway_is_never_the_files_fault_nor_pauses_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    in_the_comparison: bool,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)

    async def busy(_self: FakeVectorDatabase, _collection: str, _ids: list[str]) -> list[Record]:
        raise VectorDatabaseError("pgvector", None, "busy")

    if in_the_comparison:
        claim = worker._copies._claim_of(_job_of(test_db, run_id, filled[0]))
        test_db.execute(
            update(VectorStoreJob).where(VectorStoreJob.id == claim.job_id).values(status="running", attempts=1)
        )
        test_db.commit()
        claim = replace(claim, attempt=1)
        target = cast(_reindexing._CopyTarget, _call(client, lambda: worker._copies._target(claim)))
    with monkeypatch.context() as patched:
        patched.setattr(FakeVectorDatabase, "_fetch", busy)
        if in_the_comparison:
            _call(client, lambda: worker._copies._leave_out_if_others_pass(claim, target, "refused"))
        else:
            for _ in range(worker._limits.max_attempts * 2):
                assert _call(client, worker.run_once) is True
                clock.now += timedelta(minutes=1)
    job = _job_of(test_db, run_id, filled[0])
    assert (job.status, job.attempts - job.uncounted_attempts) == ("queued", 0)
    assert _run(test_db, run_id).status == "in_progress"
    clock.now += timedelta(minutes=1)
    _work(client, worker)
    assert _served(test_db, filled[0]) == {1, 2}


def test_a_database_the_operator_no_longer_allows_pauses_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)

    def refused(*_args: Any, **_options: Any) -> Any:
        raise WorkspacePostgresDisabledError

    with monkeypatch.context() as patched:
        patched.setattr(_ingestion, "tenant_database", refused)
        patched.setattr(_ingestion, "operator_database", refused)
        _work(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason, _failed_jobs(test_db, run_id)) == ("paused", "vector_database", 0)
    assert run.error is not None and "vector_store_workspace_postgres_enabled" in run.error
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_the_passages_read_at_once_fit_in_one_answer_of_postgresql() -> None:
    longest = pgvector.MAX_POINT_BYTES + 16 * pgvector.MAX_DIMENSION + _postgres_replies.ROW_OVERHEAD
    assert _reindexing._READ_BATCH * longest <= _postgres_replies.MAX_ROWS_BYTES


def test_a_file_read_back_keeps_no_vector_of_the_index_it_leaves(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    monkeypatch.setattr(_reindexing, "_READ_BATCH", 1)
    fetch = FakeVectorDatabase.fetch
    read: list[weakref.ref[Record]] = []
    kept: list[int] = []

    async def watched(self: FakeVectorDatabase, collection: str, ids: Sequence[str]) -> list[Record]:
        gc.collect()
        kept.append(sum(record() is not None for record in read))
        records = [record.model_copy(update={"vector": [1.0]}) for record in await fetch(self, collection, ids)]
        read.extend(weakref.ref(record) for record in records)
        return records

    monkeypatch.setattr(FakeVectorDatabase, "fetch", watched)
    assert _call(client, worker.run_once) is True
    assert _job_of(test_db, run_id, filled[0]).status == "succeeded"
    # The batch before may still be at hand, never more.
    assert len(kept) > 2 and max(kept) <= 1


def test_a_late_file_outlasts_a_model_that_is_down(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    _ends_late(test_db, late, completed=True)
    embeddings.fails = _down
    for _ in range(15):
        clock.now += timedelta(minutes=16)
        _drive(client, worker, clock, rounds=1)
    embeddings.fails = lambda _model, _texts: None
    clock.now += timedelta(hours=1)
    _drive(client, worker, clock, rounds=1)
    assert _search(client, api_key_header, ready)[1] == {*filled, late}


def test_a_step_that_ends_while_the_store_is_deleted_does_not_deadlock(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _start(client, ready, api_key_obj)
    settle = VectorStoreJobRepository.settle
    resting = asyncio.Event()
    removing: list[int] = []

    async def once_the_delete_waits(repo: Any, job_id: Any, attempt: int, values: dict[str, Any]) -> bool:
        if not resting.is_set():
            resting.set()
            await _until_blocked(removing, await _backend(repo.db))
        return await settle(repo, job_id, attempt, values)

    monkeypatch.setattr(VectorStoreJobRepository, "settle", once_the_delete_waits)

    async def remove() -> None:
        await resting.wait()
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            removing.append(await _backend(repos.stores.db))
            store = await repos.stores.by_id_locked(ready)
            assert store is not None
            await stage_store_removal(repos, store, now=clock(), late_until=clock())

    async def both() -> None:
        await asyncio.gather(worker.steer_once(), remove())

    _call(client, both)
    assert test_db.execute(select(VectorStoreJob)).first() is None


def test_recording_publications_and_purging_files_lock_them_in_one_order(
    client: TestClient, ready: str, filled: tuple[str, str], test_db: Session
) -> None:
    _written_by_an_older_worker(test_db)
    first, second = sorted(filled)
    # Rewritten last, so the table itself holds it after the other.
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == first).values(usage_bytes=1))
    test_db.commit()

    async def both() -> None:
        held = asyncio.Event()
        recording: list[int] = []

        async def purge() -> None:
            async with create_unit_of_work() as uow, uow:
                repos = VectorStoreRepositories.on(uow)
                await repos.files.in_store_locked(ready, first)
                held.set()
                await _until_blocked(recording, await _backend(repos.files.db))
                await repos.files.in_store_locked(ready, second)

        async def record() -> None:
            await held.wait()
            async with create_unit_of_work() as uow, uow:
                repos = VectorStoreRepositories.on(uow)
                recording.append(await _backend(repos.files.db))
                for plan in ("indexscan", "indexonlyscan", "bitmapscan"):
                    await repos.files.db.execute(text(f"SET LOCAL enable_{plan} = off"))
                await repos.files.record_publications(ready, 1)

        await asyncio.gather(purge(), record())

    _call(client, both)
    assert all(_served(test_db, file_id) == {1} for file_id in filled)


def test_an_account_out_of_quota_pauses_the_run_within_hours(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    embeddings.fails = lambda model, _texts: RateLimitError("insufficient_quota") if model == _LARGE else None
    for _ in range(24):
        _drive(client, worker, clock, rounds=1)
        clock.now += timedelta(minutes=5)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")

    embeddings.fails = lambda _model, _texts: None
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_an_upload_to_a_store_never_moved_is_not_cut_for_the_model(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    worker: VectorStoreReindexing,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gateway.api.routes._vector_store_ingestion.model_context_window", lambda *_args: 50)
    _attach(client, api_key_header, ready)
    _work(client, worker)
    assert not [p for p in (_collection(fake_db, ready, 1) or {}).values() if p.metadata.get("chunk_part")]


def _unsearched(client: TestClient, databases: SearchFakeDatabases, store_id: str) -> UnsearchedFiles:
    async def count() -> UnsearchedFiles:
        async with create_unit_of_work() as uow:
            async with uow:
                store = await VectorStoreRepositories.on(uow).stores.by_id(store_id)
            assert store is not None
            search = get_vector_store_search(uow, cast(Any, client.app).state.config, databases)
            caller = StoreCaller(workspace_id=store.workspace_id, user_id="default", may_read_files=True)
            return (await search.unsearched_files(caller, [store_id]))[store_id]

    return _call(client, count)


_WHOLE = {"type": "static", "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0}}


def _long(passages: int) -> bytes:
    """Text of at least this many passages, no two of them alike."""
    return " ".join(f"harbor{number}" for number in range(passages * 60)).encode()


def _points_of(databases: SearchFakeDatabases, store_id: str, version: int, file_id: str) -> list[Any]:
    points = (_collection(databases, store_id, version) or {}).values()
    return [point for point in points if point.metadata["file_id"] == file_id]


def _one_at_a_time(client: TestClient, databases: SearchFakeDatabases, clock: Clock) -> VectorStoreReindexing:
    return cast(
        VectorStoreReindexing, _worker(client, databases, clock=clock, vector_store_ingestion_embedding_batch=1)
    )


def _large_calls(test_db: Session) -> int:
    test_db.expire_all()
    billed = select(func.count()).select_from(UsageLog).where(UsageLog.model == "text-embedding-3-large")
    return test_db.execute(billed.where(UsageLog.status == "success")).scalar_one()


@pytest.mark.parametrize("when", ["during", "after"])
def test_a_store_of_small_passages_still_takes_a_large_one_whole(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    when: str,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    if when == "during":
        _steer(client, worker)
    else:
        _drive(client, worker, clock)
    large = _attach(client, api_key_header, ready, content=("subject matter " * 700).encode(), chunking=_WHOLE)
    _drive(client, worker, clock)

    assert _run(test_db, run_id).status == "completed"
    assert _file(client, api_key_header, ready, large)["status"] == "completed"
    assert [point.metadata.get("chunk_part") for point in _points_of(fake_db, ready, 2, large)] == [None]


@pytest.mark.parametrize("hiccup_at", [None, 1, 2, 3])
@pytest.mark.parametrize("how", ["cuts", "refuses"])
def test_a_measured_limit_is_the_models_and_not_the_stores_longest_passage(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    how: str,
    hiccup_at: int | None,
) -> None:
    calls = 0

    def answers(model: str, texts: list[str]) -> Exception | None:
        nonlocal calls
        calls += model == _LARGE
        if model == _LARGE and calls == hiccup_at:
            return ProviderError("overloaded", provider_name="openai")
        if how == "refuses" and model == _LARGE and any(len(text) > 5_000 for text in texts):
            return ContextLengthExceededError("maximum context length", provider_name="openai")
        return None

    embeddings.fails = answers
    if how == "cuts":
        embeddings.reads[_LARGE] = 5_000
    _start(client, ready, api_key_obj)
    for _ in range(4):
        _drive(client, worker, clock)
        clock.now += timedelta(minutes=16)
    limit = _store_row(test_db, ready).embedding_text_limit
    assert limit is not None and 300 < limit < 900


@pytest.mark.parametrize("fails", ["once", "on every long text"])
def test_a_failure_that_says_nothing_of_length_stores_no_limit(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    fails: str,
) -> None:
    calls = 0

    def failing(model: str, texts: list[str]) -> Exception | None:
        nonlocal calls
        calls += model == _LARGE
        long = any(len(text) > 2_000 for text in texts)
        if model == _LARGE and (calls == 1 if fails == "once" else long):
            return ProviderError("increase the physical batch size", provider_name="openai")
        return None

    embeddings.fails = failing
    run_id = _start(client, ready, api_key_obj)
    for _ in range(5):
        _drive(client, worker, clock)
        clock.now += timedelta(minutes=16)
    assert _run(test_db, run_id).status == "completed"
    assert _store_row(test_db, ready).embedding_text_limit is None

    embeddings.fails = lambda _model, _texts: None
    large = _attach(client, api_key_header, ready, content=("subject matter " * 700).encode(), chunking=_WHOLE)
    _work(client, worker)
    assert [point.metadata.get("chunk_part") for point in _points_of(fake_db, ready, 2, large)] == [None]


def test_a_catalog_window_too_small_for_the_stores_passages_fails_in_preparation(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gateway.api.routes._vector_store_ingestion.model_context_window", lambda *_args: 256)
    test_db.execute(update(VectorStoreFile).values(chunking_strategy=_WHOLE))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("failed", "embedding_model")
    assert run.error is not None and "4096" in run.error
    assert embeddings.passages(_LARGE) == []


def test_a_window_too_small_even_for_the_smallest_cut_fails_in_preparation(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    # The model reads a sixteenth of these passages, and less than that once the margin is taken off.
    embeddings.reads[_LARGE] = 46
    strategy = {"type": "static", "static": {"max_chunk_size_tokens": 112, "chunk_overlap_tokens": 0}}
    test_db.execute(update(VectorStoreFile).values(chunking_strategy=strategy))
    test_db.commit()
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("failed", "embedding_model")
    assert embeddings.passages(_LARGE) == []


def test_passages_cut_in_parts_never_pass_the_providers_inputs_per_call(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    most = 4
    worker = cast(
        VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=most)
    )
    embeddings.reads[_LARGE] = 420
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("too many inputs", provider_name="openai") if len(texts) > most else None
    )
    before = _attach(client, api_key_header, ready, content=_long(10))
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    after = _attach(client, api_key_header, ready, content=_long(10))
    _work(client, worker)

    for file_id in (before, after):
        assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
        words = [word for point in _points_of(fake_db, ready, 2, file_id) for word in point.text.split()]
        assert set(_long(10).decode().split()) <= set(words)


@pytest.mark.parametrize("down", ["model", "database"])
def test_an_outage_keeps_what_was_paid_for(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    down: str,
) -> None:
    monkeypatch.setattr(_ingestion, "_WRITE_RETRY_WAITS", ())
    worker = _one_at_a_time(client, fake_db, clock)
    long = _attach(client, api_key_header, ready, content=_long(10))
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    _steer(client, worker)
    _steer(client, worker)
    _only(test_db, long, clock)

    async def once_some_are_written() -> None:
        if len(_points_of(fake_db, ready, 2, long)) < 5:
            return
        if down == "model":
            embeddings.fails = _down
        else:
            # It still answers reads, as a full disk does.
            fake_db.state.before_upsert = unreachable

    def unreachable() -> None:
        raise VectorDatabaseError("fake", None, "network")

    embeddings.before = once_some_are_written
    for _ in range(12):
        _work(client, worker)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model" if down == "model" else "vector_database")
    kept = {point.id for point in _points_of(fake_db, ready, 2, long)}
    assert len(kept) >= 5
    paid = len(embeddings.passages(_LARGE))

    embeddings.before = None
    embeddings.fails = lambda _model, _texts: None
    fake_db.state.before_upsert = None
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)

    assert _run(test_db, run_id).status == "completed"
    new = _points_of(fake_db, ready, 2, long)
    assert kept < {point.id for point in new}
    assert sorted(point.text for point in new) == sorted(p.text for p in _points_of(fake_db, ready, 1, long))
    others = len(_collection(fake_db, ready, 2) or {}) - len(new)
    assert len(embeddings.passages(_LARGE)) - paid == len(new) - len(kept) + others
    assert len(_collection(fake_db, ready, 2) or {}) == len(_collection(fake_db, ready, 1) or {})
    if down == "model":
        # The samples, then each passage once.
        assert _large_calls(test_db) == 3 + len(new) + others


def test_a_file_that_gets_further_at_every_try_is_never_given_up(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = _one_at_a_time(client, fake_db, clock)
    long = _attach(client, api_key_header, ready, content=_long(14))
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    calls = 0

    def every_second(model: str, _texts: list[str]) -> Exception | None:
        nonlocal calls
        calls += model == _LARGE
        return ProviderError("down", provider_name="openai") if calls % 2 == 0 else None

    embeddings.fails = every_second
    for _ in range(40):
        clock.now += timedelta(minutes=16)
        _drive(client, worker, clock, rounds=1)

    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("completed", None)
    assert len(_points_of(fake_db, ready, 2, long)) > 10
    passages = embeddings.passages(_LARGE)
    assert len(passages) == len(set(passages))


def test_a_file_only_the_provider_fails_on_is_left_out_and_can_be_attached_again(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = _one_at_a_time(client, fake_db, clock)
    long = _attach(client, api_key_header, ready, content=_long(6))
    _work(client, worker)
    embeddings.fails = lambda model, texts: (
        ProviderError("crashed", provider_name="openai")
        if model == _LARGE and any("harbor200" in text for text in texts)
        else None
    )
    run_id = _start(client, ready, api_key_obj)
    for _ in range(12):
        _drive(client, worker, clock, rounds=2)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "files_failed")
    assert _file(client, api_key_header, ready, long)["status"] == "completed"
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"

    shown = _file(client, api_key_header, ready, long)
    assert (shown["status"], shown["usage_bytes"]) == ("failed", 0)
    assert "left out" in shown["last_error"]["message"] and _LARGE in shown["last_error"]["message"]
    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert (store["file_counts"]["completed"], store["file_counts"]["failed"]) == (2, 1)
    assert _unsearched(client, fake_db, ready) == UnsearchedFiles(indexing=0, failed=1)
    run_removals(client, fake_db, since=clock())
    assert _points_of(fake_db, ready, 2, long) == []
    assert _points_of(fake_db, ready, 1, long) != []

    embeddings.fails = lambda _model, _texts: None
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": long}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _work(client, worker)
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))
    assert _file(client, api_key_header, ready, long)["status"] == "completed"
    assert long in _search(client, api_key_header, ready)[1]
    assert len(_points_of(fake_db, ready, 2, long)) == len(_points_of(fake_db, ready, 1, long))


def test_a_late_file_that_cannot_be_moved_is_shown_as_failed(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    _ends_late(test_db, late, completed=True)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _LARGE and "late" in " ".join(texts)
        else None
    )
    _drive(client, worker, clock, rounds=15)
    shown = _file(client, api_key_header, ready, late)
    assert shown["status"] == "failed" and "left out" in shown["last_error"]["message"]


def _lose_the_key(test_db: Session, key: dict[str, Any]) -> None:
    test_db.execute(update(APIKey).where(APIKey.id == key["id"]).values(is_active=False))
    test_db.commit()


@pytest.mark.parametrize("why", ["key", "text", "model", "quota"])
@pytest.mark.parametrize("comes", ["at once", "on the last day"])
def test_a_late_file_that_never_passes_is_left_out_and_the_old_index_goes_on_time(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    why: str,
    comes: str,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    moved = _run(test_db, run_id).completed_at
    assert moved is not None
    if comes == "on the last day":
        clock.now = moved + timedelta(days=6, hours=23)
        _drive(client, worker, clock, rounds=1)
    _ends_late(test_db, late, completed=True)
    if why == "key":
        _lose_the_key(test_db, api_key_obj)
    elif why == "quota":
        embeddings.fails = lambda model, _texts: RateLimitError("insufficient_quota") if model == _LARGE else None
    elif why == "model":
        embeddings.fails = _down
    else:
        embeddings.fails = lambda model, texts: (
            ProviderError("crashed", provider_name="openai") if model == _LARGE and "late" in " ".join(texts) else None
        )

    while clock.now < moved + timedelta(days=2) or (comes != "at once" and clock.now < moved + timedelta(days=7)):
        _drive(client, worker, clock, rounds=1)
        clock.now += timedelta(minutes=30)
    _drive(client, worker, clock, rounds=1)

    row = test_db.execute(
        select(VectorStoreFile).where(VectorStoreFile.file_id == late).execution_options(populate_existing=True)
    ).scalar_one()
    assert row.status == "failed" and "left out" in (row.last_error_message or "")
    assert _unsearched(client, fake_db, ready).failed == 1
    clock.now = moved + timedelta(days=7, minutes=1)
    _drive(client, worker, clock, rounds=2)
    assert _run(test_db, run_id).old_index_removed_at is not None
    run_removals(client, fake_db, since=clock())
    assert _collection(fake_db, ready, 1) is None

    embeddings.fails = lambda _model, _texts: None
    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(is_active=True))
    test_db.commit()
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": late}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _work(client, worker)
    assert late in _search(client, api_key_header, ready)[1]


def test_a_paused_run_does_not_keep_the_index_before_it_for_a_late_file(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    first = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    second = _start(client, ready, api_key_obj, model=_SMALL)
    _call(client, lambda: _pause(second))
    _ends_late(test_db, late, completed=True)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.file_id == late).values(run_after=clock.now))
    test_db.commit()
    clock.now += timedelta(days=7, minutes=1)
    _drive(client, worker, clock, rounds=1)
    assert _run(test_db, first).old_index_removed_at is not None
    assert _file(client, api_key_header, ready, late)["status"] == "failed"
    assert _run(test_db, second).status == "paused"


def test_a_late_file_ends_when_the_index_it_was_in_is_already_gone(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    _ends_late(test_db, late, completed=True)
    clock.now += timedelta(minutes=2)
    _steer(client, worker)
    gone = update(VectorStoreReindex).where(VectorStoreReindex.id == run_id)
    test_db.execute(gone.values(old_index_removed_at=clock()))
    test_db.commit()
    embeddings.fails = _down
    for _ in range(8):
        _work(client, worker)
        clock.now += timedelta(minutes=16)
    jobs = select(VectorStoreJob.status).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == late)
    assert test_db.execute(jobs).scalar_one() == "failed"


def _only_tiny_texts(model: str, texts: list[str]) -> Exception | None:
    """The samples and the check of an outage pass; no passage does."""
    real = model == _LARGE and any("river" not in text for text in texts)
    return ProviderError("overloaded", provider_name="openai") if real else None


def test_a_model_that_fails_every_real_text_is_down_whatever_a_tiny_one_says(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    for number in range(28):
        _attach(client, api_key_header, ready, content=f"Harbor note number {number}.".encode())
    assert _work(client, worker) == 28
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    embeddings.fails = _only_tiny_texts
    for _ in range(8):
        _drive(client, worker, clock, rounds=1)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")

    embeddings.fails = lambda _model, _texts: None
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert client.get(f"{_STORES}/{ready}", headers=api_key_header).json()["file_counts"]["failed"] == 0


def _fails_on_poison(model: str, texts: list[str]) -> Exception | None:
    return ProviderError("crashed", provider_name="openai") if model == _LARGE and "poison" in " ".join(texts) else None


def test_bad_files_that_fail_together_are_skipped_by_a_run_told_to_skip_them(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    for number in range(40):
        _attach(client, api_key_header, ready, content=f"Harbor note number {number}.".encode())
    bad = {_attach(client, api_key_header, ready, content=f"A poison note, {n}.".encode()) for n in range(3)}
    _work(client, worker)
    embeddings.fails = _fails_on_poison
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    for _ in range(8):
        _drive(client, worker, clock, rounds=1)
        clock.now += timedelta(minutes=16)
    _drive(client, worker, clock, rounds=2)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("completed", None)
    assert {file_id for file_id in bad if _file(client, api_key_header, ready, file_id)["status"] == "failed"} == bad
    assert client.get(f"{_STORES}/{ready}", headers=api_key_header).json()["file_counts"]["failed"] == 3


def test_an_outage_with_one_file_left_pauses_a_run_told_to_skip_failures(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    for number in range(12):
        _attach(client, api_key_header, ready, content=f"Harbor note number {number}.".encode())
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj, skip_failed_files=True)
    _steer(client, worker)
    _steer(client, worker)
    last = update(VectorStoreJob).where(VectorStoreJob.kind == "reindex_file", VectorStoreJob.file_id == filled[1])
    test_db.execute(last.values(run_after=clock() + timedelta(minutes=5)))
    test_db.commit()
    assert _work(client, worker) == 13
    embeddings.fails = _only_tiny_texts
    for _ in range(8):
        clock.now += timedelta(minutes=16)
        _drive(client, worker, clock, rounds=1)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    embeddings.fails = lambda _model, _texts: None
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _file(client, api_key_header, ready, filled[1])["status"] == "completed"


def test_a_late_file_outlasts_a_model_that_only_answers_tiny_texts(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    _work(client, worker)
    _ends_late(test_db, late, completed=False)
    _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    _ends_late(test_db, late, completed=True)
    embeddings.fails = _only_tiny_texts
    for _ in range(40):
        clock.now += timedelta(minutes=16)
        _drive(client, worker, clock, rounds=1)
    assert _file(client, api_key_header, ready, late)["status"] == "completed"
    embeddings.fails = lambda _model, _texts: None
    clock.now += timedelta(hours=1)
    _drive(client, worker, clock, rounds=1)
    assert late in _search(client, api_key_header, ready)[1]


def test_a_refusal_of_length_and_then_an_unclear_failure_still_let_a_store_move(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    def answers(model: str, texts: list[str]) -> Exception | None:
        longest = max(len(text) for text in texts) if model == _LARGE else 0
        if longest > 15_000:
            return ContextLengthExceededError("maximum context length", provider_name="openai")
        return ProviderError("batch too large", provider_name="openai") if longest > 5_000 else None

    embeddings.fails = answers
    run_id = _start(client, ready, api_key_obj)
    for _ in range(5):
        _drive(client, worker, clock)
        clock.now += timedelta(minutes=16)
    assert _run(test_db, run_id).status == "completed"
    # Between what was refused and what passed, nothing says where the model's limit is.
    assert _store_row(test_db, ready).embedding_text_limit is None


@pytest.mark.parametrize("copied", [False, True])
def test_a_new_index_deleted_from_outside_ends_the_run(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    copied: bool,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    _steer(client, worker)
    _steer(client, worker)
    if copied:
        _work(client, worker)
    del fake_db.state.collections[f"otari_{ready}_v2"]
    del fake_db.state.dimensions[f"otari_{ready}_v2"]
    _drive(client, worker, clock)

    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("failed", "vector_database")
    assert run.error is not None and "deleted" in run.error
    assert _search(client, api_key_header, ready) == (200, set(filled))
    again = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, again).status == "completed"


def _rename(test_db: Session, databases: SearchFakeDatabases, store_id: str, run_id: str) -> tuple[str, str]:
    """Names no code would build from the store's id: the store's index, and the one the run is to build."""
    old, new = f"otari_{store_id}_v1_ab12", f"otari_{store_id}_v2_cd34"
    built = f"otari_{store_id}_v1"
    for kept in (databases.state.collections, databases.state.dimensions, databases.state.indexes):
        if built in kept:
            cast(dict[str, Any], kept)[old] = cast(dict[str, Any], kept).pop(built)
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(collection_name=old))
    test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == run_id).values(to_collection=new))
    test_db.commit()
    return old, new


@pytest.mark.parametrize("ending", ["expiry", "cancel", "delete during", "delete after", "forget"])
def test_a_run_uses_the_names_it_recorded_and_never_builds_them(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    workspace_id: str,
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    ending: str,
) -> None:
    run_id = _start(client, ready, api_key_obj)
    old, new = _rename(test_db, fake_db, ready, run_id)
    _steer(client, worker)
    _steer(client, worker)
    _call(client, worker.run_once)
    assert set(fake_db.state.collections) == {old, new}
    if ending in ("expiry", "delete after"):
        _drive(client, worker, clock)
        assert _store_row(test_db, ready).collection_name == new
        assert _run(test_db, run_id).from_collection == old
        assert _search(client, api_key_header, ready) == (200, set(filled))
        removed = client.delete(f"{_STORES}/{ready}/files/{filled[1]}", headers=api_key_header)
        assert removed.status_code == 200
        run_removals(client, fake_db, since=clock())
        for name in (old, new):
            assert {p.metadata["file_id"] for p in fake_db.state.collections[name].values()} == {filled[0]}
    if ending == "expiry":
        clock.now += timedelta(days=8)
        _drive(client, worker, clock, rounds=1)
        run_removals(client, fake_db, since=clock())
        assert set(fake_db.state.collections) == {new}
        assert _search(client, api_key_header, ready) == (200, {filled[0]})
        return
    if ending == "cancel":
        _cancel(client, ready, run_id, clock)
        run_removals(client, fake_db, since=clock())
        assert set(fake_db.state.collections) == {old}
        assert _search(client, api_key_header, ready) == (200, set(filled))
    elif ending == "forget":
        forget = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{ready}/forget"
        assert client.post(forget, headers=master_key_header).status_code == 200
        assert set(test_db.execute(select(ForgottenVectorStore)).scalar_one().collection_names) == {old, new}
    else:
        assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
        run_removals(client, fake_db, since=clock())
        assert fake_db.state.collections == {}


def test_a_store_renamed_before_its_first_upload_moves_and_drops_the_index_it_then_had(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    workspace_id: str,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, None)
    store_id = _new_store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    run_id = _start(client, store_id, api_key_obj)
    _steer(client, worker)
    renamed = f"otari_{store_id}_v1_ab12"
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(collection_name=renamed))
    test_db.commit()
    _work(client, worker)
    assert _files_in(fake_db, store_id, 1) == set() and renamed in fake_db.state.collections
    _drive(client, worker, clock)

    run = _run(test_db, run_id)
    assert (run.status, run.from_collection) == ("completed", renamed)
    assert _search(client, api_key_header, store_id) == (200, {file_id})
    clock.now += timedelta(days=8)
    _drive(client, worker, clock, rounds=1)
    run_removals(client, fake_db, since=clock())
    assert set(fake_db.state.collections) == {run.to_collection}


def test_what_a_run_wrote_is_cleaned_up_in_the_collection_it_recorded(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = _one_at_a_time(client, fake_db, clock)
    run_id = _start(client, ready, api_key_obj)
    _old, new = _rename(test_db, fake_db, ready, run_id)
    _steer(client, worker)
    _steer(client, worker)
    _only(test_db, filled[0], clock)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _LARGE and _SHORT not in texts and fake_db.state.collections.get(new)
        else None
    )
    _call(client, worker.run_once)
    assert fake_db.state.collections[new]
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _LARGE and _SHORT not in texts
        else None
    )
    _resume_paused(client, ready, run_id, api_key_obj, clock, worker, test_db)
    run_removals(client, fake_db, since=clock())
    assert {point.metadata["file_id"] for point in fake_db.state.collections[new].values()} == {filled[1]}


def _resume_paused(
    client: TestClient,
    store_id: str,
    run_id: str,
    key: dict[str, Any],
    clock: Clock,
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    clock.now += timedelta(days=2)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    _resume(client, store_id, run_id, key, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def _refuses_all_but_short(model: str, texts: list[str]) -> Exception | None:
    refused = model == _LARGE and _SHORT not in texts
    return InvalidRequestError("content policy", provider_name="openai") if refused else None


def _failed_jobs(test_db: Session, run_id: str) -> int:
    test_db.expire_all()
    failed = select(func.count()).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.status == "failed")
    return test_db.execute(failed).scalar_one()


def _job_of(test_db: Session, run_id: str, file_id: str) -> VectorStoreJob:
    test_db.expire_all()
    job = select(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == file_id)
    return test_db.execute(job).scalar_one()


def _prepared(
    client: TestClient, worker: VectorStoreReindexing, store_id: str, key: dict[str, Any], **options: Any
) -> str:
    """A run whose model is measured and whose files are queued."""
    run_id = _start(client, store_id, key, **options)
    _steer(client, worker)
    _steer(client, worker)
    return run_id


def test_a_model_that_refuses_every_text_is_down_and_no_file_is_blamed(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    embeddings.fails = lambda model, _texts: (
        InvalidRequestError("deployment misconfigured", provider_name="openai") if model == _LARGE else None
    )
    _work(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _failed_jobs(test_db, run_id) == 0


def test_a_model_that_answers_another_file_with_no_vector_is_down(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = _refuses_all_but_short

    def answer_nothing() -> None:
        embeddings.faults = ["empty"]

    embeddings.before = answer_nothing
    assert _work(client, worker) == 1
    assert embeddings.sent[-1] == (_LARGE, [_SHORT])
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _failed_jobs(test_db, run_id) == 0


@pytest.mark.parametrize("halves_pass", [True, False])
def test_a_text_of_another_file_too_long_is_halved_before_it_says_anything_of_the_model(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    halves_pass: bool,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)

    def fails(model: str, texts: list[str]) -> Exception | None:
        if model != _LARGE:
            return None
        if any(text not in _SHORT for text in texts):
            return InvalidRequestError("content policy", provider_name="openai")
        if halves_pass and _SHORT not in texts:
            return None
        return ContextLengthExceededError("too long", provider_name="openai")

    embeddings.fails = fails
    assert _work(client, worker) == 1
    run = _run(test_db, run_id)
    assert run.reason == (None if halves_pass else "embedding_model")
    assert _failed_jobs(test_db, run_id) == int(halves_pass)


def test_the_only_file_of_a_store_is_not_blamed_for_a_model_nothing_else_was_tried_on(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    only = _attach(client, api_key_header, ready)
    _work(client, worker)
    run_id = _prepared(client, worker, ready, api_key_obj)
    embeddings.fails = _refuses_all_but_short
    _work(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _failed_jobs(test_db, run_id) == 0
    refused = "The embedding call was refused (HTTP 400)."
    assert run.error is not None
    assert only in run.error and refused in run.error and "No other file" in run.error
    assert _job_of(test_db, run_id, only).last_error == refused


def test_a_run_paused_before_the_model_is_tried_on_another_file_sends_nothing_more(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = _refuses_all_but_short
    embeddings.sent.clear()
    text_of_others = _reindexing._FileCopies._text_of_others

    async def then_pause(self: _reindexing._FileCopies, *args: Any) -> Any:
        samples = await text_of_others(self, *args)
        assert samples
        await _pause(run_id)
        return samples

    monkeypatch.setattr(_reindexing._FileCopies, "_text_of_others", then_pause)
    assert _call(client, worker.run_once) is True
    assert embeddings.sent == []
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", None)
    job = select(VectorStoreJob.status).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[0])
    assert test_db.execute(job).scalar_one() == "queued"


def test_the_samples_respect_the_most_inputs_in_one_call(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = cast(
        VectorStoreReindexing, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=2)
    )
    embeddings.reads[_LARGE] = 120
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert max(len(texts) for model, texts in embeddings.sent if model == _LARGE) == 2
    # The ignored end was still found out.
    assert _store_row(test_db, ready).embedding_text_limit is not None


def test_a_failure_of_a_replaced_user_does_not_pause_the_run_of_the_next(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)

    def replaced(model: str, _texts: list[str]) -> Exception | None:
        if model != _LARGE:
            return None
        test_db.execute(update(VectorStoreReindex).where(VectorStoreReindex.id == run_id).values(user_id=None))
        test_db.commit()
        error = ProviderError("no such model", provider_name="openai")
        error.status_code = 404
        return error

    embeddings.fails = replaced
    assert _call(client, worker.run_once) is True
    assert _run(test_db, run_id).status == "in_progress"


def test_a_file_read_again_keeps_what_was_paid_for_once_its_passages_are_back(
    client: TestClient,
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    clock: Clock,
    test_db: Session,
) -> None:
    worker = _one_at_a_time(client, fake_db, clock)
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    old = fake_db.state.collections[f"otari_{ready}_v1"]
    lost = next(point for point in old.values() if point.metadata["file_id"] == filled[0])
    del old[lost.id]

    def after_one() -> None:
        embeddings.fails = _down

    embeddings.before = after_one
    assert _call(client, worker.run_once) is True
    written = {point.id for point in _points_of(fake_db, ready, 2, filled[0])}
    assert len(written) == 1

    old[lost.id] = lost
    embeddings.before = None
    embeddings.fails = lambda _model, _texts: None
    clock.now += timedelta(minutes=16)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id).values(run_after=clock()))
    test_db.commit()
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert written < {point.id for point in _points_of(fake_db, ready, 2, filled[0])}
    passages = embeddings.passages(_LARGE)
    assert len(passages) == len(set(passages))


def test_a_run_never_takes_the_name_of_a_collection_still_to_be_dropped(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    first = _prepared(client, worker, ready, api_key_obj)
    _work(client, worker)
    dropped = _run(test_db, first).to_collection
    _cancel(client, ready, first, clock)
    # What a downgrade forgets.
    test_db.execute(delete(VectorStoreJob).where(VectorStoreJob.reindex_id == first))
    test_db.execute(delete(VectorStoreReindex).where(VectorStoreReindex.id == first))
    test_db.commit()

    second = _start(client, ready, api_key_obj)
    assert _run(test_db, second).to_collection != dropped
    _drive(client, worker, clock)
    assert _run(test_db, second).status == "completed"
    run_removals(client, fake_db, since=clock(), later=timedelta(hours=2))
    assert dropped not in fake_db.state.collections
    assert _search(client, api_key_header, ready) == (200, set(filled))


def test_agreeing_to_leave_out_one_file_does_not_cover_another(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    def lose(file_id: str) -> None:
        old = fake_db.state.collections[f"otari_{ready}_v1"]
        for point_id in [point.id for point in old.values() if point.metadata["file_id"] == file_id]:
            del old[point_id]
        test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(attached_by=None))
        test_db.commit()

    lose(filled[1])
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    other = _attach(client, api_key_header, ready, content=b"Another harbor note.")
    _work(client, worker)
    lose(other)

    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    assert client.delete(f"{_STORES}/{ready}/files/{filled[1]}", headers=api_key_header).status_code == 200
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "files_failed")
    assert _file(client, api_key_header, ready, other)["status"] == "completed"

    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_model_that_finds_every_text_too_long_is_down_and_no_file_is_blamed(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    embeddings.fails = lambda model, _texts: (
        ContextLengthExceededError("too long", provider_name="openai") if model == _LARGE else None
    )
    _work(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _failed_jobs(test_db, run_id) == 0


def test_a_file_that_paused_a_run_does_not_come_first_when_it_is_resumed(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    for number in range(3):
        _attach(client, api_key_header, ready, content=_long(4 + number))
    _work(client, worker)
    run_id = _prepared(client, worker, ready, api_key_obj)
    # Of jobs due at once, the lowest id is taken first.
    first = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[0])
    test_db.execute(first.values(id=uuid.UUID(int=0)))
    test_db.commit()
    embeddings.fails = _refuses_all_but_short
    _drive(client, worker, clock, rounds=2)
    assert _run(test_db, run_id).reason == "embedding_model"
    # Each of the four bad files can come before the good one once.
    for _ in range(4):
        if _run(test_db, run_id).reason == "embedding_model":
            _resume(client, ready, run_id, api_key_obj, clock)
        _drive(client, worker, clock, rounds=6)
    assert _run(test_db, run_id).reason == "files_failed"
    assert filled[1] in _brought_over(test_db, run_id)


def _brought_over(test_db: Session, run_id: str) -> set[str]:
    done = select(VectorStoreJob.file_id).where(
        VectorStoreJob.reindex_id == run_id, VectorStoreJob.status == "succeeded", VectorStoreJob.file_id.is_not(None)
    )
    return {str(file_id) for file_id in test_db.execute(done).scalars()}


def test_files_already_agreed_to_do_not_stop_a_run_early(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reindexing, "_MANY_FAILURES", 1)
    _attach(client, api_key_header, ready, content=_long(2))
    _work(client, worker)
    run_id = _start(client, ready, api_key_obj)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _LARGE and _SHORT not in texts and not any("river" in text for text in texts)
        else None
    )
    _steer(client, worker)
    _steer(client, worker)
    _only(test_db, filled[1], clock)
    _work(client, worker)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.status == "queued").values(run_after=clock()))
    test_db.commit()
    _drive(client, worker, clock)
    assert _run(test_db, run_id).reason == "files_failed"
    assert _failed_jobs(test_db, run_id) == 2

    third = _attach(client, api_key_header, ready, content=_long(3))
    _attach(client, api_key_header, ready, content=_SHORT.encode())
    _work(client, worker)
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    clock.now += timedelta(seconds=6)
    _steer(client, worker)
    _only(test_db, third, clock)
    _work(client, worker)
    assert _failed_jobs(test_db, run_id) == 3
    clock.now += timedelta(seconds=6)
    _steer(client, worker)
    assert _run(test_db, run_id).status == "in_progress"


def test_a_model_that_answers_with_missing_values_pauses_the_run_within_a_few_calls(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    embeddings.sent.clear()

    def leave_one_out() -> None:
        embeddings.faults = ["null"]

    embeddings.before = leave_one_out
    for _ in range(30):
        _drive(client, worker, clock, rounds=1)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _failed_jobs(test_db, run_id) == 0
    assert len(embeddings.sent) <= 12


def test_a_comparison_that_fails_unexpectedly_pauses_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = _refuses_all_but_short

    def broken(*_args: Any) -> None:
        raise RuntimeError("broken")

    monkeypatch.setattr(_reindexing, "_check_vectors", broken)
    assert _call(client, worker.run_once) is True
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert _job_of(test_db, run_id, filled[0]).status == "queued"


def test_a_file_whose_worker_keeps_dying_in_the_comparison_is_not_compared_without_end(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = _refuses_all_but_short
    embeddings.sent.clear()

    outage = _reindexing._FileCopies._outage

    async def cut_short(self: Any, *args: Any) -> Any:
        await outage(self, *args)
        # Leaves the job running until its lease is up, as a worker that died does.
        raise asyncio.CancelledError

    monkeypatch.setattr(_reindexing._FileCopies, "_outage", cut_short)
    for _ in range(20):
        if _run(test_db, run_id).status == "paused":
            break
        _call(client, worker.run_once)
        clock.now += timedelta(hours=1)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert run.error is not None and "never finished" in run.error
    assert len(embeddings.sent) <= worker._limits.max_attempts + 2


def test_a_comparison_is_held_to_the_job_time_limit(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = _refuses_all_but_short
    compare = _reindexing._FileCopies._leave_out_if_others_pass

    async def with_no_time_left(self: Any, *args: Any) -> None:
        self._limits = replace(self._limits, job_timeout=0.0)
        await compare(self, *args)

    async def forever(*_args: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(_reindexing._FileCopies, "_leave_out_if_others_pass", with_no_time_left)
    monkeypatch.setattr(_reindexing._FileCopies, "_text_of_others", forever)
    assert _call(client, worker.run_once) is True
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    assert run.error is not None and "took too long" in run.error


def test_a_file_that_failed_after_the_pause_is_not_left_out_by_the_resume(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    failed = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[0])
    test_db.execute(failed.values(status="failed", failed_after_pauses=0))
    test_db.commit()
    embeddings.fails = _down
    for _ in range(6):
        _work(client, worker)
        clock.now += timedelta(minutes=16)
    assert _run(test_db, run_id).reason == "embedding_model"
    later = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[1])
    test_db.execute(later.values(status="failed", failed_after_pauses=1))
    test_db.commit()

    embeddings.fails = lambda _model, _texts: None
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    assert (_job_of(test_db, run_id, filled[0]).status, _job_of(test_db, run_id, filled[0]).waived) == ("failed", True)
    assert (_job_of(test_db, run_id, filled[1]).status, _job_of(test_db, run_id, filled[1]).waived) == ("queued", False)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _served(test_db, filled[1]) == {1, 2}


def test_a_resume_that_does_not_skip_ends_what_the_start_allowed(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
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
    run_id = _prepared(client, worker, ready, api_key_obj, skip_failed_files=True)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai") if model == _LARGE and _SHORT in texts else None
    )
    _call(client, lambda: _pause(run_id))
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "files_failed")
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


@pytest.mark.parametrize("late", [False, True])
def test_a_file_that_could_not_even_be_looked_up_is_not_blamed(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    late: bool,
) -> None:
    file_id = filled[0]
    if late:
        file_id = _attach(client, api_key_header, ready, content=b"A late harbor note.")
        _work(client, worker)
        _ends_late(test_db, file_id, completed=False)
    run_id = _prepared(client, worker, ready, api_key_obj)
    if late:
        _drive(client, worker, clock)
        assert _run(test_db, run_id).status == "completed"
        _ends_late(test_db, file_id, completed=True)
        clock.now += timedelta(minutes=2)
        _steer(client, worker)

    async def unreachable(*_args: Any) -> Any:
        raise RuntimeError("connection reset")

    monkeypatch.setattr(VectorStoreChunkRepository, "in_order", unreachable)
    for _ in range(12):
        _work(client, worker)
        clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == (("completed", None) if late else ("paused", "unexpected"))
    assert _failed_jobs(test_db, run_id) == 0
    if late:
        for _ in range(30):
            _work(client, worker)
            clock.now += timedelta(hours=1)
        assert _failed_jobs(test_db, run_id) == 1


def test_a_step_another_worker_took_over_neither_pauses_nor_fails_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.kind == "reindex_store")).scalar_one()
    stale = _reindexing._Step(job.id, 1, 1, ready, run_id)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.id == job.id).values(status="running", attempts=5))
    test_db.commit()
    reason = VectorStoreReindexReason.VECTOR_DATABASE
    _call(client, lambda: worker._halt(stale, reason))
    assert _run(test_db, run_id).status == "in_progress"
    _call(client, lambda: worker._give_up(stale, _reindexing._CannotMove(reason, "gone")))
    assert _run(test_db, run_id).status == "in_progress"
    for act in (worker._advance, worker._move, worker._follow_up):
        with pytest.raises(_ingestion._Lost):
            _call(client, partial(act, stale))


def test_a_file_another_worker_took_over_says_nothing_of_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    job = _job_of(test_db, run_id, filled[0])
    stale = replace(worker._copies._claim_of(job), attempt=1)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.id == job.id).values(status="running", attempts=2))
    test_db.commit()
    copies = worker._copies
    assert _call(client, lambda: copies._pause_for(stale, None, VectorStoreReindexReason.VECTOR_DATABASE)) is None
    assert _call(client, lambda: copies._end(stale)) is False
    _call(client, lambda: copies._hold_back(stale, None, progressed=False))
    run = _run(test_db, run_id)
    assert (run.status, run.wait_until) == ("in_progress", None)


def test_a_copy_a_dead_worker_left_gets_its_turn_among_steady_uploads(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    left = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[0])
    test_db.execute(left.values(status="running", attempts=1, heartbeat_at=clock()))
    test_db.execute(update(VectorStoreReindex).values(closing_since=None))
    test_db.commit()
    other = _new_store(client, api_key_header)
    for _ in range(3):
        _attach(client, api_key_header, other, content=b"Another harbor note.")
    clock.now += worker._limits.lease + timedelta(minutes=9)
    assert _call(client, worker.run_once) is True
    assert _served(test_db, filled[0]) == {1}
    clock.now += timedelta(minutes=2)
    assert _call(client, worker.run_once) is True
    assert _served(test_db, filled[0]) == {1, 2}


@pytest.mark.parametrize("ahead", [timedelta(hours=1), timedelta(hours=-1)])
@pytest.mark.parametrize("failed_first", [True, False])
def test_which_came_first_of_a_failure_and_a_pause_never_depends_on_the_workers_clocks(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    failed_first: bool,
    ahead: timedelta,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    running = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id.in_(filled))
    test_db.execute(running.values(status="running", attempts=1, heartbeat_at=clock()))
    test_db.commit()
    failing, pausing = (worker._copies._claim_of(_job_of(test_db, run_id, file_id)) for file_id in filled)

    def fail() -> None:
        clock.now += ahead
        _call(client, lambda: worker._copies._leave_out(failing, None, "refused"))
        clock.now -= ahead

    if failed_first:
        fail()
    _call(client, lambda: worker._copies._pause_for(pausing, None, VectorStoreReindexReason.EMBEDDING_MODEL))
    if not failed_first:
        fail()
    assert (_run(test_db, run_id).status, _failed_jobs(test_db, run_id)) == ("paused", 1)

    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    left = _job_of(test_db, run_id, filled[0])
    assert (left.status, left.waived) == (("failed", True) if failed_first else ("queued", False))


def test_a_pause_that_lands_while_a_failure_waits_comes_first(
    client: TestClient,
    api_key_obj: dict[str, Any],
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    job = update(VectorStoreJob).where(VectorStoreJob.reindex_id == run_id, VectorStoreJob.file_id == filled[0])
    test_db.execute(job.values(status="running", attempts=1, heartbeat_at=clock()))
    test_db.commit()
    claim = worker._copies._claim_of(_job_of(test_db, run_id, filled[0]))
    by_id_held = VectorStoreRepository.by_id_held

    async def after_the_pause(self: VectorStoreRepository, store_id: str) -> VectorStore | None:
        monkeypatch.setattr(VectorStoreRepository, "by_id_held", by_id_held)
        paused = update(VectorStoreReindex).where(VectorStoreReindex.id == run_id)
        test_db.execute(paused.values(status="paused", reason="embedding_model", pauses=1))
        test_db.commit()
        return await by_id_held(self, store_id)

    monkeypatch.setattr(VectorStoreRepository, "by_id_held", after_the_pause)
    _call(client, lambda: worker._copies._leave_out(claim, None, "refused"))
    _resume(client, ready, run_id, api_key_obj, clock, skip_failed_files=True)
    left = _job_of(test_db, run_id, filled[0])
    assert (left.status, left.waived) == ("queued", False)


@pytest.mark.parametrize("refused", [True, False])
def test_an_upload_the_old_model_refuses_after_the_move_is_tried_with_the_new_one(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    refused: bool,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _work(client, worker)
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    test_db.execute(update(VectorStoreReindex).values(closing_since=None))
    # On its last try.
    spent = worker._limits.max_attempts - 1
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.file_id == late).values(attempts=spent))
    test_db.commit()
    clock.now += timedelta(seconds=6)

    async def move_and_refuse() -> None:
        embeddings.before = None
        assert await worker.steer_once()
        if refused:
            raise InvalidRequestError("content policy", provider_name="openai")

    embeddings.before = move_and_refuse
    assert _call(client, worker.run_once) is True
    assert _run(test_db, run_id).status == "completed"
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == late)).scalar_one()
    assert (job.status, job.attempts - job.uncounted_attempts) == ("queued", 0)
    assert _file(client, api_key_header, ready, late)["status"] == "in_progress"
    _work(client, worker)
    assert _served(test_db, late) == {2}


@pytest.mark.parametrize("left_by_a_dead_worker", [False, True])
def test_an_upload_waiting_when_the_store_moves_gets_all_its_tries_with_the_new_model(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    left_by_a_dead_worker: bool,
) -> None:
    run_id = _prepared(client, worker, ready, api_key_obj)
    _work(client, worker)
    late = _attach(client, api_key_header, ready, content=b"A late harbor note.")
    spent = worker._limits.max_attempts - (0 if left_by_a_dead_worker else 1)
    waiting = {"status": "running", "heartbeat_at": clock()} if left_by_a_dead_worker else {"run_after": clock.now}
    job = update(VectorStoreJob).where(VectorStoreJob.file_id == late)
    test_db.execute(job.values(attempts=spent, **waiting))
    test_db.commit()
    clock.now += timedelta(seconds=6)
    _steer(client, worker)
    assert _run(test_db, run_id).status == "completed"

    clock.now += worker._limits.lease + timedelta(minutes=1)
    embeddings.fails = _down
    assert _call(client, worker.run_once) is True
    test_db.expire_all()
    row = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == late)).scalar_one()
    assert (row.status, row.attempts, row.attempts - row.uncounted_attempts) == ("queued", spent + 1, 1)
    embeddings.fails = lambda _model, _texts: None
    clock.now += timedelta(hours=1)
    _work(client, worker)
    assert _served(test_db, late) == {2}


def test_a_model_that_answers_with_zeros_pauses_the_run(
    client: TestClient,
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = TwoModels.__call__

    async def zeros(self: TwoModels, **kwargs: Any) -> Any:
        response = await answer(self, **kwargs)
        for item in response.data:
            item.embedding = [0.0] * len(item.embedding)
        return response

    run_id = _start(client, ready, api_key_obj)
    with monkeypatch.context() as patched:
        patched.setattr(TwoModels, "__call__", zeros)
        for _ in range(12):
            _steer(client, worker)
            clock.now += timedelta(minutes=16)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "embedding_model")
    _resume(client, ready, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"


def test_a_passage_stored_in_its_smallest_parts_is_cut_again_for_a_model_that_takes_less(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: TwoModels,
    ready: str,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    embeddings.max_chars = 64
    file_id = _attach(client, api_key_header, ready, content=b"abcdefgh " * 100)
    _work(client, worker)
    stored = (_collection(fake_db, ready, 1) or {}).values()
    assert max(len(str(point.metadata.get("chunk_part", ""))) for point in stored) == 4
    embeddings.max_chars = None
    embeddings.fails = lambda model, texts: (
        ContextLengthExceededError("too long", provider_name="openai")
        if model == _LARGE and any(len(text) > 32 and "river" not in text for text in texts)
        else None
    )
    run_id = _start(client, ready, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    moved = (_collection(fake_db, ready, 2) or {}).values()
    assert {point.metadata["file_id"] for point in moved} == {file_id}
    assert max(len(str(point.metadata["chunk_part"])) for point in moved) > 4


def test_the_text_of_a_file_removed_since_it_was_read_is_not_sent(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    embeddings: TwoModels,
    ready: str,
    filled: tuple[str, str],
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _attach(client, api_key_header, ready, content=b"Another harbor note.")
    _work(client, worker)
    run_id = _prepared(client, worker, ready, api_key_obj)
    _only(test_db, filled[0], clock)
    embeddings.fails = lambda model, texts: (
        InvalidRequestError("content policy", provider_name="openai")
        if model == _LARGE and "Paragraph" in " ".join(texts)
        else None
    )
    embeddings.sent.clear()
    text_of_others = _reindexing._FileCopies._text_of_others
    read: list[list[str]] = []

    async def then_remove_the_first(self: _reindexing._FileCopies, *args: Any) -> Any:
        samples = await text_of_others(self, *args)
        read.extend([piece.text for piece in sample.pieces] for sample in samples)
        removed = update(VectorStoreFile).where(VectorStoreFile.file_id == samples[0].file_id)
        test_db.execute(removed.values(removing_at=clock()))
        test_db.commit()
        return samples

    monkeypatch.setattr(_reindexing._FileCopies, "_text_of_others", then_remove_the_first)
    assert _call(client, worker.run_once) is True
    assert len(read) == 2
    assert [texts for _model, texts in embeddings.sent] == [read[1]]
    assert _job_of(test_db, run_id, filled[0]).status == "failed"
