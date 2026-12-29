"""One call that resumes every paused re-index of the stores a key reaches."""

# ruff: noqa: F811

import asyncio
import concurrent.futures
import itertools
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.api.routes import _passthrough, _vector_store_reindex
from gateway.api.routes._vector_store_reindex import PassthroughReindexPayments
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreReindex
from gateway.rate_limit import UserRateLimiter
from gateway.repositories.vector_stores import VectorStoreRepositories, VectorStoreRepository
from gateway.services.budgets import refund_reservation
from gateway.services.pricing_service import resolve_model_pricing
from gateway.services.vector_stores import _workspace_reindexes
from gateway.services.vector_stores._reindexes import resume_reindex
from gateway.types.key_scope import KeyScope

from .conftest import ALL_KEY_SCOPES
from .test_vector_store_ingestion import (
    _secret_key,  # noqa: F401
    ready,  # noqa: F401
    workspace_id,  # noqa: F401
)
from .test_vector_store_reindex_routes import _budget, _new_key, _pause
from .test_vector_store_reindexing import _LARGE, _SMALL, embeddings  # noqa: F401
from .test_vector_store_search import fake_db  # noqa: F401
from .test_vector_store_workspace_reindex import (
    _ALL,
    _add,
    _add_file,
    _cancelled_while_giving_back,
    _cancelled_while_refused,
    _counts,
    _embedded,
    _estimate,
    _noted_lock_waits,
    _post,
    _refund_that_fails,
)

_ADA = "openai:text-embedding-ada-002"


def _resume(client: TestClient, headers: dict[str, str], *, expected: int = 200, **options: bool) -> dict[str, Any]:
    response = client.post(f"{_ALL}/resume", json=options or None, headers=headers)
    assert response.status_code == expected, response.text
    answer: dict[str, Any] = response.json()
    return answer


def _paused(
    test_db: Session,
    ready: str,
    *,
    model: str = _LARGE,
    text_bytes: int | None = None,
    status: str = "paused",
    prepared: bool = True,
    name: str | None = None,
    **store: Any,
) -> str:
    """The run of another store beside ``ready``, with one file of that size still to bring over."""
    store_id = _add(test_db, ready, text_bytes=text_bytes, **store)
    row = test_db.get(VectorStore, store_id)
    assert row is not None
    run_id = f"vsri_{uuid.uuid4().hex}"
    test_db.add(
        VectorStoreReindex(
            id=run_id,
            vector_store_id=store_id,
            workspace_id=row.workspace_id,
            status=status,
            reason="budget" if status == "paused" else None,
            pauses=1,
            from_index_version=1,
            from_collection=row.collection_name,
            from_embedding_model=_SMALL,
            to_index_version=2,
            to_collection=f"otari_{store_id}_v2",
            to_embedding_model=name or model,
            to_embedding_target=model if prepared else None,
        )
    )
    test_db.commit()
    return run_id


def _still_paused(test_db: Session) -> set[str]:
    test_db.expire_all()
    return set(test_db.execute(select(VectorStoreReindex.id).where(VectorStoreReindex.status == "paused")).scalars())


def _priced(client: TestClient, master: dict[str, str], *models: str) -> None:
    for model in models:
        body = {"model_key": model, "input_price_per_million": 1_000_000, "output_price_per_million": 0.0}
        assert client.post(f"{API_ROOT}/pricing", json=body, headers=master).status_code == 200


def _outcomes(answer: dict[str, Any]) -> dict[str, str | None]:
    return {entry["reindex_id"]: (entry["refusal"] or {"code": None})["code"] for entry in answer["data"]}


def _counted(answer: dict[str, Any]) -> tuple[int, int, int]:
    return answer["resumed"], answer["refused"], answer["left"]


def test_one_call_resumes_every_paused_run_and_repeating_it_changes_nothing(
    client: TestClient, api_key_header: dict[str, str], api_key_obj: dict[str, Any], ready: str, test_db: Session
) -> None:
    runs = {_paused(test_db, ready, text_bytes=100), _paused(test_db, ready, model=_ADA, visibility="workspace")}
    unprepared = _paused(test_db, ready, prepared=False)
    others = {status: _paused(test_db, ready, status=status) for status in ("queued", "cancelled", "failed")}

    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)) == ((3, 0, 0), dict.fromkeys(runs | {unprepared}))
    test_db.expire_all()
    for run in test_db.query(VectorStoreReindex).filter(VectorStoreReindex.id.in_(runs)):
        assert (run.status, run.reason, run.api_key_id) == ("in_progress", None, api_key_obj["id"])
        store_id = next(entry["vector_store_id"] for entry in answer["data"] if entry["reindex_id"] == run.id)
        assert store_id == run.vector_store_id
    first = test_db.get(VectorStoreReindex, unprepared)
    assert first is not None and first.status == "queued"
    for status, run_id in others.items():
        left_alone = test_db.get(VectorStoreReindex, run_id)
        assert left_alone is not None and (left_alone.status, left_alone.api_key_id) == (status, None)

    again = _resume(client, api_key_header)
    assert (_counted(again), again["data"]) == ((0, 0, 0), [])


def test_a_set_the_budget_does_not_cover_is_refused_whole_whatever_the_models(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    _priced(client, master_key_header, _LARGE, _ADA)
    runs = {_paused(test_db, ready, text_bytes=2400), _paused(test_db, ready, model=_ADA, text_bytes=1600)}
    # Either model fits alone.
    for limits in ({"limit": 999}, {"token_limit": 999}):
        _budget(client, master_key_header, test_db, **limits)
        refused = client.post(f"{_ALL}/resume", headers=api_key_header)
        assert (refused.status_code, refused.headers["Otari-Error-Code"]) == (403, "budget_exceeded")
        assert _still_paused(test_db) == runs

    _budget(client, master_key_header, test_db, 1000, token_limit=1000)
    assert _counted(_resume(client, api_key_header)) == (2, 0, 0)
    test_db.expire_all()
    held = test_db.query(User).filter(
        (User.reserved != 0) | (User.reserved_tokens != 0) | (User.reserved_requests != 0)
    )
    assert held.count() == 0


def test_the_whole_set_counts_as_one_request(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    for model in (_LARGE, _ADA, _SMALL):
        _paused(test_db, ready, model=model, text_bytes=100)
    used = sum(user.current_requests for user in test_db.query(User))
    _budget(client, master_key_header, test_db, request_limit=used)
    _resume(client, api_key_header, expected=403)
    _budget(client, master_key_header, test_db, request_limit=used + 1)
    assert _resume(client, api_key_header)["resumed"] == 3


def test_a_run_with_nothing_left_to_embed_needs_no_budget(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    _priced(client, master_key_header, _LARGE)
    _budget(client, master_key_header, test_db, 0)
    done = _paused(test_db, ready)
    unprepared = _paused(test_db, ready, prepared=False)
    _resume(client, api_key_header, expected=403)
    test_db.execute(
        update(VectorStoreReindex).where(VectorStoreReindex.id == unprepared).values(to_embedding_target=_LARGE)
    )
    test_db.commit()
    assert _outcomes(_resume(client, api_key_header)) == {done: None, unprepared: None}


@pytest.mark.parametrize(
    ("options", "queued", "text_bytes"),
    [
        ({}, {"failed"}, 400),
        ({"skip_failed_files": True}, set(), 0),
        ({"retry_skipped_files": True}, {"failed", "skipped"}, 1000),
        ({"skip_failed_files": True, "retry_skipped_files": True}, {"skipped"}, 600),
    ],
)
def test_the_options_apply_to_every_run_and_only_what_is_tried_again_is_paid_for(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    options: dict[str, bool],
    queued: set[str],
    text_bytes: int,
) -> None:
    runs = [_paused(test_db, ready) for _ in range(2)]
    for run_id in runs:
        run = test_db.get(VectorStoreReindex, run_id)
        assert run is not None
        for name, size, waived in (("failed", 400, False), ("skipped", 600, True)):
            generation = uuid.uuid4()
            test_db.add(
                VectorStoreFile(
                    vector_store_id=run.vector_store_id,
                    file_id=name,
                    status="completed",
                    chunking_strategy={"type": "auto"},
                    chunk_count=1,
                    usage_bytes=size,
                    published_generation=generation,
                )
            )
            test_db.flush()
            test_db.add(
                VectorStoreJob(
                    generation=uuid.uuid4(),
                    vector_store_id=run.vector_store_id,
                    workspace_id=run.workspace_id,
                    file_id=name,
                    kind="reindex_file",
                    status="failed",
                    reindex_id=run_id,
                    waived=waived,
                    failed_after_pauses=0,
                )
            )
    test_db.commit()
    needed = 2 * text_bytes // 4
    if needed:
        _budget(client, master_key_header, test_db, token_limit=needed - 1)
        _resume(client, api_key_header, expected=403, **options)
    _budget(client, master_key_header, test_db, token_limit=needed)
    assert _resume(client, api_key_header, **options)["resumed"] == 2
    test_db.expire_all()
    for run_id in runs:
        jobs = test_db.query(VectorStoreJob).filter_by(reindex_id=run_id, kind="reindex_file")
        assert {job.file_id for job in jobs if job.status == "queued"} == queued


def test_a_model_the_key_may_not_use_holds_back_its_own_runs_only(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    shared = {"visibility": "workspace", "text_bytes": 400}
    runs = {model: _paused(test_db, ready, model=model, **shared) for model in (_LARGE, _ADA, _SMALL)}  # type: ignore[arg-type]
    finished = _paused(test_db, ready, model="openai:text-embedding-4", visibility="workspace")
    _budget(client, master_key_header, test_db, token_limit=100)
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_LARGE])
    answer = _resume(client, headers)
    assert _counted(answer) == (1, 3, 0)
    assert _outcomes(answer) == {
        runs[_LARGE]: None,
        **dict.fromkeys((runs[_ADA], runs[_SMALL], finished), "model_not_allowed"),
    }
    assert answer["data"][-1]["reindex_id"] == runs[_LARGE]
    assert all(entry["refusal"]["message"] for entry in answer["data"][:-1])
    assert _still_paused(test_db) == {runs[_ADA], runs[_SMALL], finished}
    # What this key could not resume is there for one that can.
    again = _resume(client, headers)
    assert (_counted(again), len(again["data"])) == ((0, 3, 0), 3)


def test_a_model_with_no_price_where_one_is_required_holds_back_its_own_runs_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cast(Any, client.app).state.config, "require_pricing", True)
    _priced(client, master_key_header, _LARGE)
    kept = _paused(test_db, ready, text_bytes=400)
    unpriced = _paused(test_db, ready, model=_ADA, text_bytes=400)
    _budget(client, master_key_header, test_db, token_limit=100)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)) == ((1, 1, 0), {kept: None, unpriced: "pricing_required"})


def test_a_model_that_no_longer_resolves_holds_back_its_own_runs_only(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    gone = _paused(test_db, ready, model="nowhere:some-model", text_bytes=400)
    kept = _paused(test_db, ready, text_bytes=400)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)[kept]) == ((1, 1, 0), None)
    assert _still_paused(test_db) == {gone}


def test_a_run_is_resumed_on_the_model_its_index_is_made_with(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    shared: dict[str, Any] = {"visibility": "workspace", "text_bytes": 400}
    renamed = _paused(test_db, ready, name="nowhere:some-model", **shared)
    moved = _paused(test_db, ready, name=_LARGE, model=_ADA, **shared)
    unprepared = _paused(test_db, ready, prepared=False, **shared)
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_LARGE])
    answer = _resume(client, headers)
    assert _outcomes(answer) == {renamed: None, unprepared: None, moved: "model_not_allowed"}


def test_private_stores_of_somebody_else_and_stores_being_deleted_are_left_out(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    ready: str,
    test_db: Session,
) -> None:
    _budget(client, master_key_header, test_db, token_limit=100)
    private = _paused(test_db, ready, text_bytes=100_000)
    shared = _paused(test_db, ready, text_bytes=400, visibility="workspace")
    own = _paused(test_db, ready, created_by=test_user["user_id"])
    _key_id, headers = _new_key(client, master_key_header, user_id=test_user["user_id"])
    answer = _resume(client, headers)
    assert (_counted(answer), _outcomes(answer)) == ((2, 0, 0), {shared: None, own: None})
    assert _still_paused(test_db) == {private}

    run = test_db.get(VectorStoreReindex, private)
    assert run is not None
    store = test_db.get(VectorStore, run.vector_store_id)
    assert store is not None
    store.removing_at = store.created_at
    test_db.commit()
    assert _counted(_resume(client, api_key_header)) == (0, 0, 0)


def test_a_key_of_another_workspace_resumes_nothing(
    client: TestClient, api_key_header: dict[str, str], api_key_obj: dict[str, Any], ready: str, test_db: Session
) -> None:
    runs = {_paused(test_db, ready), _paused(test_db, ready, visibility="workspace")}
    store = test_db.get(VectorStore, ready)
    assert store is not None
    home = test_db.get(Workspace, store.workspace_id)
    assert home is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=home.organization_id)
    test_db.add(elsewhere)
    test_db.commit()
    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(workspace_id=elsewhere.id))
    test_db.commit()
    answer = _resume(client, api_key_header)
    assert (_counted(answer), answer["data"]) == ((0, 0, 0), [])
    assert _still_paused(test_db) == runs


def test_a_run_the_database_refuses_stays_paused_and_the_next_call_resumes_it(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = sorted(_paused(test_db, ready) for _ in range(4))
    broken = [runs[1]]

    async def refused(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        resumed = await resume_reindex(repos, run, **options)
        if run.id in broken:
            raise OperationalError("update", {}, Exception("the database refused this one"))
        return resumed

    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", refused)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)[runs[1]]) == ((3, 1, 0), "server_error")
    assert "refused this one" not in str(answer)
    assert _still_paused(test_db) == {runs[1]}
    broken.clear()
    assert _outcomes(_resume(client, api_key_header)) == {runs[1]: None}


def test_what_changes_during_the_call_is_neither_resumed_unchecked_nor_miscounted(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = sorted(_paused(test_db, ready) for _ in range(2))
    late: list[str] = []

    async def meanwhile(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        if not late:
            test_db.execute(
                update(VectorStoreReindex).where(VectorStoreReindex.id == runs[1]).values(status="cancelled")
            )
            late.extend(_paused(test_db, ready, text_bytes=100) for _ in range(3))
        return await resume_reindex(repos, run, **options)

    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", meanwhile)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)) == ((1, 0, 3), {runs[0]: None})
    assert _still_paused(test_db) == set(late)
    assert _counted(_resume(client, api_key_header)) == (3, 0, 0)


def test_a_store_held_by_another_change_is_left_for_the_next_call(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, free = _paused(test_db, ready), _paused(test_db, ready)
    monkeypatch.setattr(_workspace_reindexes, "_LOCK_WAIT_MS", 100)
    test_db.execute(select(VectorStoreReindex.id).where(VectorStoreReindex.id == held).with_for_update())
    answer = _resume(client, api_key_header)
    test_db.rollback()
    assert (_counted(answer), _outcomes(answer)) == ((1, 0, 1), {free: None, held: "store_busy"})
    assert _outcomes(_resume(client, api_key_header)) == {held: None}


def test_many_busy_stores_do_not_use_up_the_call(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    *busy, free = sorted(_paused(test_db, ready) for _ in range(6))
    waits = _noted_lock_waits(monkeypatch)
    test_db.execute(select(VectorStoreReindex.id).where(VectorStoreReindex.id.in_(busy)).with_for_update())
    answer = _resume(client, api_key_header)
    test_db.rollback()
    assert (_counted(answer), _outcomes(answer)[free]) == ((1, 0, 5), None)
    assert waits == [100, 100, 100, 50, 50, 50]


@pytest.mark.parametrize("change", ["grew", "prepared"])
def test_a_run_that_takes_more_than_was_checked_is_asked_about_again(
    client: TestClient,
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    first, second = sorted(_paused(test_db, ready, prepared=False, text_bytes=40) for _ in range(2))
    row = test_db.get(VectorStoreReindex, second)
    assert row is not None
    store_id = row.vector_store_id
    test_db.rollback()
    asked: list[tuple[str, dict[str, int | None]]] = []
    ask = PassthroughReindexPayments.admit_again

    async def noted(self: PassthroughReindexPayments, model: str, texts: dict[str, int | None]) -> Any:
        asked.append((model, dict(texts)))
        return await ask(self, model, texts)

    async def meanwhile(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        if run.id == first and change == "grew":
            _add_file(test_db, store_id, text_bytes=50)
        elif run.id == first:
            test_db.execute(
                update(VectorStoreReindex).where(VectorStoreReindex.id == second).values(to_embedding_target=_ADA)
            )
            test_db.commit()
        return await resume_reindex(repos, run, **options)

    monkeypatch.setattr(PassthroughReindexPayments, "admit_again", noted)
    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", meanwhile)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _outcomes(answer)) == ((2, 0, 0), {first: None, second: None})
    assert asked == [(_LARGE, {_LARGE: 130}) if change == "grew" else (_ADA, {_LARGE: 40, _ADA: 40})]


def test_a_run_that_keeps_growing_is_resumed_after_three_checks(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _paused(test_db, ready, text_bytes=40)
    row = test_db.get(VectorStoreReindex, run_id)
    assert row is not None
    store_id = row.vector_store_id
    test_db.rollback()
    asked: list[int] = []
    for name in ("admit_all", "admit_again"):
        ask = getattr(PassthroughReindexPayments, name)

        async def overtaken(self: Any, *args: Any, ask: Any = ask) -> Any:
            asked.append(args[-1][_LARGE])
            answer = await ask(self, *args)
            _add_file(test_db, store_id, text_bytes=50)
            return answer

        monkeypatch.setattr(PassthroughReindexPayments, name, overtaken)
    assert _counted(_resume(client, api_key_header)) == (1, 0, 0)
    assert asked == [40, 90, 140]


def test_a_run_whose_new_model_the_key_cannot_use_is_refused_for_that(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sorted(_paused(test_db, ready, prepared=False, visibility="workspace") for _ in range(2))
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_LARGE])

    async def meanwhile(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        test_db.execute(
            update(VectorStoreReindex).where(VectorStoreReindex.id == second).values(to_embedding_target=_ADA)
        )
        test_db.commit()
        return await resume_reindex(repos, run, **options)

    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", meanwhile)
    answer = _resume(client, headers)
    # Refused for good by the next call, which asks about them all anew.
    assert (_counted(answer), _outcomes(answer)) == ((1, 0, 1), {first: None, second: "model_not_allowed"})
    answer = _resume(client, headers)
    assert (_counted(answer), _outcomes(answer)) == ((0, 1, 0), {second: "model_not_allowed"})


def test_a_resume_that_asks_about_many_models_counts_one_request_against_the_rate_limit(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first one asked about is refused, which counts as much as one that is not.
    models = sorted((_ADA, _LARGE, _SMALL))
    runs = {model: _paused(test_db, ready, model=model, text_bytes=40, visibility="workspace") for model in models}
    row = test_db.get(VectorStoreReindex, runs[models[1]])
    assert row is not None
    store_id = row.vector_store_id
    test_db.rollback()
    _key_id, headers = _new_key(client, master_key_header, allowed_models=models[1:])
    ask, ask_again = PassthroughReindexPayments.admit_all, PassthroughReindexPayments.admit_again
    again: list[str] = []

    async def overtaken(self: PassthroughReindexPayments, texts: Any) -> Any:
        answer = await ask(self, texts)
        _add_file(test_db, store_id, text_bytes=50)
        return answer

    async def noted(self: PassthroughReindexPayments, model: str, texts: Any) -> Any:
        again.append(model)
        return await ask_again(self, model, texts)

    monkeypatch.setattr(PassthroughReindexPayments, "admit_all", overtaken)
    monkeypatch.setattr(PassthroughReindexPayments, "admit_again", noted)
    monkeypatch.setattr(cast(Any, client.app).state, "rate_limiter", UserRateLimiter(InMemoryRateLimitStore(), 1))
    answer = _resume(client, headers)
    assert (_counted(answer), again) == ((2, 1, 0), [models[1]])
    # The refused one is still paused, so this asks again.
    _resume(client, headers, expected=429)


def _grows_before_its_turn(
    monkeypatch: pytest.MonkeyPatch, test_db: Session, run_id: str, *, text_bytes: int, embedded: str | None = None
) -> None:
    """That run's store gains a file once the other was resumed, and the other's work may be done by then."""
    stores = {run.id: run.vector_store_id for run in test_db.query(VectorStoreReindex)}
    test_db.rollback()
    steps: list[int] = []
    wait = VectorStoreRepository.limit_lock_waits

    async def meanwhile(self: VectorStoreRepository, milliseconds: int) -> None:
        steps.append(milliseconds)
        if len(steps) == 2:
            _add_file(test_db, stores[run_id], text_bytes=text_bytes)
            if embedded is not None:
                _embedded(test_db, stores[embedded], cost=600)
        await wait(self, milliseconds)

    monkeypatch.setattr(VectorStoreRepository, "limit_lock_waits", meanwhile)


@pytest.mark.parametrize(("embedded", "limit", "fits"), [(True, 1000, True), (False, 1000, True), (False, 905, False)])
def test_a_second_check_asks_for_what_the_runs_resumed_still_have_to_embed(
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
    _priced(client, master_key_header, _LARGE)
    _budget(client, master_key_header, test_db, limit)
    first, second = sorted(_paused(test_db, ready) for _ in range(2))
    for run_id, tokens in ((first, 600), (second, 300)):
        row = test_db.get(VectorStoreReindex, run_id)
        assert row is not None
        _add_file(test_db, row.vector_store_id, text_bytes=tokens * 4)
    _grows_before_its_turn(monkeypatch, test_db, second, text_bytes=40, embedded=first if embedded else None)
    answer = _resume(client, api_key_header)
    # One refused at a second check is left: the next call asks anew.
    assert _counted(answer) == ((2, 0, 0) if fits else (1, 0, 1))
    assert _outcomes(answer)[second] == (None if fits else "budget_exceeded")


def test_a_call_cancelled_while_a_passing_check_gives_its_hold_back_resumes_no_more_runs(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _first, second, third = sorted(_paused(test_db, ready, text_bytes=400) for _ in range(3))
    _budget(client, master_key_header, test_db, token_limit=100_000)
    _grows_before_its_turn(monkeypatch, test_db, second, text_bytes=40)
    given_back = _cancelled_while_giving_back(monkeypatch)
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _resume(client, api_key_header)
    assert len(given_back) == 1
    assert _still_paused(test_db) == {second, third}


def test_a_call_cancelled_while_a_refused_check_is_rolled_back_ends_cancelled(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second model is refused while the first one holds."""
    runs = {_paused(test_db, ready, model=model, text_bytes=400) for model in (_LARGE, _ADA)}
    _budget(client, master_key_header, test_db, token_limit=150)
    hold_all, abandon = PassthroughReindexPayments._hold_all, UnitOfWork.abandon
    request: asyncio.Task[Any] | None = None
    abandoned = 0

    async def holding(self: Any, *args: Any, **options: Any) -> None:
        nonlocal request
        request = asyncio.current_task()
        await hold_all(self, *args, **options)

    async def cancelled(self: UnitOfWork) -> None:
        nonlocal abandoned
        if request is not None and not abandoned:
            abandoned += 1
            request.cancel()
            await asyncio.sleep(0)
        await abandon(self)

    monkeypatch.setattr(PassthroughReindexPayments, "_hold_all", holding)
    monkeypatch.setattr(UnitOfWork, "abandon", cancelled)
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        client.post(f"{_ALL}/resume", headers=api_key_header)
    assert abandoned == 1
    assert _still_paused(test_db) == runs
    assert sum(user.reserved_tokens for user in test_db.query(User)) == 0


def test_a_call_cancelled_while_a_second_check_is_refused_resumes_no_more_runs(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _priced(client, master_key_header, _LARGE)
    first, second, third = sorted(_paused(test_db, ready, text_bytes=400) for _ in range(3))
    _budget(client, master_key_header, test_db, 305)
    _grows_before_its_turn(monkeypatch, test_db, second, text_bytes=40)
    _cancelled_while_refused(monkeypatch)
    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _resume(client, api_key_header)
    assert _still_paused(test_db) == {second, third}


def test_a_second_check_whose_hold_stays_leaves_its_run_for_the_next_call(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = sorted(_paused(test_db, ready, text_bytes=400) for _ in range(2))
    _budget(client, master_key_header, test_db, token_limit=100_000)
    _grows_before_its_turn(monkeypatch, test_db, second, text_bytes=40)
    holds = _refund_that_fails(monkeypatch, nth=2)
    answer = _resume(client, api_key_header)
    assert len(holds) == 2
    assert (_counted(answer), _outcomes(answer)) == ((1, 0, 1), {first: None, second: "check_unavailable"})
    assert _counted(_resume(client, api_key_header)) == (1, 0, 0)


def test_a_run_paused_again_during_the_call_is_left_and_not_refused(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second, failing = sorted(_paused(test_db, ready) for _ in range(3))

    async def meanwhile(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        if run.id == second:
            _pause(test_db, first)
        if run.id == failing:
            raise OperationalError("UPDATE", {}, Exception("refused this one"))
        return await resume_reindex(repos, run, **options)

    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", meanwhile)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _still_paused(test_db)) == ((2, 1, 1), {first, failing})
    assert _outcomes(answer) == {failing: "server_error", first: None, second: None}
    assert len(answer["data"]) == 3


def test_the_answer_lists_those_refused_before_those_resumed(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = {_paused(test_db, ready, model=_ADA, visibility="workspace") for _ in range(2)}
    for _ in range(3):
        _paused(test_db, ready, visibility="workspace")
    _key_id, headers = _new_key(client, master_key_header, allowed_models=[_LARGE])
    monkeypatch.setattr(_workspace_reindexes, "_ANSWERED_AT_MOST", 2)
    answer = _resume(client, headers)
    assert (_counted(answer), _outcomes(answer)) == ((3, 2, 0), dict.fromkeys(refused, "model_not_allowed"))


def test_runs_that_fail_do_not_keep_the_others_from_their_turn(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    *failing, last = sorted(_paused(test_db, ready) for _ in range(4))

    async def refused(repos: VectorStoreRepositories, run: VectorStoreReindex, **options: Any) -> VectorStoreReindex:
        if run.id in failing:
            raise OperationalError("UPDATE", {}, Exception("refused this one"))
        return await resume_reindex(repos, run, **options)

    monkeypatch.setattr(_workspace_reindexes, "resume_reindex", refused)
    monkeypatch.setattr(_workspace_reindexes, "_RESUMED_AT_ONCE", 2)
    answer = _resume(client, api_key_header)
    assert (_counted(answer), _still_paused(test_db)) == ((1, 3, 0), set(failing))
    assert _outcomes(answer) == {last: None, **dict.fromkeys(failing, "server_error")}


@pytest.mark.parametrize("name", ["deleted", _SMALL], ids=["deleted", "repointed"])
def test_a_move_is_followed_to_its_end_though_its_name_no_longer_reaches_its_model(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    name: str,
) -> None:
    test_db.execute(
        update(VectorStore).where(VectorStore.id == ready).values(embedding_model=name, embedding_target=_LARGE)
    )
    run_id = _paused(test_db, ready, name=name)
    other = _paused(test_db, ready, name=name, model=_ADA)
    unprepared = _paused(test_db, ready, name=name, prepared=False)
    # One of the models these indexes are made with is not this key's.
    _key_id, headers = _new_key(
        client, master_key_header, user_id=_user_of(test_db, ready), allowed_models=[_LARGE, _SMALL]
    )
    for ended in (None, run_id, other, unprepared):
        if ended is not None:
            row = test_db.get(VectorStoreReindex, ended)
            assert row is not None
            store_id, target = row.vector_store_id, row.to_embedding_target
            row.status = "completed"
            test_db.execute(
                update(VectorStore)
                .where(VectorStore.id == store_id)
                .values(embedding_model=name, embedding_target=target)
            )
            test_db.commit()
        counts = [_estimate(client, key, embedding_model=name)["store_counts"] for key in (api_key_header, headers)]
        assert counts[0] == counts[1]
        assert _post(client, api_key_header, embedding_model=name)["store_counts"] == counts[0]
    assert counts[0] == _counts(on_model=4)


def _user_of(test_db: Session, store_id: str) -> str:
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.created_by is not None
    return str(store.created_by)


def test_stores_already_moving_are_judged_by_the_model_their_indexes_are_made_with(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    name = "a-name-that-reaches-nothing-now"
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(embedding_model=name))
    _paused(test_db, ready, name=name, visibility="workspace")
    _new_key(client, master_key_header, allowed_models=[_SMALL])
    access = {"active_keys": 2, "keys_without_model": 1}
    for answer in (
        _estimate(client, api_key_header, embedding_model=name),
        _post(client, api_key_header, embedding_model=name),
    ):
        assert (answer["store_counts"], answer["search_access"]) == (_counts(moving=1, on_model=1), access)
    # One still to move would have to be started by that name.
    _add(test_db, ready)
    _post(client, api_key_header, embedding_model=name, expected=400)


def test_a_hold_that_cannot_be_given_back_does_not_keep_the_others(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = (_LARGE, _ADA, _SMALL)
    runs = {_paused(test_db, ready, model=model, text_bytes=400) for model in models}
    _budget(client, master_key_header, test_db, token_limit=300)
    failed: list[int] = []

    async def broken(db: AsyncSession, handle: Any) -> None:
        if handle.token_estimate and not failed:
            failed.append(handle.token_estimate)
            await db.execute(text("SELECT 1 / 0"))
        await refund_reservation(db, handle)

    monkeypatch.setattr(_passthrough, "refund_reservation", broken)
    _resume(client, api_key_header, expected=503)
    assert (failed, _still_paused(test_db)) == ([100], runs)
    assert sum(user.reserved_tokens for user in test_db.query(User)) == 100


def test_a_refusal_after_a_failed_give_back_does_not_keep_the_other_holds(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for model in (_LARGE, _ADA, _SMALL):
        _paused(test_db, ready, model=model, text_bytes=400)
    # Two fit, and the third is refused.
    _budget(client, master_key_header, test_db, token_limit=250)
    failed: list[int] = []

    async def broken(db: AsyncSession, handle: Any) -> None:
        if handle.token_estimate and not failed:
            failed.append(handle.token_estimate)
            await db.execute(text("SELECT 1 / 0"))
        await refund_reservation(db, handle)

    monkeypatch.setattr(_passthrough, "refund_reservation", broken)
    _resume(client, api_key_header, expected=403)
    assert failed == [100]
    assert sum(user.reserved_tokens for user in test_db.query(User)) == 100


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_check_that_breaks_off_gives_back_what_the_others_hold(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    cancelled: bool,
) -> None:
    models = (_LARGE, _ADA, _SMALL)
    runs = {_paused(test_db, ready, model=model, text_bytes=400) for model in models}
    _budget(client, master_key_header, test_db, token_limit=300)
    held_before: list[int] = []
    price = resolve_model_pricing

    async def broken(db: AsyncSession, *args: Any, **options: Any) -> Any:
        held = int((await db.execute(text("SELECT coalesce(sum(reserved_tokens), 0) FROM users"))).scalar_one())
        if held == 200:
            held_before.append(held)
            try:
                await db.execute(text("SELECT 1 / 0"))
            except DBAPIError:
                if not cancelled:
                    raise
                raise asyncio.CancelledError from None
        return await price(db, *args, **options)

    monkeypatch.setattr(_passthrough, "resolve_model_pricing", broken)
    failure = (asyncio.CancelledError, concurrent.futures.CancelledError) if cancelled else DBAPIError
    with pytest.raises(failure):
        client.post(f"{_ALL}/resume", headers=api_key_header)
    assert held_before == [200]
    assert _still_paused(test_db) == runs
    for user in test_db.query(User):
        assert (float(user.reserved), user.reserved_tokens, user.reserved_requests) == (0, 0, 0)
    # No provider was called, so none failed.
    assert test_db.query(UsageLog).filter(UsageLog.status == "error").count() == 0


def test_a_provider_that_cannot_be_used_is_not_called_a_bad_request(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, down = _paused(test_db, ready), _paused(test_db, ready, model=_ADA)

    def refuse(model: str, _resolved: Any) -> HTTPException | None:
        return HTTPException(502, "No upstream provider is available") if model == _ADA else None

    monkeypatch.setattr(_vector_store_reindex, "refuse_non_embedding", refuse)
    assert _outcomes(_resume(client, api_key_header)) == {kept: None, down: "provider_error"}


def test_a_call_that_runs_out_of_time_says_how_many_are_left_and_the_next_carries_on(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(5):
        _paused(test_db, ready)
    ticks = itertools.count(step=8.0)
    monkeypatch.setattr(_workspace_reindexes, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    assert [_counted(_resume(client, api_key_header)) for _ in range(2)] == [(3, 0, 2), (2, 0, 0)]


def test_hundreds_of_stores_resume_in_one_call_up_to_a_limit(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = {_paused(test_db, ready, text_bytes=40) for _ in range(230)}
    monkeypatch.setattr(_workspace_reindexes, "_RESUMED_AT_ONCE", 200)
    first = _resume(client, api_key_header)
    second = _resume(client, api_key_header)
    assert (_counted(first), _counted(second)) == ((200, 0, 30), (30, 0, 0))
    assert set(_outcomes(first)) | set(_outcomes(second)) == runs
    assert _still_paused(test_db) == set()


@pytest.mark.parametrize("missing", [KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN])
def test_resuming_needs_the_scopes_of_a_start(
    client: TestClient, master_key_header: dict[str, str], ready: str, test_db: Session, missing: KeyScope
) -> None:
    run_id = _paused(test_db, ready, visibility="workspace")
    scopes = [scope for scope in ALL_KEY_SCOPES if scope != missing]
    _key_id, headers = _new_key(client, master_key_header, scopes=scopes)
    _resume(client, headers, expected=403)
    assert _still_paused(test_db) == {run_id}
