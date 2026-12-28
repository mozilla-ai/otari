"""The ``otari_file_search`` tool with the real vector store search behind it.

The tenant's database is the search tests' fake, the embedding call and the
model are scripted, and everything between is real: admission, the search
service, the query's embedding through the embeddings scaffold (its budget,
allowlist and usage row), and the check of each hit against Otari's jobs.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from any_vector import In, ProviderError
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.core.database import create_session
from gateway.models.api_keys import APIKey
from gateway.models.budgets import RESERVATION_ACTIVE, BudgetReservation
from gateway.models.traces import TraceSpan
from gateway.models.usage import FILE_SEARCH_EMBEDDING_ENDPOINT, UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import VectorStore
from gateway.services.budgets import reserve_budget
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import VectorStoreSearch, VectorStoreService

from .conftest import ALL_KEY_SCOPES, MODEL_NAME
from .test_file_search_tool import (
    _call,
    _completed,
    _events,
    _outputs,
    _response,
    _scripted,
    _sse_payloads,
    _streamed_call,
)
from .test_vector_store_search import (
    Chunk,
    Embeddings,
    SearchFakeDatabase,
    SearchFakeDatabases,
    _add_file,
    _connect,
    _key,
)


def _usage_rows(test_db: Session) -> list[UsageLog]:
    """The rows of the embeddings the tool made."""
    test_db.expire_all()
    return list(test_db.execute(select(UsageLog).where(UsageLog.endpoint == FILE_SEARCH_EMBEDDING_ENDPOINT)).scalars())


_STORES = f"{API_ROOT}/vector_stores"
_DIMENSION = 4
_QUERY = "how long is parental leave"
_SENTENCE = "Parental leave is sixteen weeks."


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture
def fake_db(client: TestClient, tmp_path: Path) -> Iterator[SearchFakeDatabases]:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    databases = SearchFakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


@pytest.fixture
def embeddings() -> Iterator[Embeddings]:
    fake = Embeddings()
    with patch("gateway.api.routes.embeddings.aembedding", new=fake):
        yield fake


@pytest.fixture
def workspace_id(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


def _new_store(client: TestClient, headers: dict[str, str], name: str) -> str:
    created = client.post(_STORES, json={"name": name}, headers=headers)
    assert created.status_code == 200, created.text
    store_id: str = created.json()["id"]
    return store_id


@pytest.fixture
def store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: SearchFakeDatabases,
) -> str:
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    return _new_store(client, api_key_header, "handbook")


def _body(*store_ids: str, **extra: Any) -> dict[str, Any]:
    tool: dict[str, Any] = {"type": "file_search", "vector_store_ids": list(store_ids)}
    tool.update(extra.pop("tool", {}))
    return {"model": MODEL_NAME, "input": "How long is parental leave?", "tools": [tool], **extra}


def _search_item(response: Any) -> dict[str, Any]:
    return next(item for item in response.json()["output"] if item["type"] == "file_search_call")


def test_the_model_reads_an_ingested_chunk_and_the_query_is_billed_once(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _ = _add_file(
        test_db, fake_db, store, [Chunk("Unrelated.", 0.2), Chunk(_SENTENCE, 0.9)], filename="leave.md"
    )

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(
            f"{API_ROOT}/responses",
            json=_body(store, include=["file_search_call.results"], tool={"max_num_results": 1}),
            headers=api_key_header,
        )

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert _SENTENCE in text
    assert "Unrelated." not in text
    assert f"leave.md (file_id: {file_id}, chunk 1," in text
    item = _search_item(response)
    assert item["status"] == "completed"
    assert item["queries"] == [_QUERY]
    assert [(r["file_id"], r["text"]) for r in item["results"]] == [(file_id, _SENTENCE)]
    # One embedding, of the model's query, written as the calling key's own embeddings call.
    assert embeddings.inputs == [[_QUERY]]
    (row,) = _usage_rows(test_db)
    assert row.api_key_id == api_key_obj["id"]
    assert row.prompt_tokens == 9
    assert row.status == "success"


def test_a_streamed_request_searches_after_its_headers_are_sent(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])

    with _scripted([_streamed_call({"query": _QUERY}), _events(_completed())]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, stream=True), headers=api_key_header)

    assert response.status_code == 200, response.text
    assert _SENTENCE in _outputs(sent)[0]
    done = [
        p["item"]
        for p in _sse_payloads(response.text)
        if p.get("type") == "response.output_item.done" and p["item"]["type"] == "file_search_call"
    ]
    assert [item["status"] for item in done] == ["completed"]
    assert embeddings.inputs == [[_QUERY]]
    assert len(_usage_rows(test_db)) == 1


def test_the_declared_filter_picks_the_files_and_the_models_arguments_do_not(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    people, generation = _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.5)], attributes={"team": "people"})
    _add_file(test_db, fake_db, store, [Chunk("Sales targets.", 0.9)], attributes={"team": "sales"})
    other = _new_store(client, api_key_header, "other")
    _add_file(test_db, fake_db, other, [Chunk("Another store's secret.", 0.99)])

    arguments = {
        "query": _QUERY,
        "vector_store_ids": [other],
        "filters": {"type": "eq", "key": "team", "value": "sales"},
    }
    declared = {"filters": {"type": "eq", "key": "team", "value": "people"}}
    with _scripted([_response([_call(arguments)]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, tool=declared), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert _SENTENCE in text and people in text
    assert "Sales targets." not in text
    assert "Another store's secret." not in text
    # Search matches the filter on Otari's records, so the database is asked for the people file's chunks alone.
    assert [search_filter for _kind, _limit, search_filter in fake_db.state.searches] == [
        In(key="ingestion_id", values=[str(generation)])
    ]


def test_stores_sharing_an_embedding_model_share_one_embedding_per_call(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    other = _new_store(client, api_key_header, "travel")
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    _add_file(test_db, fake_db, other, [Chunk("Book travel two weeks ahead.", 0.8)])

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, other), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert _SENTENCE in text and "Book travel two weeks ahead." in text
    assert embeddings.inputs == [[_QUERY]]
    assert len(_usage_rows(test_db)) == 1


def test_chunks_of_a_failed_ingestion_never_reach_the_model(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.5)])
    _add_file(test_db, fake_db, store, [Chunk("Half-written chunk.", 0.99)], status="failed", job_status="failed")

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert _SENTENCE in text
    assert "Half-written chunk." not in text


def test_the_model_is_told_how_many_files_are_still_indexing_or_failed(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.5)])
    _add_file(test_db, fake_db, store, [], status="in_progress", job_status="running", filename="draft.md")
    _add_file(test_db, fake_db, store, [], status="in_progress", job_status="queued", filename="draft-2.md")
    _add_file(test_db, fake_db, store, [], status="failed", job_status="failed", filename="broken.md")
    _add_file(test_db, fake_db, store, [], status="cancelled", job_status="cancelled", filename="dropped.md")

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text.startswith(
        "[note] 2 files in the searched vector stores are still being indexed and 1 failed to index;"
    )
    assert _SENTENCE in text
    assert "draft" not in text and "broken" not in text
    assert _search_item(response)["status"] == "completed"


def test_files_of_a_store_whose_deletion_started_after_its_search_are_not_counted(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.5)])
    _add_file(test_db, fake_db, store, [], status="in_progress", job_status="running", filename="draft.md")
    real = VectorStoreSearch.unsearched_files

    async def deleted_meanwhile(self: VectorStoreSearch, caller: Any, store_ids: Any) -> Any:
        test_db.execute(update(VectorStore).where(VectorStore.id == store).values(removing_at=datetime.now(UTC)))
        test_db.commit()
        return await real(self, caller, store_ids)

    with (
        patch.object(VectorStoreSearch, "unsearched_files", new=deleted_meanwhile),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert "[note]" not in text
    assert _SENTENCE in text


def test_an_embedding_the_key_may_not_make_fails_the_call_and_not_the_request(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    # The key may call the chat model and not the store's embedding model.
    narrow = _key(client, master_key_header, scopes=ALL_KEY_SCOPES, allowed_models=[MODEL_NAME])

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=narrow)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (embedding_refused)"
    assert _search_item(response)["status"] == "failed"
    assert embeddings.inputs == []
    assert fake_db.state.searches == []


def test_an_unreachable_database_fails_the_call_without_its_internals(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    fake_db.state.unreachable = True

    with caplog.at_level(logging.DEBUG), _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (database_unavailable)"
    item = _search_item(response)
    assert item["status"] == "failed"
    assert "1.1.1.1" not in response.text and "qdrant-fake-secret" not in response.text
    assert _QUERY not in caplog.text


@pytest.mark.parametrize(
    "filters",
    [
        {"type": "gt", "key": "year", "value": 2025},
        {
            "type": "and",
            "filters": [{"type": "eq", "key": "team", "value": "people"}, {"type": "nin", "key": "a", "value": ["x"]}],
        },
        {"type": "in", "key": "team", "value": [f"team{n}" for n in range(101)]},
    ],
)
def test_a_filter_search_would_refuse_is_a_400_before_the_model_runs(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    filters: dict[str, Any],
) -> None:
    with _scripted([]) as sent:
        response = client.post(
            f"{API_ROOT}/responses", json=_body(store, tool={"filters": filters}), headers=api_key_header
        )

    assert response.status_code == 400, response.text
    assert "Invalid file search tool" in response.text
    assert not sent
    assert embeddings.inputs == []
    assert fake_db.state.searches == []


def test_openais_ranker_name_is_served(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    tool = {"ranking_options": {"ranker": "default-2024-11-15"}}

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, tool=tool), headers=api_key_header)

    assert response.status_code == 200, response.text
    assert _SENTENCE in _outputs(sent)[0]


def test_a_search_failing_after_its_embedding_is_charged_once(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    fake_db.state.search_error = ProviderError("fake", 500, "server_error")

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (database_unavailable)"
    assert _search_item(response)["status"] == "failed"
    # The query was embedded before the database failed: one embedding, one row, nothing more.
    assert embeddings.inputs == [[_QUERY]]
    (row,) = _usage_rows(test_db)
    assert row.api_key_id == api_key_obj["id"]
    assert row.status == "success"
    assert row.prompt_tokens == 9


def test_a_query_over_the_cap_is_an_error_the_model_reads_and_costs_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])

    with _scripted([_response([_call({"query": "leave " * 2000})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text.startswith("[tool error] file search query is too long")
    assert _search_item(response)["status"] == "failed"
    assert embeddings.inputs == []
    assert _usage_rows(test_db) == []


def _service_key(client: TestClient, master_key_header: dict[str, str], *, budget: dict[str, Any]) -> dict[str, str]:
    """A service key for ``svc`` in the default workspace, billing the end users it names on a budget of their own."""
    budget_row = client.post(f"{API_ROOT}/budgets", json=budget, headers=master_key_header)
    assert budget_row.status_code == 200, budget_row.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "key_name": "svc",
            "user_id": "svc",
            "is_service_key": True,
            "end_user_budget_id": budget_row.json()["budget_id"],
            "scopes": ["inference:run", "end-users:read", "vector-stores:read", "files:read"],
        },
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    return {"Authorization": f"Bearer {key.json()['key']}"}


def test_the_embedding_is_billed_to_the_requests_end_user_under_their_budget(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    # The service key belongs to another user, so it reaches the store once it is shared.
    shared = client.post(f"{_STORES}/{store}", json={"visibility": "workspace"}, headers=api_key_header)
    assert shared.status_code == 200, shared.text
    # The chat model is unpriced, so the request itself fits the end user's budget; the embedding does not.
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1_000_000,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    headers = _service_key(client, master_key_header, budget={"max_budget": 0.001})

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, user="customer-1"), headers=headers)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (embedding_budget_exceeded)"
    assert embeddings.inputs == []
    rows = _usage_rows(test_db)
    assert rows and all(row.user_id != "svc" for row in rows)
    assert {row.status for row in rows} == {"error"}
    # The refused embedding is a side call: the request itself succeeded, and says so.
    settled = client.get(f"{API_ROOT}/usage/requests/{response.headers['Otari-Request-ID']}", headers=master_key_header)
    assert settled.status_code == 200, settled.text
    assert settled.json()["status"] == "success"


def test_the_embedding_joins_the_requests_group_and_leaves_its_id_alone(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    request_id = response.headers["Otari-Request-ID"]
    (row,) = _usage_rows(test_db)
    assert row.request_group_id == request_id
    test_db.expire_all()
    grouped = test_db.execute(select(UsageLog).where(UsageLog.request_group_id == request_id)).scalars().all()
    assert {r.endpoint for r in grouped} >= {FILE_SEARCH_EMBEDDING_ENDPOINT, "/v1/responses"}


def test_each_embedding_model_is_embedded_once_and_a_failing_store_leaves_the_others(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    created = client.post(
        _STORES,
        json={"name": "large", "embedding_model": "openai:text-embedding-3-large", "embedding_dimension": _DIMENSION},
        headers=api_key_header,
    )
    assert created.status_code == 200, created.text
    large = created.json()["id"]
    same = _new_store(client, api_key_header, "same model")
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    _add_file(test_db, fake_db, same, [Chunk("Book travel two weeks ahead.", 0.8)])
    _add_file(test_db, fake_db, large, [Chunk("From the large store.", 0.8)])
    # The helper pins a store to the small model, as ingestion would have; this one was made with the large.
    large_row = test_db.get(VectorStore, large)
    assert large_row is not None
    large_row.embedding_target = "openai:text-embedding-3-large"
    test_db.commit()
    failing = f"otari_{large}_v1"
    ranked = SearchFakeDatabase._ranked

    def _ranked_failing_one(self: Any, collection: str, vector: list[float], filter: Any) -> Any:
        if collection == failing:
            raise ProviderError("fake", 500, "server_error")
        return ranked(self, collection, vector, filter)

    with (
        patch.object(SearchFakeDatabase, "_ranked", _ranked_failing_one),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store, large, same), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text.startswith("[note] 1 of 3 vector stores could not be searched (database_unavailable)")
    assert _SENTENCE in text and "Book travel two weeks ahead." in text
    assert "From the large store." not in text
    # Two models, two embeddings: the large store's was made, and billed, before its database failed.
    assert sorted(embeddings.models) == ["text-embedding-3-large", "text-embedding-3-small"]
    assert len(_usage_rows(test_db)) == 2
    assert _search_item(response)["status"] == "incomplete"


def test_a_store_whose_deletion_starts_after_admission_fails_that_store(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    row = test_db.get(VectorStore, store)
    assert row is not None
    row.removing_at = datetime.now(UTC)
    test_db.commit()

    async def admitted_before_the_delete(_service: Any, _caller: Any, store_ids: Any) -> dict[str, bool]:
        return dict.fromkeys(store_ids, False)

    with (
        patch.object(VectorStoreService, "reachable_store_ids", new=admitted_before_the_delete),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (store_being_removed)"
    assert _search_item(response)["status"] == "failed"
    assert embeddings.inputs == []


def test_a_session_that_fails_to_close_keeps_what_the_stores_found(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    real = create_session

    @asynccontextmanager
    async def closes_badly() -> Any:
        async with real() as db:
            yield db
        raise ConnectionResetError

    with (
        patch("gateway.api.routes._file_search_tool.create_session", new=closes_badly),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert _SENTENCE in text
    assert _search_item(response)["status"] == "completed"


def test_usage_totals_count_the_embedding_as_main_counts_a_side_call_row(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    # As a vision describe row: its own row, counted as a request in the totals, its cost in the cost.
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1.0,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    test_db.expire_all()
    rows = test_db.execute(select(UsageLog)).scalars().all()
    (embedding,) = [row for row in rows if row.endpoint == FILE_SEARCH_EMBEDDING_ENDPOINT]
    assert embedding.cost is not None and embedding.cost > 0
    totals = client.get(f"{API_ROOT}/usage/summary", headers=master_key_header).json()["totals"]
    assert totals["request_count"] == len(rows) == 2
    assert totals["error_count"] == 0
    assert totals["cost"] == pytest.approx(float(sum(row.cost or 0 for row in rows)))


def test_the_embeddings_trace_span_carries_the_rates_it_was_priced_at(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1.0,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text

    with _scripted([_response([_call({"query": _QUERY})]), _response([])]):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    deadline = time.monotonic() + 10
    rated: list[dict[str, Any]] = []
    while not rated and time.monotonic() < deadline:
        test_db.expire_all()
        spans = test_db.execute(select(TraceSpan).where(TraceSpan.kind == "llm")).scalars()
        rated = [s.attributes for s in spans if s.model == "text-embedding-3-small" and s.attributes]
        time.sleep(0.05)
    (attributes,) = rated
    assert attributes["otari.llm.rate.input"] == "1"


def test_a_request_budget_counts_the_request_once_and_each_embedding_is_still_charged(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    shared = client.post(f"{_STORES}/{store}", json={"visibility": "workspace"}, headers=api_key_header)
    assert shared.status_code == 200, shared.text
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1.0,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    headers = _service_key(client, master_key_header, budget={"request_limit": 1, "budget_duration_sec": 86400})

    rounds = [_response([_call({"query": _QUERY})]), _response([_call({"query": "another question"})]), _response([])]
    with _scripted(rounds) as sent:
        response = client.post(f"{API_ROOT}/responses", json=_body(store, user="customer-1"), headers=headers)

    assert response.status_code == 200, response.text
    assert all(_SENTENCE in text for text in _outputs(sent))
    assert embeddings.inputs == [[_QUERY], ["another question"]]
    test_db.expire_all()
    embedded = [
        row for row in test_db.execute(select(UsageLog)).scalars() if row.endpoint == FILE_SEARCH_EMBEDDING_ENDPOINT
    ]
    assert len(embedded) == 2
    assert all(row.status == "success" and row.cost and row.cost > 0 for row in embedded)
    customer = test_db.execute(select(User).where(User.external_id == "customer-1")).scalar_one()
    assert customer.current_requests == 1
    assert customer.reserved_requests == 0
    assert customer.spend >= sum(row.cost or 0 for row in embedded)


def test_an_embedding_the_deadline_overtakes_is_finished_and_charged(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    monkeypatch.setattr(client.app.state.config, "file_search_call_timeout", 0.2)  # type: ignore[attr-defined]

    async def slow(**kwargs: Any) -> Any:
        await asyncio.sleep(0.6)
        return await embeddings(**kwargs)

    with (
        patch("gateway.api.routes.embeddings.aembedding", new=slow),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (timeout)"
    assert embeddings.inputs == [[_QUERY]]
    (row,) = _usage_rows(test_db)
    assert row.status == "success"
    assert row.prompt_tokens == 9


def test_an_embedding_that_fails_after_the_deadline_ends_the_call_with_every_store_timed_out(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _new_store(client, api_key_header, "other")
    for store_id in (store, other):
        _add_file(test_db, fake_db, store_id, [Chunk(_SENTENCE, 0.9)])
    # A model of its own, so the second store would make an embedding of its own.
    test_db.execute(
        update(VectorStore).where(VectorStore.id == other).values(embedding_target="openai:text-embedding-3-large")
    )
    test_db.commit()
    monkeypatch.setattr(client.app.state.config, "file_search_call_timeout", 0.2)  # type: ignore[attr-defined]

    async def slow_then_fails(**kwargs: Any) -> Any:
        embeddings.inputs.append([str(kwargs["inputs"])])
        await asyncio.sleep(0.6)
        raise RuntimeError("provider failed")

    with (
        patch("gateway.api.routes.embeddings.aembedding", new=slow_then_fails),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store, other), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (timeout)"
    assert _search_item(response)["status"] == "failed"
    # Only the first store's embedding was sent; the deadline stopped the call there.
    assert len(embeddings.inputs) == 1
    test_db.expire_all()
    # Nothing is left held.
    assert RESERVATION_ACTIVE not in {r.status for r in test_db.execute(select(BudgetReservation)).scalars()}


def test_an_embedding_the_deadline_overtakes_while_it_is_prepared_is_never_sent_or_charged(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk(_SENTENCE, 0.9)])
    monkeypatch.setattr(client.app.state.config, "file_search_call_timeout", 0.2)  # type: ignore[attr-defined]
    real = reserve_budget

    async def slow_reservation(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.6)
        return await real(*args, **kwargs)

    with (
        patch("gateway.api.routes._passthrough.reserve_budget", new=slow_reservation),
        _scripted([_response([_call({"query": _QUERY})]), _response([])]) as sent,
    ):
        response = client.post(f"{API_ROOT}/responses", json=_body(store), headers=api_key_header)

    assert response.status_code == 200, response.text
    (text,) = _outputs(sent)
    assert text == "[tool error] file search failed (timeout)"
    assert embeddings.inputs == []
    assert _usage_rows(test_db) == []
    test_db.expire_all()
    assert RESERVATION_ACTIVE not in {r.status for r in test_db.execute(select(BudgetReservation)).scalars()}
