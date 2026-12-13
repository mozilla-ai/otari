"""Tests for the /api/v1/batches batch API endpoints."""

import logging
import os
from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest
from any_llm.exceptions import BatchNotCompleteError, UnsupportedParameterError
from any_llm.types.batch import BatchResult, BatchResultError, BatchResultItem
from any_llm.types.completion import ChatCompletion, CompletionUsage, PromptTokensDetails
from any_llm.utils.exception_handler import convert_exception
from fastapi.testclient import TestClient
from openai.types.batch import Batch
from openai.types.batch_request_counts import BatchRequestCounts
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.database import release_session
from gateway.core.error_codes import ERROR_CODE_HEADER, PROVIDER_CREDENTIAL_REJECTED
from gateway.core.error_details import ProviderDetail
from gateway.log_config import logger as gateway_logger

from .conftest import ALL_KEY_SCOPES, build_test_client
from .test_rate_limiting import _make_rate_limit_client


def _mock_batch(**overrides: Any) -> Batch:
    """Build a mock Batch object for testing."""
    defaults: dict[str, Any] = {
        "id": "batch_abc123",
        "completion_window": "24h",
        "created_at": 1714502400,
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-abc123",
        "object": "batch",
        "status": "validating",
        "metadata": {"team": "ml-ops"},
        "request_counts": BatchRequestCounts(total=1, completed=0, failed=0),
    }
    defaults.update(overrides)
    return Batch(**defaults)


def _create_batch_body(**overrides: Any) -> dict[str, Any]:
    """Build a valid create batch request body."""
    defaults: dict[str, Any] = {
        "model": "openai:gpt-4o-mini",
        "requests": [
            {
                "custom_id": "req-1",
                "body": {
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 100,
                },
            },
        ],
    }
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# POST /api/v1/batches: Create batch
# ---------------------------------------------------------------------------


def test_create_batch_auth_required(client: TestClient) -> None:
    """POST /api/v1/batches requires authentication."""
    resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body())
    assert resp.status_code == 401


def test_create_batch_with_api_key(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches works with API key and returns provider field."""
    mock_batch = _mock_batch()

    class _SupportsBatch:
        SUPPORTS_BATCH = True

    with (
        patch("gateway.api.routes.batches.acreate_batch", new_callable=AsyncMock, return_value=mock_batch) as mock_call,
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)

    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "batch_abc123"
    assert data["provider"] == "openai"
    assert data["status"] == "validating"
    assert data["endpoint"] == "/v1/chat/completions"

    # Verify SDK was called with correct params
    mock_call.assert_awaited_once()
    call_kwargs = mock_call.call_args
    assert call_kwargs.kwargs.get("provider") is not None or call_kwargs.args[0] is not None
    assert call_kwargs.kwargs.get("endpoint") == "/v1/chat/completions"


def test_create_batch_with_master_key(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches works with master key naming an existing user."""
    mock_batch = _mock_batch()

    class _SupportsBatch:
        SUPPORTS_BATCH = True

    resp = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-master-user"},
        headers=master_key_header,
    )
    assert resp.status_code == 200

    with (
        patch("gateway.api.routes.batches.acreate_batch", new_callable=AsyncMock, return_value=mock_batch),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-master-user"),
            headers=master_key_header,
        )

    assert resp.status_code == 200
    assert resp.json()["id"] == "batch_abc123"


def test_create_batch_unsupported_provider(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches returns 422 for unsupported provider."""

    class _NoBatch:
        SUPPORTS_BATCH = False

    with patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_NoBatch):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)

    assert resp.status_code == 422
    assert "does not support batch operations" in resp.json()["detail"]


def test_create_batch_empty_requests(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches returns 422 for empty requests array."""
    resp = client.post(
        f"{API_ROOT}/batches",
        json=_create_batch_body(requests=[]),
        headers=api_key_header,
    )
    assert resp.status_code == 422


def test_create_batch_invalid_model_format(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches returns 400 when model has no provider prefix."""
    with patch(
        "gateway.api.routes.batches.AnyLLM.split_model_provider",
        side_effect=ValueError("Model must be in 'provider:model' format"),
    ):
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(model="gpt-4o-mini"),
            headers=api_key_header,
        )
    assert resp.status_code == 400
    assert "gpt-4o-mini" in resp.json()["detail"]


def test_create_batch_provider_error(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches returns 502 when provider fails."""

    class _SupportsBatch:
        SUPPORTS_BATCH = True

    with (
        patch(
            "gateway.api.routes.batches.acreate_batch",
            new_callable=AsyncMock,
            side_effect=RuntimeError("provider down"),
        ),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)

    assert resp.status_code == 502
    assert resp.json()["detail"] == "LLM provider error"


def _credential_rejected() -> Exception:
    upstream = openai.AuthenticationError(
        "Error code: 401 - Incorrect API key provided: sk-proj-AAAAAAAAAAAAAAAA",
        response=httpx2.Response(401, request=httpx2.Request("POST", "https://api.openai.com/v1/batches")),
        body=None,
    )
    return convert_exception(upstream, "openai")


def _assert_credential_rejected(resp: Any) -> None:
    assert resp.status_code == 424, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == PROVIDER_CREDENTIAL_REJECTED
    assert resp.json()["detail"] == ProviderDetail.CREDENTIALS
    assert "sk-proj" not in resp.text


def test_create_batch_rejected_credential_is_a_424(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    class _SupportsBatch:
        SUPPORTS_BATCH = True

    with (
        patch("gateway.api.routes.batches.acreate_batch", new_callable=AsyncMock, side_effect=_credential_rejected()),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)
    _assert_credential_rejected(resp)


def test_list_batches_rejected_credential_is_a_424(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, side_effect=_credential_rejected()):
        resp = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)
    _assert_credential_rejected(resp)


def test_list_batches_answers_a_request_fault_403_with_the_providers_400(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A 403 that rejects the request is the caller's to fix: neither a rejected credential nor a retryable 502."""
    error = {"message": "This operation is not allowed for this request", "type": "invalid_request_error"}
    upstream = openai.PermissionDeniedError(
        f"Error code: 403 - {{'error': {error}}}",
        response=httpx2.Response(
            403, request=httpx2.Request("GET", "https://api.openai.com/v1/batches"), json={"error": error}
        ),
        body=error,
    )
    with patch(
        "gateway.api.routes.batches.alist_batches",
        new_callable=AsyncMock,
        side_effect=convert_exception(upstream, "openai"),
    ):
        resp = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "This operation is not allowed for this request"
    assert ERROR_CODE_HEADER not in resp.headers


def test_create_batch_logs_usage(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """POST /api/v1/batches creates a usage log entry."""
    mock_batch = _mock_batch()
    user_id = api_key_obj["user_id"]

    class _SupportsBatch:
        SUPPORTS_BATCH = True

    with (
        patch("gateway.api.routes.batches.acreate_batch", new_callable=AsyncMock, return_value=mock_batch),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)

    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    logs = usage_resp.json()
    batch_logs = [log for log in logs if log["endpoint"] == "/v1/batches"]
    assert len(batch_logs) >= 1
    assert batch_logs[0]["status"] == "success"


def test_create_batch_temp_file_cleanup(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches cleans up temp file even on error."""
    created_files: list[str] = []

    class _SupportsBatch:
        SUPPORTS_BATCH = True

    original_unlink = os.unlink

    def tracking_unlink(path: str) -> None:
        created_files.append(path)
        original_unlink(path)

    with (
        patch(
            "gateway.api.routes.batches.acreate_batch",
            new_callable=AsyncMock,
            side_effect=RuntimeError("provider down"),
        ),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.os.unlink", side_effect=tracking_unlink),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=api_key_header)

    assert resp.status_code == 502
    # Temp file should have been cleaned up
    assert len(created_files) == 1
    assert created_files[0].endswith(".jsonl")


# ---------------------------------------------------------------------------
# GET /api/v1/batches/{batch_id}: Retrieve batch
# ---------------------------------------------------------------------------


def test_retrieve_batch(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id} retrieves batch status."""
    mock_batch = _mock_batch(status="in_progress", metadata={"otari_user_id": api_key_obj["user_id"]})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=mock_batch):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "batch_abc123"
    assert data["status"] == "in_progress"
    assert data["provider"] == "openai"


def test_retrieve_batch_missing_provider(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """GET /api/v1/batches/{batch_id} without provider returns 422."""
    resp = client.get(f"{API_ROOT}/batches/batch_abc123", headers=api_key_header)
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/v1/batches/{batch_id}/cancel: Cancel batch
# ---------------------------------------------------------------------------


def test_cancel_batch(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """POST /api/v1/batches/{batch_id}/cancel cancels a batch."""
    owner_metadata = {"otari_user_id": api_key_obj["user_id"]}
    mock_batch = _mock_batch(status="cancelling", metadata=owner_metadata)

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="in_progress", metadata=owner_metadata),
        ),
        patch("gateway.api.routes.batches.acancel_batch", new_callable=AsyncMock, return_value=mock_batch),
    ):
        resp = client.post(f"{API_ROOT}/batches/batch_abc123/cancel?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "batch_abc123"
    assert data["status"] == "cancelling"
    assert data["provider"] == "openai"


# ---------------------------------------------------------------------------
# GET /api/v1/batches: List batches
# ---------------------------------------------------------------------------


def test_list_batches(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches lists batches for a provider."""
    metadata = {"otari_user_id": api_key_obj["user_id"]}
    mock_batches = [
        _mock_batch(id="batch_1", metadata=metadata),
        _mock_batch(id="batch_2", metadata=metadata),
    ]

    with patch(
        "gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=mock_batches
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=10&after=cursor_abc", headers=api_key_header)

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["data"]) == 2
    assert data["data"][0]["id"] == "batch_1"
    assert data["data"][0]["provider"] == "openai"
    assert data["data"][1]["id"] == "batch_2"
    assert data["data"][1]["provider"] == "openai"

    # Verify pagination params were forwarded
    call_kwargs = mock_call.call_args.kwargs
    assert call_kwargs.get("limit") == 10
    assert call_kwargs.get("after") == "cursor_abc"


def test_list_batches_advances_past_a_fully_hidden_first_page(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A caller's batch on the next provider page is reachable with ``limit=1``.

    Before the fix, the first page filtered down to nothing and the response
    carried no cursor, so the caller could never discover the next page.
    """
    hidden = _mock_batch(id="batch_hidden", metadata={"otari_user_id": "someone-else"})
    own = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})

    with patch(
        "gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, side_effect=[[hidden], [own]]
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["data"]] == ["batch_own"]
    assert body["last_id"] == "batch_own"
    assert mock_call.await_count == 2
    assert mock_call.call_args_list[1].kwargs.get("after") == "batch_hidden"
    assert [call.kwargs.get("limit") for call in mock_call.call_args_list] == [1, 1]


def test_list_batches_returns_a_cursor_when_the_page_bound_is_hit(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """Five hidden pages exhaust the walk, so the last provider id is the cursor."""
    pages = [
        [_mock_batch(id=f"batch_hidden_{index}", metadata={"otari_user_id": "someone-else"})] for index in range(1, 6)
    ]

    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, side_effect=pages) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert body["data"] == []
    assert body["last_id"] == "batch_hidden_5"
    assert mock_call.await_count == 5
    assert [call.kwargs.get("limit") for call in mock_call.call_args_list] == [1] * 5

    own = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[own]) as next_call:
        following = client.get(
            f"{API_ROOT}/batches?provider=openai&limit=1&after={body['last_id']}", headers=api_key_header
        )

    assert following.status_code == 200
    assert [item["id"] for item in following.json()["data"]] == ["batch_own"]
    assert next_call.call_args.kwargs.get("after") == "batch_hidden_5"


def test_list_batches_returns_no_cursor_when_a_hidden_page_ends_the_provider(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A hidden page followed by an empty page leaves nothing to continue from."""
    hidden = _mock_batch(id="batch_hidden", metadata={"otari_user_id": "someone-else"})

    with patch(
        "gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, side_effect=[[hidden], []]
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert body["data"] == []
    assert body["last_id"] is None
    assert mock_call.await_count == 2


@pytest.mark.parametrize(
    "unsupported",
    [ValueError("after"), UnsupportedParameterError("after", "together")],
    ids=["value-error", "unsupported-parameter"],
)
def test_list_batches_stops_the_walk_where_the_provider_cannot_page_by_cursor(
    client: TestClient,
    api_key_header: dict[str, str],
    unsupported: Exception,
) -> None:
    """A hidden first page on a provider that rejects ``after`` still answers an empty listing."""
    hidden = _mock_batch(id="batch_hidden", metadata={"otari_user_id": "someone-else"})

    with patch(
        "gateway.api.routes.batches.alist_batches",
        new_callable=AsyncMock,
        side_effect=[[hidden], unsupported],
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["data"] == []
    assert body["last_id"] is None
    assert mock_call.await_count == 2
    assert mock_call.call_args_list[1].kwargs.get("after") == "batch_hidden"


def test_list_batches_maps_a_cursor_the_provider_rejects_on_the_first_call(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A caller's own ``after`` that the provider refuses is still a provider failure."""
    with patch(
        "gateway.api.routes.batches.alist_batches",
        new_callable=AsyncMock,
        side_effect=ValueError("after"),
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&after=batch_foreign", headers=api_key_header)

    assert resp.status_code == 502
    mock_call.assert_awaited_once()


def test_list_batches_holds_no_connection_across_a_provider_call(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every provider call of the walk runs with the session's connection released."""
    events: list[str] = []
    pages = iter(
        [
            [_mock_batch(id="batch_hidden", metadata={"otari_user_id": "someone-else"})],
            [_mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})],
        ]
    )

    async def recording_release(session: AsyncSession) -> bool:
        events.append("release")
        return await release_session(session)

    async def recording_list(**kwargs: Any) -> list[Batch]:
        events.append("provider")
        return next(pages)

    monkeypatch.setattr("gateway.api.routes.batches.release_session", recording_release)
    with patch("gateway.api.routes.batches.alist_batches", new=recording_list):
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert [item["id"] for item in resp.json()["data"]] == ["batch_own"]
    assert events == ["release", "provider", "release", "provider"]


def test_list_batches_answers_a_failed_record_lookup_as_a_database_error(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A records lookup that fails is answered as one, and its message never reaches the log."""
    batch = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})
    refusal = OperationalError("SELECT 'sk-leak'", {}, Exception("sk-leak"))

    with (
        patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[batch]),
        patch("gateway.api.routes.batches.get_batch_records", new_callable=AsyncMock, side_effect=refusal),
    ):
        gateway_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.ERROR, logger=gateway_logger.name):
                resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)
        finally:
            gateway_logger.removeHandler(caplog.handler)

    assert resp.status_code == 500, resp.text
    assert resp.json()["detail"] == "Database error"
    assert "OperationalError" in caplog.text
    assert "sk-leak" not in caplog.text
    assert "Traceback" not in caplog.text


def test_list_batches_returns_the_last_visible_id_for_a_mixed_page(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A hidden batch after the last visible one is not handed out as the cursor."""
    own = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})
    hidden = _mock_batch(id="batch_hidden", metadata={"otari_user_id": "someone-else"})

    with patch(
        "gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[own, hidden]
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=2", headers=api_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["data"]] == ["batch_own"]
    assert body["last_id"] == "batch_own"
    mock_call.assert_awaited_once()


def test_list_batches_master_key_makes_one_provider_call(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The master key hides nothing, so the first page is the response."""
    batches = [_mock_batch(id=f"batch_{index}", metadata={"otari_user_id": "someone-else"}) for index in (1, 2)]

    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=batches) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=2", headers=master_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["data"]] == ["batch_1", "batch_2"]
    assert body["last_id"] == "batch_2"
    mock_call.assert_awaited_once()


@pytest.mark.parametrize("limit", [0, 101])
def test_list_batches_rejects_a_limit_outside_the_provider_range(
    client: TestClient,
    api_key_header: dict[str, str],
    limit: int,
) -> None:
    """One request reads up to five pages, so the page size is bounded here."""
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit={limit}", headers=api_key_header)

    assert resp.status_code == 422
    mock_call.assert_not_awaited()


def test_list_batches_filters_a_record_hidden_by_its_owner(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    master_key_header: dict[str, str],
) -> None:
    """A stored record decides ownership, even when the marker names the caller."""
    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "batch-list-other", "user_id": "batch-list-other"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}
    foreign_id = _create_recorded_batch(client, other_header, batch_id="batch_foreign")

    foreign = _mock_batch(id=foreign_id, metadata={"otari_user_id": api_key_obj["user_id"]})
    own = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})

    with patch(
        "gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, side_effect=[[foreign], [own]]
    ) as mock_call:
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=1", headers=api_key_header)

    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["data"]] == ["batch_own"]
    assert body["last_id"] == "batch_own"
    assert mock_call.await_count == 2
    assert mock_call.call_args_list[1].kwargs.get("after") == "batch_foreign"


def test_list_batches_survives_a_release_that_could_not_commit(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A release that fails rolls back and expires the key, so filtering must not read it.

    ``release_session`` rolls back when its commit fails, and rollback expires
    every attached ORM object even with ``expire_on_commit=False``. A filter
    that then reads the session-bound ``api_key`` hits an expired object and
    raises instead of answering the page, on both ownership branches: a batch
    with a stored record and a legacy one decided by its metadata marker.
    """
    recorded_id = _create_recorded_batch(client, api_key_header, batch_id="batch_recorded")
    recorded = _mock_batch(id=recorded_id, metadata={"otari_user_id": api_key_obj["user_id"]})
    legacy = _mock_batch(id="batch_legacy", metadata={"otari_user_id": api_key_obj["user_id"]})

    async def failed_release(session: AsyncSession) -> bool:
        await session.rollback()
        return False

    monkeypatch.setattr("gateway.api.routes.batches.release_session", failed_release)
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[recorded, legacy]):
        resp = client.get(f"{API_ROOT}/batches?provider=openai&limit=2", headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert [item["id"] for item in resp.json()["data"]] == [recorded_id, "batch_legacy"]


# ---------------------------------------------------------------------------
# GET /api/v1/batches/{batch_id}/results: Retrieve batch results
# ---------------------------------------------------------------------------


def test_retrieve_batch_results(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id}/results returns per-request results."""
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "42",
                        "reasoning": {"content": "Computed the answer."},
                    },
                }
            ],
            "provider_extension": {"request_id": "req-1"},
        }
    )

    mock_result = BatchResult(
        results=[
            BatchResultItem(custom_id="req-1", result=completion, error=None),
            BatchResultItem(
                custom_id="req-2",
                result=None,
                error=BatchResultError(code="rate_limit", message="Quota exceeded; retry after 60 seconds"),
            ),
        ]
    )

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed", metadata={"otari_user_id": api_key_obj["user_id"]}),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    data = resp.json()
    assert "results" in data
    assert len(data["results"]) == 2
    assert data["results"][0]["custom_id"] == "req-1"
    assert data["results"][0]["result"] == completion.model_dump(mode="json")
    assert data["results"][0]["result"]["choices"][0]["message"]["reasoning"] == "Computed the answer."
    assert data["results"][0]["result"]["provider_extension"] == {"request_id": "req-1"}
    assert data["results"][0]["error"] is None
    assert data["results"][1]["custom_id"] == "req-2"
    assert data["results"][1]["result"] is None
    assert data["results"][1]["error"]["code"] == "rate_limit"
    assert data["results"][1]["error"]["message"] == "Quota exceeded; retry after 60 seconds"


def test_retrieve_batch_results_not_complete(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id}/results returns 409 when batch is not complete."""
    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="in_progress", metadata={"otari_user_id": api_key_obj["user_id"]}),
        ),
        patch(
            "gateway.api.routes.batches.aretrieve_batch_results",
            new_callable=AsyncMock,
            side_effect=BatchNotCompleteError(batch_id="batch_abc123", status="in_progress"),
        ),
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "not yet complete" in detail
    assert "in_progress" in detail
    assert "batch_abc123" in detail


def test_retrieve_batch_results_logs_usage(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id}/results creates a usage log entry."""
    mock_result = BatchResult(results=[])
    user_id = api_key_obj["user_id"]

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed", metadata={"otari_user_id": user_id}),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    logs = usage_resp.json()
    results_logs = [log for log in logs if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) >= 1
    assert results_logs[0]["status"] == "success"


# ---------------------------------------------------------------------------
# Enforcement — user resolution, budget, rate limiting, ownership (issue #258)
# ---------------------------------------------------------------------------


class _SupportsBatch:
    SUPPORTS_BATCH = True


def _batch_enforcement_patches() -> tuple[Any, Any]:
    """Patches for provider calls so enforcement tests never hit a provider."""
    return (
        patch("gateway.api.routes.batches.acreate_batch", new_callable=AsyncMock, return_value=_mock_batch()),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    )


def test_create_batch_master_key_requires_user(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches with master key and no user field is rejected with 400."""
    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(), headers=master_key_header)

    assert resp.status_code == 400
    assert "user" in resp.json()["detail"].lower()
    mock_call.assert_not_awaited()


def test_create_batch_master_key_unknown_user(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches with master key naming a nonexistent user returns 404."""
    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="no-such-user"),
            headers=master_key_header,
        )

    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()
    mock_call.assert_not_awaited()


def test_create_batch_blocked_user(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches for a blocked user is rejected before the provider call."""
    resp = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-blocked-user", "blocked": True},
        headers=master_key_header,
    )
    assert resp.status_code == 200

    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-blocked-user"),
            headers=master_key_header,
        )

    assert resp.status_code == 403
    assert "blocked" in resp.json()["detail"].lower()
    mock_call.assert_not_awaited()


def test_create_batch_over_budget_user(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches for a user over budget is rejected before the provider call."""
    budget_resp = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 0.0},
        headers=master_key_header,
    )
    assert budget_resp.status_code == 200
    budget_id = budget_resp.json()["budget_id"]

    resp = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-broke-user", "budget_id": budget_id},
        headers=master_key_header,
    )
    assert resp.status_code == 200

    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-broke-user"),
            headers=master_key_header,
        )

    assert resp.status_code == 403
    assert "exceeded budget" in resp.json()["detail"].lower()
    mock_call.assert_not_awaited()


def test_create_batch_api_key_cannot_bill_other_user(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """A non-master key naming a user other than its own is rejected."""
    resp = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-victim-user"},
        headers=master_key_header,
    )
    assert resp.status_code == 200

    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-victim-user"),
            headers=api_key_header,
        )

    assert resp.status_code == 403
    assert "does not match" in resp.json()["detail"].lower()
    mock_call.assert_not_awaited()


def test_create_batch_stamps_owner_metadata(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """The billed user is stamped into batch metadata; a spoofed value never wins."""
    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch as mock_call, supports_patch:
        resp = client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(metadata={"team": "ml-ops", "otari_user_id": "spoofed-user"}),
            headers=api_key_header,
        )

    assert resp.status_code == 200
    metadata = mock_call.call_args.kwargs["metadata"]
    assert metadata["otari_user_id"] == api_key_obj["user_id"]
    assert metadata["team"] == "ml-ops"


@pytest.fixture
def batch_rate_limit_client(postgres_url: str) -> Generator[TestClient]:
    yield from _make_rate_limit_client(postgres_url, rate_limit_rpm=2)


def test_create_batch_rate_limited(batch_rate_limit_client: TestClient) -> None:
    """POST /api/v1/batches enforces the per-user rate limit."""
    header = {API_KEY_HEADER: "Bearer test-master-key"}
    resp = batch_rate_limit_client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-rl-user"},
        headers=header,
    )
    assert resp.status_code == 200

    create_patch, supports_patch = _batch_enforcement_patches()
    with create_patch, supports_patch:
        first = batch_rate_limit_client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-rl-user"),
            headers=header,
        )
        second = batch_rate_limit_client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-rl-user"),
            headers=header,
        )
        third = batch_rate_limit_client.post(
            f"{API_ROOT}/batches",
            json=_create_batch_body(user="batch-rl-user"),
            headers=header,
        )

    assert first.status_code == 200
    assert first.headers["X-RateLimit-Limit"] == "2"
    assert second.status_code == 200
    assert third.status_code == 429
    assert "Retry-After" in third.headers


def test_retrieve_batch_owned_by_other_user_is_404(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """GET /api/v1/batches/{batch_id} hides batches owned by another user."""
    foreign = _mock_batch(metadata={"otari_user_id": "someone-else"})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=foreign):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_retrieve_batch_owned_by_self(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id} returns batches owned by the key's user."""
    own = _mock_batch(metadata={"otari_user_id": api_key_obj["user_id"]})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=own):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    assert resp.json()["id"] == "batch_abc123"


def test_retrieve_batch_master_key_sees_any(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The master key may retrieve any batch regardless of owner."""
    foreign = _mock_batch(metadata={"otari_user_id": "someone-else"})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=foreign):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=master_key_header)

    assert resp.status_code == 200


def test_cancel_batch_owned_by_other_user_is_404(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/batches/{batch_id}/cancel refuses batches owned by another user."""
    foreign = _mock_batch(metadata={"otari_user_id": "someone-else"})

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=foreign),
        patch("gateway.api.routes.batches.acancel_batch", new_callable=AsyncMock) as mock_cancel,
    ):
        resp = client.post(f"{API_ROOT}/batches/batch_abc123/cancel?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    mock_cancel.assert_not_awaited()


def test_retrieve_batch_results_owned_by_other_user_is_404(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """GET /api/v1/batches/{batch_id}/results refuses batches owned by another user."""
    foreign = _mock_batch(metadata={"otari_user_id": "someone-else"})

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=foreign),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock) as mock_results,
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    mock_results.assert_not_awaited()


def test_list_batches_filters_foreign_batches(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches hides other users' batches and marker-less ones."""
    own = _mock_batch(id="batch_own", metadata={"otari_user_id": api_key_obj["user_id"]})
    foreign = _mock_batch(id="batch_foreign", metadata={"otari_user_id": "someone-else"})
    legacy = _mock_batch(id="batch_legacy")

    with patch(
        "gateway.api.routes.batches.alist_batches",
        new_callable=AsyncMock,
        return_value=[own, foreign, legacy],
    ):
        resp = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    ids = [item["id"] for item in resp.json()["data"]]
    assert "batch_own" in ids
    assert "batch_legacy" not in ids
    assert "batch_foreign" not in ids


def test_retrieve_batch_without_owner_marker_is_404_for_an_api_key(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A batch naming no owner is reachable by the master key only (otari#787)."""
    unmarked = _mock_batch(metadata={"team": "ml-ops"})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=unmarked):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_retrieve_batch_without_owner_marker_is_open_to_the_master_key(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    unmarked = _mock_batch(metadata={"team": "ml-ops"})

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=unmarked):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123?provider=openai", headers=master_key_header)

    assert resp.status_code == 200
    assert resp.json()["id"] == "batch_abc123"


def test_cancel_batch_without_owner_marker_is_404_and_never_cancels(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """The refusal runs after the retrieve it needs, so the cancel itself never happens."""
    unmarked = _mock_batch(metadata={"team": "ml-ops"})

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=unmarked),
        patch("gateway.api.routes.batches.acancel_batch", new_callable=AsyncMock) as mock_cancel,
    ):
        resp = client.post(f"{API_ROOT}/batches/batch_abc123/cancel?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    mock_cancel.assert_not_awaited()


def test_retrieve_batch_results_without_owner_marker_is_404(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    unmarked = _mock_batch(status="completed", metadata={"team": "ml-ops"})

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=unmarked),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock) as mock_results,
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 404
    mock_results.assert_not_awaited()


def test_list_batches_hides_marker_less_batches_from_an_api_key_but_not_the_master_key(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    unmarked = _mock_batch(id="batch_unmarked", metadata={"team": "ml-ops"})

    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[unmarked]):
        by_key = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)
        by_master = client.get(f"{API_ROOT}/batches?provider=openai", headers=master_key_header)

    assert by_key.status_code == 200
    assert by_key.json()["data"] == []
    assert by_master.status_code == 200
    assert [item["id"] for item in by_master.json()["data"]] == ["batch_unmarked"]


def test_recorded_batch_with_no_workspace_is_master_key_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
) -> None:
    """A record with no workspace names nothing to match, so no key matches it (otari#787)."""
    batch_id = _create_recorded_batch(client, api_key_header)
    test_db.execute(text("UPDATE batches SET workspace_id = NULL WHERE id = :id"), {"id": batch_id})
    test_db.commit()

    unmarked = _mock_batch(id=batch_id, status="completed")
    marked = _mock_batch(id=batch_id, status="completed", metadata={"otari_user_id": api_key_obj["user_id"]})

    # The record check runs before dispatch, so an API key never reaches the provider.
    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock) as mock_retrieve:
        owner = client.get(f"{API_ROOT}/batches/{batch_id}?provider=openai", headers=api_key_header)
    assert owner.status_code == 404
    mock_retrieve.assert_not_awaited()

    # Not even when the provider still carries the owner marker: the record decides.
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=[marked]):
        listed = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)
    assert listed.status_code == 200
    assert listed.json()["data"] == []

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=unmarked):
        by_master = client.get(f"{API_ROOT}/batches/{batch_id}?provider=openai", headers=master_key_header)
    assert by_master.status_code == 200


def test_retrieve_batch_results_master_key_logs_batch_owner(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Master-key results retrieval attributes usage to the stamped batch owner."""
    resp = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "batch-owner-user"},
        headers=master_key_header,
    )
    assert resp.status_code == 200

    stamped = _mock_batch(status="completed", metadata={"otari_user_id": "batch-owner-user"})
    mock_result = BatchResult(results=[])

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=stamped),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=master_key_header)

    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/batch-owner-user/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 1
    assert results_logs[0]["status"] == "success"


def test_retrieve_batch_results_records_tokens_and_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """GET /api/v1/batches/{batch_id}/results records summed tokens and cost."""
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200

    mock_completion = MagicMock()
    mock_completion.model = "gpt-4o-mini"
    mock_completion.usage = CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    mock_completion.model_dump.return_value = {"id": "chatcmpl-1", "choices": []}

    mock_result = BatchResult(results=[BatchResultItem(custom_id="req-1", result=mock_completion, error=None)])

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed", metadata={"otari_user_id": api_key_obj["user_id"]}),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    ):
        resp = client.get(f"{API_ROOT}/batches/batch_abc123/results?provider=openai", headers=api_key_header)

    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{api_key_obj['user_id']}/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) >= 1
    log = results_logs[0]
    assert log["prompt_tokens"] == 100
    assert log["completion_tokens"] == 50
    assert log["total_tokens"] == 150
    assert log["cost"] == pytest.approx(100 / 1_000_000 * 1.0 + 50 / 1_000_000 * 2.0)


# ---------------------------------------------------------------------------
# Batches table — idempotent accounting, spend folding, strict ownership (#290)
# ---------------------------------------------------------------------------


def _completed_results_patches(
    tokens: CompletionUsage | None = None, count: int = 1, *, owner: str | None = None
) -> tuple[Any, Any]:
    """Patches returning a completed batch plus ``count`` successful results.

    ``count`` exists because a batch is priced one line at a time: a test that
    cares which rate a line attracts needs more than one of them. ``owner``
    stamps the caller's ownership marker on the provider-side batch, which a
    record-less batch needs to be reachable by an API key.
    """
    metadata = {"team": "ml-ops", "otari_user_id": owner} if owner else {"team": "ml-ops"}
    mock_completion = MagicMock()
    mock_completion.model = "gpt-4o-mini"
    mock_completion.usage = tokens
    mock_completion.model_dump.return_value = {"id": "chatcmpl-1", "choices": []}
    mock_result = BatchResult(
        results=[
            BatchResultItem(custom_id=f"req-{index + 1}", result=mock_completion, error=None) for index in range(count)
        ]
    )
    return (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed", metadata=metadata),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    )


def _create_recorded_batch(
    client: TestClient,
    headers: dict[str, str],
    *,
    batch_id: str = "batch_abc123",
    **body_overrides: Any,
) -> str:
    """Create a batch through the endpoint so a batches-table record exists."""
    with (
        patch(
            "gateway.api.routes.batches.acreate_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(id=batch_id),
        ),
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
    ):
        resp = client.post(f"{API_ROOT}/batches", json=_create_batch_body(**body_overrides), headers=headers)
    assert resp.status_code == 200
    created_id: str = resp.json()["id"]
    return created_id


def test_recorded_batch_results_accounted_once(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A recorded batch logs usage and folds spend exactly once across retries."""
    user_id = api_key_obj["user_id"]
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200

    batch_id = _create_recorded_batch(client, api_key_header)

    retrieve_patch, results_patch = _completed_results_patches(
        CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    )
    with retrieve_patch, results_patch:
        first = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
        second = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)

    # Both retrievals return the results; only the first bills.
    assert first.status_code == 200
    assert second.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 1

    expected_cost = 100 / 1_000_000 * 1.0 + 50 / 1_000_000 * 2.0
    assert results_logs[0]["cost"] == pytest.approx(expected_cost)

    user_resp = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header)
    assert user_resp.status_code == 200
    assert user_resp.json()["spend"] == pytest.approx(expected_cost)


def test_recorded_batch_results_log_each_item_and_redact_errors(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A mixed batch writes one safe, correctly priced usage row per item exactly once."""
    user_id = api_key_obj["user_id"]
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200
    batch_id = _create_recorded_batch(client, api_key_header)

    completion = MagicMock()
    completion.model = "gpt-4o-mini"
    completion.usage = CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    completion.model_dump.return_value = {"id": "chatcmpl-1", "choices": []}
    raw_error = "Model not found at https://provider.example/v1 using key sk-proj-AAAAAAAAAAAAAAAA"
    mock_result = BatchResult(
        results=[
            BatchResultItem(custom_id="success", result=completion, error=None),
            BatchResultItem(
                custom_id="failure",
                result=None,
                error=BatchResultError(code="model_not_found", message=raw_error),
            ),
        ]
    )

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed"),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    ):
        with (
            patch(
                "gateway.api.deps.batches.record_external_spend",
                new_callable=AsyncMock,
                side_effect=RuntimeError("spend fold failed"),
            ),
            pytest.raises(RuntimeError, match="spend fold failed"),
        ):
            client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
        first = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
        second = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)

    assert first.status_code == 200
    assert second.status_code == 200
    public_error = first.json()["results"][1]["error"]
    assert public_error["code"] == "model_not_found"
    assert "sk-proj-AAAAAAAAAAAAAAAA" not in public_error["message"]
    assert "https://provider.example/v1" not in public_error["message"]
    assert "[redacted]" in public_error["message"]

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 2
    success_log = next(log for log in results_logs if log["status"] == "success")
    error_log = next(log for log in results_logs if log["status"] == "error")
    expected_cost = 100 / 1_000_000 * 1.0 + 50 / 1_000_000 * 2.0
    assert success_log["prompt_tokens"] == 100
    assert success_log["completion_tokens"] == 50
    assert success_log["cost"] == pytest.approx(expected_cost)
    assert error_log["error_message"] == public_error["message"]
    assert "sk-proj-AAAAAAAAAAAAAAAA" not in error_log["error_message"]
    assert error_log["cost"] is None

    user_resp = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header)
    assert user_resp.json()["spend"] == pytest.approx(expected_cost)


def test_batch_lines_are_priced_one_request_at_a_time(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A threshold tier is a per-request cliff, so a batch cannot reach one by summing.

    Three short requests whose *combined* input crosses the tier must each bill at
    the base rate. Pricing the batch's summed input instead would put every token
    on the long-context rate that not one of the requests reached.
    """
    user_id = api_key_obj["user_id"]
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
            "pricing_tiers": [
                {"min_input_tokens": 200_000, "input_price_per_million": 2.0, "output_price_per_million": 4.0}
            ],
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200

    batch_id = _create_recorded_batch(client, api_key_header, batch_id="batch_tiered")

    line = CompletionUsage(prompt_tokens=100_000, completion_tokens=1_000, total_tokens=101_000)
    retrieve_patch, results_patch = _completed_results_patches(line, count=3)
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 3
    assert sum(log["prompt_tokens"] or 0 for log in results_logs) == 300_000

    # Base rates, three times over: 100k input at $1/M plus 1k output at $2/M.
    expected_cost = 3 * (100_000 / 1_000_000 * 1.0 + 1_000 / 1_000_000 * 2.0)
    assert sum(log["cost"] or 0 for log in results_logs) == pytest.approx(expected_cost)


def test_batch_lines_keep_their_cached_token_discount(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A batch line reports cached tokens the OpenAI way, and must be billed that way.

    Dropping ``prompt_tokens_details.cached_tokens`` would bill the cached slice
    at the full input rate, so an identical request would cost more as part of a
    batch than it does on the live path. 9,000 of 10,000 prompt tokens cached at
    $2.50 / $0.25 per million is $0.0025 of fresh input plus $0.00225 of cache
    read, not $0.025 of fresh input.
    """
    user_id = api_key_obj["user_id"]
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 2.5,
            "output_price_per_million": 10.0,
            "cache_read_price_per_million": 0.25,
        },
        headers=master_key_header,
    )

    batch_id = _create_recorded_batch(client, api_key_header, batch_id="batch_cached")
    line = CompletionUsage(
        prompt_tokens=10_000,
        completion_tokens=500,
        total_tokens=10_500,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=9_000),
    )
    retrieve_patch, results_patch = _completed_results_patches(line, count=1)
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    logs = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header).json()
    row = next(log for log in logs if log["endpoint"] == "/v1/batches/results")
    # 1000 fresh at 2.5/M + 9000 cached at 0.25/M + 500 output at 10/M.
    assert row["cost"] == pytest.approx(0.0025 + 0.00225 + 0.005)
    # The row shows the cached count its cost already reflects. Read through
    # /api/v1/usage rather than the per-user view, which does not carry the column.
    entries = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/batches/results"}, headers=master_key_header
    ).json()
    assert entries[0]["cache_read_tokens"] == 9_000


def test_a_batch_is_rounded_once_not_once_per_line(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A line is not a settled total, so its sub-micro-dollar tail must survive.

    Three lines of 200 input and 2 output at $0.15 / $0.60 per million come to
    $0.0000936, which settles at $0.000094. Rounding each line first would floor
    each one to $0.000031 and settle the row a micro-dollar light, in the same
    direction every time.
    """
    user_id = api_key_obj["user_id"]
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 0.15,
            "output_price_per_million": 0.6,
        },
        headers=master_key_header,
    )

    batch_id = _create_recorded_batch(client, api_key_header, batch_id="batch_rounding")
    line = CompletionUsage(prompt_tokens=200, completion_tokens=2, total_tokens=202)
    retrieve_patch, results_patch = _completed_results_patches(line, count=3)
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert sum(log["cost"] or 0 for log in results_logs) == pytest.approx(0.000094)


def test_recorded_batch_results_defers_accounting_until_pricing_exists(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A retrieval before pricing exists must not burn the one-time slot.

    With billable tokens but no ModelPricing row, cost is None; the batch stays
    unaccounted so a later retrieval, once pricing is added, still logs usage and
    folds spend exactly once.
    """
    user_id = api_key_obj["user_id"]
    batch_id = _create_recorded_batch(client, api_key_header)

    tokens = CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

    # First retrieval with no pricing configured: cost is None, so nothing is
    # billed and the accounting slot is left unclaimed.
    retrieve_patch, results_patch = _completed_results_patches(tokens)
    with retrieve_patch, results_patch:
        before_pricing = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert before_pricing.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    assert [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"] == []
    user_resp = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header)
    assert user_resp.json()["spend"] == pytest.approx(0.0)

    # Add pricing, then retrieve again (and once more): now it accounts exactly once.
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200

    retrieve_patch, results_patch = _completed_results_patches(tokens)
    with retrieve_patch, results_patch:
        first = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
        second = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert first.status_code == 200
    assert second.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 1

    expected_cost = 100 / 1_000_000 * 1.0 + 50 / 1_000_000 * 2.0
    assert results_logs[0]["cost"] == pytest.approx(expected_cost)
    user_resp = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header)
    assert user_resp.json()["spend"] == pytest.approx(expected_cost)


def _served_model_patches(served_model: str, tokens: CompletionUsage) -> tuple[Any, Any]:
    """Patches for a completed batch whose result line names ``served_model``."""
    mock_completion = MagicMock()
    mock_completion.model = served_model
    mock_completion.usage = tokens
    mock_completion.model_dump.return_value = {"id": "chatcmpl-1", "choices": []}
    mock_result = BatchResult(results=[BatchResultItem(custom_id="req-1", result=mock_completion, error=None)])
    return (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new_callable=AsyncMock,
            return_value=_mock_batch(status="completed"),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new_callable=AsyncMock, return_value=mock_result),
    )


def test_recorded_batch_is_priced_at_the_requested_model_not_the_served_one(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A result line names the checkpoint the upstream served, not the model asked for."""
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "openai:gpt-4o-mini", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200
    batch_id = _create_recorded_batch(client, api_key_header)

    retrieve_patch, results_patch = _served_model_patches(
        "gpt-4o-mini-2024-07-18", CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    )
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{api_key_obj['user_id']}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 1
    assert results_logs[0]["cost"] == pytest.approx(100 / 1_000_000 * 1.0 + 50 / 1_000_000 * 2.0)


def test_recorded_batch_on_a_named_instance_is_priced_under_the_instance(postgres_url: str) -> None:
    """``otium:otium-echo`` is priced under ``otium``, not under ``openai:<served model>``."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={"otium": {"provider_type": "openai", "api_base": "http://otium.test/v1", "api_key": "k"}},
    )
    headers = {API_KEY_HEADER: "Bearer test-master-key"}
    for client in build_test_client(config):
        assert client.post(f"{API_ROOT}/users", json={"user_id": "otium-user"}, headers=headers).status_code == 200
        for model_key, price in (("otium:otium-echo", 0.0), ("openai:echo", 5.0)):
            resp = client.post(
                f"{API_ROOT}/pricing",
                json={"model_key": model_key, "input_price_per_million": price, "output_price_per_million": price},
                headers=headers,
            )
            assert resp.status_code == 200
        batch_id = _create_recorded_batch(client, headers, model="otium:otium-echo", user="otium-user")

        retrieve_patch, results_patch = _served_model_patches(
            "echo", CompletionUsage(prompt_tokens=57, completion_tokens=19, total_tokens=76)
        )
        with retrieve_patch, results_patch:
            resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=otium", headers=headers)
        assert resp.status_code == 200

        usage_resp = client.get(f"{API_ROOT}/users/otium-user/usage", headers=headers)
        results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
        assert len(results_logs) == 1
        assert results_logs[0]["cost"] == 0


def test_unrecorded_batch_results_logs_every_retrieval(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """Legacy batches with no record keep the prior log-every-retrieval behavior."""
    user_id = api_key_obj["user_id"]

    # No create call -> no batches-table record; falls to the metadata marker.
    retrieve_patch, results_patch = _completed_results_patches(
        CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15), owner=user_id
    )
    with retrieve_patch, results_patch:
        first = client.get(f"{API_ROOT}/batches/legacy_batch/results?provider=openai", headers=api_key_header)
        second = client.get(f"{API_ROOT}/batches/legacy_batch/results?provider=openai", headers=api_key_header)

    assert first.status_code == 200
    assert second.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    results_logs = [log for log in usage_resp.json() if log["endpoint"] == "/v1/batches/results"]
    assert len(results_logs) == 2


def test_an_unrecorded_batch_is_priced_at_the_time_the_provider_created_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A clock rule reads the batch's creation (2024-04-30), not the time its results are read."""
    created_then = {"date": {"lt": "2025-01-01"}}
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "rates": {
                "text": {
                    "input": {"price": 1, "overrides": [{"when": created_then, "price": 2}]},
                    "output": {"price": 4},
                }
            },
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200, pricing_resp.text

    retrieve_patch, results_patch = _completed_results_patches(
        CompletionUsage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000),
        owner=api_key_obj["user_id"],
    )
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/legacy_batch/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    logs = client.get(f"{API_ROOT}/users/{api_key_obj['user_id']}/usage", headers=master_key_header).json()
    row = next(log for log in logs if log["endpoint"] == "/v1/batches/results")
    assert row["cost"] == pytest.approx(2.0)


def test_a_batch_line_is_priced_at_the_batch_price(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """models.dev's batch multiplier (``when = {batch: {equals: true}}``) applies to a batch's lines."""
    pricing_resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "rates": {
                "text": {"input": {"price": 2}, "output": {"price": 4}},
                "multipliers": [{"when": {"batch": {"equals": True}}, "factor": 0.5}],
            },
        },
        headers=master_key_header,
    )
    assert pricing_resp.status_code == 200, pricing_resp.text

    retrieve_patch, results_patch = _completed_results_patches(
        CompletionUsage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000),
        owner=api_key_obj["user_id"],
    )
    with retrieve_patch, results_patch:
        resp = client.get(f"{API_ROOT}/batches/legacy_batch/results?provider=openai", headers=api_key_header)
    assert resp.status_code == 200

    logs = client.get(f"{API_ROOT}/users/{api_key_obj['user_id']}/usage", headers=master_key_header).json()
    row = next(log for log in logs if log["endpoint"] == "/v1/batches/results")
    assert row["cost"] == pytest.approx(1.0)


def test_recorded_batch_foreign_caller_never_reaches_the_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """A foreign caller's request never dispatches to the provider at all.

    Regression for a real ordering bug: `_authorize_record` must run *before*
    the batch's originating-organization credential is used, not after the
    provider has already been called with it. Before the fix, `aretrieve_batch`
    ran first (spending the batch owner's credential) and only then was the
    caller found unauthorized and refused. Asserting the mock was never
    awaited is the only way to see that ordering; asserting the 404 alone (as
    `test_recorded_batch_strict_ownership_ignores_missing_metadata` does)
    would pass either way.
    """
    batch_id = _create_recorded_batch(client, api_key_header)

    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "foreign-caller", "user_id": "batch-foreign-caller"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock) as mock_retrieve:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}?provider=openai", headers=other_header)

    assert resp.status_code == 404
    mock_retrieve.assert_not_awaited()


def test_recorded_batch_cancel_by_foreign_caller_never_reaches_the_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """Same ordering regression as retrieve, for the cancel endpoint."""
    batch_id = _create_recorded_batch(client, api_key_header)

    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "foreign-canceller", "user_id": "batch-foreign-canceller"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock) as mock_retrieve:
        resp = client.post(f"{API_ROOT}/batches/{batch_id}/cancel?provider=openai", headers=other_header)

    assert resp.status_code == 404
    mock_retrieve.assert_not_awaited()


def test_recorded_batch_results_by_foreign_caller_never_reaches_the_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """Same ordering regression as retrieve, for the results endpoint."""
    batch_id = _create_recorded_batch(client, api_key_header)

    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "foreign-results", "user_id": "batch-foreign-results"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}

    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock) as mock_retrieve:
        resp = client.get(f"{API_ROOT}/batches/{batch_id}/results?provider=openai", headers=other_header)

    assert resp.status_code == 404
    mock_retrieve.assert_not_awaited()


def test_recorded_batch_strict_ownership_ignores_missing_metadata(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """A recorded batch is owner-only even when the provider drops the metadata marker."""
    batch_id = _create_recorded_batch(client, api_key_header)

    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "other", "user_id": "batch-other-user"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}

    # Provider returns the batch without the ownership marker: the record alone
    # must keep a foreign key out (the metadata fallback would fail open).
    no_marker = _mock_batch(id=batch_id, status="completed", metadata=None)
    with patch("gateway.api.routes.batches.aretrieve_batch", new_callable=AsyncMock, return_value=no_marker):
        foreign = client.get(f"{API_ROOT}/batches/{batch_id}?provider=openai", headers=other_header)
        owner = client.get(f"{API_ROOT}/batches/{batch_id}?provider=openai", headers=api_key_header)

    assert foreign.status_code == 404
    assert owner.status_code == 200


def test_recorded_batch_list_hides_foreign_without_metadata(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """List filtering uses the records table, so an unmarked foreign batch is hidden."""
    other_key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "other-list", "user_id": "batch-list-other"},
        headers=master_key_header,
    )
    assert other_key_resp.status_code == 200
    other_header = {API_KEY_HEADER: f"Bearer {other_key_resp.json()['key']}"}

    own_id = _create_recorded_batch(client, api_key_header, batch_id="batch_own")
    foreign_id = _create_recorded_batch(client, other_header, batch_id="batch_foreign")

    # Both batches come back from the provider without the metadata marker.
    listed = [
        _mock_batch(id=own_id, metadata=None),
        _mock_batch(id=foreign_id, metadata=None),
    ]
    with patch("gateway.api.routes.batches.alist_batches", new_callable=AsyncMock, return_value=listed):
        resp = client.get(f"{API_ROOT}/batches?provider=openai", headers=api_key_header)

    assert resp.status_code == 200
    ids = [item["id"] for item in resp.json()["data"]]
    assert own_id in ids
    assert foreign_id not in ids
