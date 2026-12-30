"""The videos endpoint: a job starts under the budget, is read by its owner, and is billed once when it completes."""

import asyncio
import concurrent.futures
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import openai
import pytest
from any_llm.exceptions import InvalidRequestError
from any_llm.types.model import Model
from any_llm.types.video import VideoError, VideoJob, VideoOutput
from any_llm.utils.exception_handler import convert_exception
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, PRICING_REQUIRED
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import OrgProviderKeyInvalidSlugError
from gateway.log_config import logger as gateway_logger
from gateway.models.budgets import BudgetReservation
from gateway.models.inference import VideoJobRecord
from gateway.models.provider_keys import OrgProviderKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.tenancy import User as TenancyUser
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.repositories.inference import VideoJobRepository
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    UserRepository,
)
from gateway.schemas.providers import OrgProviderKeyCreateRequest
from gateway.services.budgets import _ledger as ledger
from gateway.services.inference import VideoDownloadDeadlineExceeded, VideoJobService, VideoOutputTooLargeError
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import OrgProviderKeyService
from gateway.services.tenancy.org_provider_key_service import (
    cached_org_provider_kwargs,
    cached_org_slug_provider,
    refresh_org_provider_cache,
)
from gateway.services.tenancy.provisioning_service import DEFAULT_ORGANIZATION_SLUG, DEFAULT_WORKSPACE_NAME
from gateway.services.web_retrieval_network import PinnedTransportError

from .conftest import _to_async_url, build_test_client, held_reservations

_MODEL = "openai:sora-2"
_OWNER = "video-owner"
_OTHER = "video-other"


class _ServesVideo:
    SUPPORTS_VIDEO_GENERATION = True


class _NoVideo:
    SUPPORTS_VIDEO_GENERATION = False


class _NoConnection(httpx.AsyncBaseTransport):
    """Refuse every connection, so a test can tell a destination was reached from one that was refused first.

    What it records is reset and counted only inside ``_dials``. A transport
    closes on an executor, and one the real class built while a test's patch was
    in force can hand its request to this recorder after that test, so a request
    outside a ``_dials`` block is not counted as the running test's.
    """

    opened: list[str] = []
    counting = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if _NoConnection.counting:
            _NoConnection.opened.append(str(request.url))
        raise httpx.ConnectError("no connection is made in a test", request=request)

    async def aclose(self) -> None:
        return None


def _job(**overrides: Any) -> VideoJob:
    fields: dict[str, Any] = {"id": "video_abc", "model": "sora-2", "status": "queued", "created_at": 1_700_000_000}
    fields.update(overrides)
    return VideoJob(**fields)


@contextmanager
def _dialing_download(own: TestClient, headers: dict[str, str], url: str) -> Iterator[tuple[Any, list[str]]]:
    """A content request for a completed job at ``url``, the addresses it dials, and its response.

    Every connection is refused, so a dial is recorded and nothing is fetched.
    """
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url=url)])
    _NoConnection.opened = []
    _NoConnection.counting = True
    try:
        with (
            patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=done)),
            patch("httpx.AsyncHTTPTransport", _NoConnection),
        ):
            response = own.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)
    finally:
        _NoConnection.counting = False
    yield response, _NoConnection.opened


def _price(client: TestClient, headers: dict[str, str], rates: dict[str, Any]) -> None:
    response = client.post(f"{API_ROOT}/pricing", json={"model_key": _MODEL, "rates": rates}, headers=headers)
    assert response.status_code == 200, response.text


def _per_second(client: TestClient, headers: dict[str, str], price: float = 0.1) -> None:
    _price(client, headers, {"video": {"output": {"price": price, "unit": "second"}}})


def _user_key(
    client: TestClient, headers: dict[str, str], user_id: str = _OWNER, *, budget: float = 100.0, **key_fields: Any
) -> dict[str, str]:
    budget_row = client.post(f"{API_ROOT}/budgets", json={"max_budget": budget}, headers=headers)
    assert budget_row.status_code == 200, budget_row.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": user_id, "budget_id": budget_row.json()["budget_id"]}, headers=headers
    )
    assert user.status_code == 200, user.text
    key = client.post(
        f"{API_ROOT}/keys", json={"key_name": f"{user_id}-key", "user_id": user_id, **key_fields}, headers=headers
    )
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _start(client: TestClient, headers: dict[str, str], job: VideoJob | None = None, **body: Any) -> Any:
    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=job or _job())),
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        return client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat", **body}, headers=headers)


def _rows(make_session: Callable[[], Session], endpoint: str, *, expected: int, timeout: float = 3.0) -> list[UsageLog]:
    """The usage rows under ``endpoint``, polled because a background log writer commits them."""
    deadline = time.monotonic() + timeout
    while True:
        with make_session() as db:
            rows = list(db.execute(select(UsageLog).where(UsageLog.endpoint == endpoint)).scalars().all())
            if len(rows) >= expected:
                for row in rows:
                    db.expunge(row)
                return rows
        if time.monotonic() > deadline:
            return rows
        time.sleep(0.1)


def _spend(client: TestClient, headers: dict[str, str], user_id: str = _OWNER) -> tuple[float, float]:
    user = client.get(f"{API_ROOT}/users/{user_id}", headers=headers).json()
    return user["spend"], user["reserved"]


# ---------------------------------------------------------------------------
# Starting a job
# ---------------------------------------------------------------------------


def test_starting_a_job_requires_authentication(client: TestClient) -> None:
    response = client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat"})

    assert response.status_code == 401


def test_a_job_starts_under_the_estimate_for_its_length_and_settles_at_no_cost(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with held_reservations() as held:
        response = _start(client, headers, seconds=4)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "id": "video_abc",
        "object": "video",
        "model": "sora-2",
        "provider": "openai",
        "status": "queued",
        "created_at": 1_700_000_000,
        "completed_at": None,
        "progress": None,
        "seconds": None,
        "size": None,
        "error": None,
    }
    assert held == [Decimal("0.4")]
    (row,) = _rows(db_session_factory, "/v1/videos", expected=1)
    assert (row.status, row.cost, row.user_id, row.model, row.provider) == ("success", None, _OWNER, "sora-2", "openai")
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_job_that_completes_inside_the_start_call_is_billed_at_once(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=5, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    started = _start(client, headers, done, seconds=5)
    read = _read(client, headers, done)

    assert started.status_code == 200, started.text
    assert started.json()["status"] == "completed"
    assert read.status_code == 200, read.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.5")
    assert _spend(client, master_key_header) == (0.5, 0.0)
    listed = client.get(f"{API_ROOT}/videos", headers=headers).json()["data"]
    assert [(job["id"], job["billed"]) for job in listed] == [("video_abc", True)]


def test_a_job_completed_in_the_start_call_is_read_and_served_without_the_provider(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=5, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=5).status_code == 200
    forgotten = AsyncMock(side_effect=RuntimeError("no such job in this process"))

    with patch("gateway.api.routes.videos.aretrieve_video", new=forgotten):
        read = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=forgotten),
        patch(
            "gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock(return_value=b"mp4")
        ) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert read.status_code == 200, read.text
    assert (read.json()["status"], read.json()["seconds"]) == ("completed", 5)
    assert content.status_code == 200, content.text
    # The address the record kept is the one fetched, which is what a later read needs no provider for.
    assert fetched.call_args.args[0].url == "https://cdn.example/v.mp4"
    forgotten.assert_not_awaited()


def test_a_job_found_completed_on_a_read_is_remembered_for_the_next_read(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    first = _read(client, headers, done)
    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=RuntimeError("gone"))):
        second = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)

    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    assert second.json()["seconds"] == 3


def test_a_job_with_no_length_is_estimated_at_the_longest_default(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with held_reservations() as held:
        response = _start(client, headers)

    assert response.status_code == 200, response.text
    assert held == [Decimal("0.8")]


def test_the_request_is_forwarded_as_any_llm_names_it(client: TestClient, master_key_header: dict[str, str]) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=_job())) as started,
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(
            f"{API_ROOT}/videos",
            json={"model": _MODEL, "prompt": "a cat", "seconds": 4, "aspect_ratio": "16:9", "seed": 7},
            headers=headers,
        )

    assert response.status_code == 200, response.text
    started.assert_awaited_once()
    args, kwargs = started.call_args
    assert args == ("sora-2", "a cat")
    assert {key: kwargs[key] for key in ("seconds", "aspect_ratio", "seed")} == {
        "seconds": 4,
        "aspect_ratio": "16:9",
        "seed": 7,
    }
    assert "model" not in kwargs and "user" not in kwargs


def test_a_model_with_no_per_second_video_price_is_refused_before_the_provider_is_called(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _price(client, master_key_header, {"text": {"input": {"price": 3}, "output": {"price": 15}}})
    headers = _user_key(client, master_key_header)

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=_job())) as started,
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat"}, headers=headers)

    assert response.status_code == 402, response.text
    assert response.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
    assert "per-second video price" in response.json()["detail"]
    started.assert_not_awaited()
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_provider_that_does_not_serve_video_is_refused_before_it_is_called(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=_job())) as started,
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_NoVideo),
    ):
        response = client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat"}, headers=headers)

    assert response.status_code == 422, response.text
    assert "does not support video generation" in response.json()["detail"]
    started.assert_not_awaited()
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_the_estimate_for_the_length_asked_for_is_what_the_budget_gates(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header, budget=0.5)

    refused = _start(client, headers)
    accepted = _start(client, headers, seconds=4)

    assert refused.status_code == 403, refused.text
    assert "budget" in refused.json()["detail"].lower()
    assert accepted.status_code == 200, accepted.text


@pytest.mark.parametrize("field", ["size", "resolution", "aspect_ratio"])
def test_a_value_longer_than_its_record_holds_is_refused_before_the_provider_is_called(
    client: TestClient, master_key_header: dict[str, str], field: str
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=_job())) as started:
        response = client.post(
            f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat", field: "x" * 65}, headers=headers
        )

    assert response.status_code == 422, response.text
    started.assert_not_awaited()
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_provider_failure_refunds_the_reservation(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(side_effect=RuntimeError("down"))),
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat"}, headers=headers)

    assert response.status_code == 502, response.text
    (row,) = _rows(db_session_factory, "/v1/videos", expected=1)
    assert row.status == "error"
    assert _spend(client, master_key_header) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Reading a job
# ---------------------------------------------------------------------------


def _read(client: TestClient, headers: dict[str, str], job: VideoJob, video_id: str = "video_abc") -> Any:
    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=job)):
        return client.get(f"{API_ROOT}/videos/{video_id}", headers=headers)


def test_a_job_is_read_from_the_provider_by_its_owner_and_the_master_key(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    running = _job(status="in_progress", progress=40)

    by_owner = _read(client, headers, running)
    by_master = _read(client, master_key_header, running)

    assert by_owner.status_code == 200, by_owner.text
    assert (by_owner.json()["status"], by_owner.json()["progress"]) == ("in_progress", 40)
    assert by_master.status_code == 200, by_master.text


def test_another_users_job_and_an_unknown_id_are_not_found(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    owner = _user_key(client, master_key_header)
    other = _user_key(client, master_key_header, _OTHER)
    assert _start(client, owner).status_code == 200

    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=_job())) as asked:
        foreign = client.get(f"{API_ROOT}/videos/video_abc", headers=other)
        unknown = client.get(f"{API_ROOT}/videos/video_nope", headers=owner)

    assert (foreign.status_code, unknown.status_code) == (404, 404)
    asked.assert_not_awaited()


def test_a_completed_job_is_billed_once_for_the_seconds_the_provider_reports(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4).status_code == 200
    done = _job(status="completed", seconds=6, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    first = _read(client, headers, done)
    second = _read(client, headers, done)

    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.6")
    assert row.billing_meters == {"seconds": 6}
    assert row.pricing_breakdown == [{"meter": "seconds", "units": 6, "unit": "second", "unit_rate": 0.1, "cost": 0.6}]
    assert row.pricing_source == "deployment"
    assert (row.user_id, row.counts_toward_budget) == (_OWNER, True)
    assert _spend(client, master_key_header) == (0.6, 0.0)
    listed = client.get(f"{API_ROOT}/videos", headers=headers).json()["data"]
    assert [(job["id"], job["seconds"], job["billed"]) for job in listed] == [("video_abc", 4, True)]


def test_a_completed_job_is_billed_at_the_price_its_resolution_meets(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    full_hd = {"resolution": {"equals": "1080p"}}
    _price(
        client,
        master_key_header,
        {"video": {"output": {"price": 0.1, "unit": "second", "overrides": [{"when": full_hd, "price": 0.3}]}}},
    )
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4, resolution="1080p").status_code == 200
    done = _job(status="completed", seconds=6, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    assert _read(client, headers, done).status_code == 200

    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("1.8")
    assert row.pricing_breakdown == [
        {"meter": "seconds", "units": 6, "unit": "second", "unit_rate": 0.3, "cost": 1.8, "rules": [full_hd]}
    ]
    assert _spend(client, master_key_header) == (1.8, 0.0)


@pytest.mark.parametrize(
    ("body", "when"),
    [
        ({"reference_videos": ["https://cdn.example/in.mp4"]}, {"input_video": {"equals": True}}),
        ({"generate_audio": False}, {"generate_audio": {"equals": False}}),
    ],
)
def test_a_completed_job_is_billed_at_the_price_its_inputs_and_sound_track_meet(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    body: dict[str, Any],
    when: dict[str, Any],
) -> None:
    _price(
        client,
        master_key_header,
        {"video": {"output": {"price": 0.1, "unit": "second", "overrides": [{"when": when, "price": 0.3}]}}},
    )
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4, **body).status_code == 200
    done = _job(status="completed", seconds=6, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    assert _read(client, headers, done).status_code == 200

    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("1.8")
    assert [line["rules"] for line in row.pricing_breakdown or []] == [[when]]


def test_a_job_that_leaves_its_sound_track_to_the_provider_meets_no_rule_on_it(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    silent = {"generate_audio": {"equals": False}}
    with_sound = {"generate_audio": {"equals": True}}
    _price(
        client,
        master_key_header,
        {
            "video": {
                "output": {
                    "price": 0.1,
                    "unit": "second",
                    "overrides": [{"when": silent, "price": 0.2}, {"when": with_sound, "price": 0.4}],
                }
            }
        },
    )
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4).status_code == 200
    done = _job(status="completed", seconds=6, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    assert _read(client, headers, done).status_code == 200

    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.6")


def test_a_job_is_recorded_at_the_time_its_request_started(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    called: list[datetime] = []

    async def _render(*_args: Any, **_kwargs: Any) -> VideoJob:
        called.append(datetime.now(UTC))
        return _job(status="completed", seconds=2, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(side_effect=_render)),
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat"}, headers=headers)

    assert response.status_code == 200, response.text
    with db_session_factory() as db:
        record = db.execute(select(VideoJobRecord)).scalar_one()
    assert record.created_at <= called[0]


def test_a_completed_job_the_provider_gives_no_length_for_is_billed_for_the_length_asked(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=5).status_code == 200

    response = _read(client, headers, _job(status="completed"))

    assert response.status_code == 200, response.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.5")
    assert _spend(client, master_key_header) == (0.5, 0.0)


def test_a_completed_job_whose_length_nobody_knows_is_billed_once_at_what_the_provider_charged(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200

    first = _read(client, headers, _job(status="completed", cost=0.39))
    second = _read(client, headers, _job(status="completed", cost=0.39))

    assert first.status_code == 200 and second.status_code == 200
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert (row.cost, row.billing_meters, row.pricing_breakdown) == (Decimal("0.39"), None, None)
    assert row.pricing_source is None
    assert _spend(client, master_key_header) == (0.39, 0.0)


def test_a_completed_job_whose_length_and_charge_nobody_knows_is_billed_for_the_assumed_length(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200

    response = _read(client, headers, _job(status="completed"))

    assert response.status_code == 200, response.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert (row.cost, row.billing_meters) == (Decimal("0.8"), {"seconds": 8})
    assert row.pricing_source == "deployment"
    assert _spend(client, master_key_header) == (0.8, 0.0)


def test_a_job_rendered_in_the_start_call_with_no_length_is_billed_its_charge_once(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", cost=0.25, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done).status_code == 200
    forgotten = AsyncMock(side_effect=RuntimeError("no such job in this process"))

    with patch("gateway.api.routes.videos.aretrieve_video", new=forgotten):
        read = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)

    assert read.status_code == 200, read.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.25")
    assert _spend(client, master_key_header) == (0.25, 0.0)


def test_a_job_completed_in_the_start_call_with_only_inline_data_is_billed_once_and_served(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    inline = _job(status="completed", seconds=5, outputs=[VideoOutput(b64_data="aW5saW5l", mime_type="video/webm")])
    assert _start(client, headers, inline, seconds=5).status_code == 200
    asked = AsyncMock(return_value=inline)

    with patch("gateway.api.routes.videos.aretrieve_video", new=asked):
        read = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=asked),
        patch(
            "gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock(return_value=b"webm")
        ) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert read.status_code == 200, read.text
    assert content.status_code == 200, content.text
    assert (content.headers["content-type"], content.content) == ("video/webm", b"webm")
    assert fetched.call_args.args[0].b64_data == "aW5saW5l"
    assert asked.await_count == 2, "the record keeps no inline bytes, so each read asks the provider that has them"
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.5")
    assert _spend(client, master_key_header) == (0.5, 0.0)


def test_a_job_remembered_without_a_url_is_asked_for_again_after_billing(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4).status_code == 200
    inline = _job(status="completed", seconds=4, outputs=[VideoOutput(b64_data="aW5saW5l")])
    assert _read(client, headers, inline).status_code == 200
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.4")
    asked = AsyncMock(return_value=inline)

    with patch("gateway.api.routes.videos.aretrieve_video", new=asked):
        second = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=asked),
        patch(
            "gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock(return_value=b"mp4")
        ) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert second.status_code == 200, second.text
    assert (content.status_code, content.content) == (200, b"mp4"), content.text
    assert fetched.call_args.args[0].b64_data == "aW5saW5l"
    assert len(_rows(db_session_factory, "/v1/videos/completed", expected=2, timeout=0.5)) == 1


def test_a_failed_job_is_never_billed(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers, seconds=4).status_code == 200

    response = _read(client, headers, _job(status="failed", error=VideoError(message="moderation", code="blocked")))

    assert response.status_code == 200, response.text
    assert response.json()["error"] == {"message": "moderation", "code": "blocked"}
    assert _rows(db_session_factory, "/v1/videos/completed", expected=1, timeout=0.5) == []
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_job_started_on_a_budget_exempt_key_is_recorded_and_not_charged(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header, exclude_from_budget=True)
    assert _start(client, headers, seconds=4).status_code == 200

    response = _read(client, headers, _job(status="completed", seconds=4))

    assert response.status_code == 200, response.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert (row.cost, row.counts_toward_budget) == (Decimal("0.4"), False)
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_job_the_gateway_cannot_record_is_a_500(client: TestClient, master_key_header: dict[str, str]) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    down = OperationalError("INSERT INTO video_jobs", {}, Exception("connection reset"))

    with patch.object(VideoJobService, "record", new=AsyncMock(side_effect=down)):
        response = _start(client, headers)

    assert response.status_code == 500, response.text
    assert "connection reset" not in response.text


class _Request:
    """Tracks the task that runs the request, so a drop during the settle cancels it."""

    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None

    def remember(self) -> None:
        self.task = asyncio.current_task()

    def cancel(self) -> None:
        assert self.task is not None
        self.task.cancel()


def _remember(request: _Request, job: VideoJob) -> Callable[..., Awaitable[VideoJob]]:
    """The provider's answer, taking the request's task first so the test can cancel it."""

    async def render(*_args: Any, **_kwargs: Any) -> VideoJob:
        request.remember()
        return job

    return render


@contextmanager
def _dropped_at_the_settle(request: _Request) -> Iterator[None]:
    """Cancel the request once its settle has written its claim, then let the shield finish."""
    original = ledger.try_terminate
    dropped = False

    async def terminating(db: Any, reservation_id: str | None, status: Any) -> bool:
        nonlocal dropped
        claimed = await original(db, reservation_id, status)
        if claimed and not dropped:
            dropped = True
            request.cancel()
        return claimed

    with patch.object(ledger, "try_terminate", terminating):
        yield


def test_a_job_start_a_drop_cuts_out_of_its_settle_is_recorded_once_with_its_hold(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The job record runs inside the settle's shield, so a cancelled start still leaves one render to find."""
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    request = _Request()

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(side_effect=_remember(request, _job()))),
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
        _dropped_at_the_settle(request),
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        client.post(f"{API_ROOT}/videos", json={"model": _MODEL, "prompt": "a cat", "seconds": 4}, headers=headers)

    with db_session_factory() as db:
        records = list(db.scalars(select(VideoJobRecord)).all())
        reservations = list(db.scalars(select(BudgetReservation).where(BudgetReservation.user_id == _OWNER)).all())
    # One record for the render, so the read or the sweep finds it and charges it.
    assert [record.id for record in records] == ["video_abc"]
    # The start's hold settled, and the record is what carries the render to its billing read.
    assert [(reservation.status, reservation.estimate) for reservation in reservations] == [
        ("settled", Decimal("0.400000"))
    ]


def test_a_rate_limited_retrieval_is_a_429_and_a_rejected_credential_a_424(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    request = httpx2.Request("GET", "https://api.openai.com/v1/videos/video_abc")
    limited = convert_exception(
        openai.RateLimitError("Error code: 429 - slow down", response=httpx2.Response(429, request=request), body=None),
        "openai",
    )
    rejected = convert_exception(
        openai.AuthenticationError(
            "Error code: 401 - Incorrect API key provided: sk-proj-AAAA",
            response=httpx2.Response(401, request=request),
            body=None,
        ),
        "openai",
    )

    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=limited)):
        too_many = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=rejected)):
        unusable = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)

    assert too_many.status_code == 429, too_many.text
    assert unusable.status_code == 424, unusable.text
    assert "sk-proj" not in unusable.text


def test_a_failed_jobs_message_is_redacted(client: TestClient, master_key_header: dict[str, str]) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    failed = _job(status="failed", error=VideoError(message="key sk-proj-AAAAAAAAAAAAAAAAAAAA was refused"))

    response = _read(client, headers, failed)

    assert response.status_code == 200, response.text
    assert "sk-proj-AAAA" not in response.text
    assert response.json()["error"]["message"]


def test_a_provider_failure_on_retrieval_is_a_502(client: TestClient, master_key_header: dict[str, str]) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200

    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=RuntimeError("down"))):
        response = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)

    assert response.status_code == 502, response.text


def test_a_job_returned_inline_once_the_provider_forgot_it_reads_from_its_record(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    inline = _job(status="completed", seconds=3, outputs=[VideoOutput(b64_data="AAAA")])
    assert _start(client, headers, inline).status_code == 200
    forgotten = AsyncMock(side_effect=InvalidRequestError("only the newest jobs in this process are retrievable"))

    with patch("gateway.api.routes.videos.aretrieve_video", new=forgotten):
        read = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=forgotten),
        patch("gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock()) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert read.status_code == 200, read.text
    assert (read.json()["status"], read.json()["seconds"]) == ("completed", 3)
    assert content.status_code == 409, content.text
    assert "no downloadable output" in content.json()["detail"]
    fetched.assert_not_awaited()
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.3")
    assert forgotten.await_count == 2
    assert _spend(client, master_key_header) == (0.3, 0.0)


def test_the_content_of_a_completion_with_no_output_the_provider_still_holds_is_a_409_that_names_no_culprit(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    held = _job(status="completed", seconds=3, outputs=[])
    assert _start(client, headers, held).status_code == 200

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=held)),
        patch("gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock()) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert content.status_code == 409, content.text
    assert "no downloadable output" in content.json()["detail"]
    assert "no longer holds" not in content.json()["detail"]
    fetched.assert_not_awaited()
    _rows(db_session_factory, "/v1/videos/completed", expected=1)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (openai.InternalServerError, 502),
        (openai.RateLimitError, 429),
    ],
)
def test_a_provider_failure_after_an_inline_completion_is_not_read_as_the_record(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    failure: type[openai.APIStatusError],
    expected: int,
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    inline = _job(status="completed", seconds=3, outputs=[VideoOutput(b64_data="AAAA")])
    assert _start(client, headers, inline).status_code == 200
    request = httpx2.Request("GET", "https://api.deepinfra.com/v1/inference/video_abc")
    code = 503 if failure is openai.InternalServerError else 429
    failed = convert_exception(
        failure(f"Error code: {code} - busy", response=httpx2.Response(code, request=request), body=None), "deepinfra"
    )

    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=failed)):
        read = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=failed)),
        patch("gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock()) as fetched,
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert read.status_code == expected, read.text
    assert content.status_code == expected, content.text
    fetched.assert_not_awaited()
    # The completion was billed in the start call, and a failed read neither bills it again nor reads as the record.
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1, timeout=0.5)
    assert row.cost == Decimal("0.3")
    assert _spend(client, master_key_header) == (0.3, 0.0)


# ---------------------------------------------------------------------------
# The video itself
# ---------------------------------------------------------------------------


def test_the_content_of_a_completed_job_is_served_in_its_media_type_and_bills_it_once(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    output = VideoOutput(url="https://cdn.example/v.webm", mime_type="video/webm")
    done = _job(status="completed", seconds=3, outputs=[output])

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=done)),
        patch(
            "gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock(return_value=b"\x1aE\xdf\xa3")
        ) as fetched,
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)
    again = _read(client, headers, done)

    assert response.status_code == 200, response.text
    assert (response.headers["content-type"], response.content) == ("video/webm", b"\x1aE\xdf\xa3")
    assert fetched.call_args.args[0] == output
    assert again.status_code == 200
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert row.cost == Decimal("0.3")
    assert _spend(client, master_key_header) == (0.3, 0.0)


def test_a_remembered_address_that_expired_is_fetched_again_from_the_provider(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    stale_url = "https://cdn.example/stale.mp4"
    stale = VideoOutput(url=stale_url)
    assert _start(client, headers, _job(status="completed", seconds=3, outputs=[stale]), seconds=3).status_code == 200
    fresh = VideoOutput(url="https://cdn.example/fresh.mp4")
    expired = httpx.HTTPStatusError(
        "400",
        request=httpx.Request("GET", stale_url),
        response=httpx.Response(400, request=httpx.Request("GET", stale_url)),
    )
    download = AsyncMock(side_effect=[expired, b"mp4", b"mp4"])
    retrieve = AsyncMock(return_value=_job(status="completed", seconds=3, outputs=[fresh]))

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=retrieve),
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        first = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)
        second = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    assert [call.args[0].url for call in download.call_args_list] == [stale_url, fresh.url, fresh.url]
    retrieve.assert_awaited_once()


def test_a_video_past_the_download_limit_is_a_502_that_asks_for_no_fresh_address(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200
    download = AsyncMock(side_effect=VideoOutputTooLargeError("The video is larger than 256 MiB."))

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=done)) as retrieve,
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 502, response.text
    assert "larger than 256 MiB" in response.json()["detail"]
    download.assert_awaited_once()
    retrieve.assert_not_awaited()


def test_a_fresh_address_past_the_download_limit_is_a_502_that_says_so(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200
    too_large = VideoOutputTooLargeError("The video is larger than 256 MiB.")
    download = AsyncMock(side_effect=[httpx.ReadTimeout("one read took too long"), too_large])
    fresh = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/fresh.mp4")])

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=fresh)),
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 502, response.text
    assert "larger than 256 MiB" in response.json()["detail"]


@pytest.mark.parametrize(
    ("failure", "downloads"),
    [
        (VideoDownloadDeadlineExceeded("the video took longer than its deadline"), 1),
        (httpx.ReadTimeout("one read took too long"), 2),
    ],
    ids=["total-deadline", "one-read"],
)
def test_only_a_download_past_its_total_deadline_asks_for_no_fresh_address(
    client: TestClient, master_key_header: dict[str, str], failure: Exception, downloads: int
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200
    download = AsyncMock(side_effect=failure)
    fresh = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/fresh.mp4")])

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=fresh)),
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 504, response.text
    assert download.await_count == downloads


def test_a_remembered_address_the_provider_cannot_replace_keeps_the_download_failure(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200
    download = AsyncMock(side_effect=RuntimeError("down"))

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=RuntimeError("forgotten"))),
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 502, response.text
    download.assert_awaited_once()


@contextmanager
def _logged(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger=gateway_logger.name)
    try:
        yield
    finally:
        gateway_logger.removeHandler(caplog.handler)


def _level_of(caplog: pytest.LogCaptureFixture, message: str) -> int:
    [level] = [r.levelno for r in caplog.records if r.getMessage().startswith(message)]
    return level


def _unreachable() -> Exception:
    return httpx.ConnectError("All connection attempts failed")


_LOGGED_FAILURES = [
    pytest.param(_unreachable, logging.WARNING, id="unreachable"),
    pytest.param(lambda: PinnedTransportError("refused"), logging.WARNING, id="pinned-refusal"),
    pytest.param(lambda: httpx.ProxyError("misconfigured"), logging.ERROR, id="proxy"),
    pytest.param(lambda: TypeError("unexpected keyword argument"), logging.ERROR, id="type-error"),
    pytest.param(lambda: RuntimeError("a bug of Otari's"), logging.ERROR, id="bug"),
]


@pytest.mark.parametrize(("failure", "level"), _LOGGED_FAILURES)
def test_a_download_failure_is_logged_as_an_error_only_when_it_is_not_the_providers(
    client: TestClient,
    master_key_header: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    failure: Callable[[], Exception],
    level: int,
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/v.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200

    with (
        _logged(caplog),
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=_unreachable())),
        patch("gateway.services.inference._videos._download_output", new=AsyncMock(side_effect=failure())),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 502, response.text
    assert _level_of(caplog, "Video download failed") == level


@pytest.mark.parametrize(("failure", "level"), _LOGGED_FAILURES)
def test_a_download_failure_at_a_fresh_address_is_logged_as_an_error_only_when_it_is_not_the_providers(
    client: TestClient,
    master_key_header: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    failure: Callable[[], Exception],
    level: int,
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    done = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/stale.mp4")])
    assert _start(client, headers, done, seconds=3).status_code == 200
    fresh = _job(status="completed", seconds=3, outputs=[VideoOutput(url="https://cdn.example/fresh.mp4")])
    download = AsyncMock(side_effect=[_unreachable(), failure()])

    with (
        _logged(caplog),
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=fresh)),
        patch("gateway.services.inference._videos._download_output", new=download),
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 502, response.text
    assert download.await_count == 2
    assert _level_of(caplog, "Video download failed") == level


@pytest.mark.parametrize(("failure", "level"), _LOGGED_FAILURES)
def test_a_retrieve_failure_is_logged_as_an_error_only_when_it_is_not_the_providers(
    client: TestClient,
    master_key_header: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    failure: Callable[[], Exception],
    level: int,
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200

    with _logged(caplog), patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(side_effect=failure())):
        response = client.get(f"{API_ROOT}/videos/video_abc", headers=headers)

    assert response.status_code == 502, response.text
    assert _level_of(caplog, "Video retrieve failed") == level


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/v.mp4",
        "http://[::1]/v.mp4",
        "http://10.0.0.7/v.mp4",
    ],
)
def test_the_content_of_a_job_is_not_fetched_from_an_address_the_gateway_cannot_reach(
    client: TestClient, master_key_header: dict[str, str], url: str
) -> None:
    """A private output URL on a provider this deployment holds is refused where its address is checked."""
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200
    # The real fetch runs, and its transport is replaced, so a private destination is refused where it is checked.
    with _dialing_download(client, headers, url) as (response, _dialed):
        pass

    assert response.status_code == 502, response.text
    assert url not in response.text
    # This refusal is the transport's, and the stub is what makes it: nothing was fetched, but a connection was
    # attempted. What stops a tenant's own address being dialed at all is the tests below, which assert no attempt.


_PRIVATE_OUTPUTS = [
    "http://127.0.0.1:8080/v.mp4",
    "http://[::1]/v.mp4",
    "http://10.0.0.7/v.mp4",
    "http://169.254.169.254/latest/meta-data/",
]


@contextmanager
def _own_gateway(test_config: GatewayConfig, *, providers: dict[str, Any], private_hosts: bool) -> Iterator[TestClient]:
    """A client on a config declaring ``providers``, holding ``provider_allow_private_hosts`` as given."""
    config = test_config.model_copy(update={"providers": providers, "provider_allow_private_hosts": private_hosts})
    yield from build_test_client(config)


@pytest.fixture
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """An organization's provider key is stored encrypted, so a test that seeds one needs the key box."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@dataclass(frozen=True)
class _Organization:
    """What a test needs to act as an organization: its workspace, and the key it holds."""

    workspace_id: uuid.UUID
    key_id: uuid.UUID
    owner_id: uuid.UUID
    slug: str


def _organization_with_a_workspace(postgres_url: str, provider: str, api_base: str | None) -> _Organization:
    """An organization's workspace and its one ``provider`` key, which names ``api_base``."""

    async def seed() -> _Organization:
        engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as db:
                # The organization and workspace the migration seeds, which a boot adapts, so the seeded key is what
                # a key minted through the API lands beside.
                organization = (
                    await db.execute(select(Organization).where(col(Organization.slug) == DEFAULT_ORGANIZATION_SLUG))
                ).scalar_one()
                workspace = (
                    await db.execute(
                        select(Workspace).where(
                            col(Workspace.organization_id) == organization.id,
                            col(Workspace.name) == DEFAULT_WORKSPACE_NAME,
                        )
                    )
                ).scalar_one()
                owner = await UserRepository(db).create_local_identity(
                    full_name="Owner", active_organization_id=organization.id
                )
                await OrganizationMemberRepository(db).create_membership(
                    organization_id=organization.id, user_id=owner.id, role="owner"
                )
                key = await OrgProviderKeyService(db).create_key_for_user(
                    user=owner,
                    request=OrgProviderKeyCreateRequest(
                        provider=provider, name="primary", api_key="sk-org-1234", api_base=api_base
                    ),
                )
                await db.commit()
                # What a boot does for this database, so the seeded key reaches the workspace its job runs in.
                await refresh_org_provider_cache(db)
                return _Organization(workspace_id=workspace.id, key_id=key.id, owner_id=owner.id, slug=key.slug or "")
        finally:
            await engine.dispose()

    return asyncio.run(seed())


def _swap_org_key_for_one_with_no_endpoint(
    postgres_url: str, organization: _Organization, *, provider: str = "openai"
) -> None:
    """Move the organization's key to the provider's own endpoint, with no address of its own.

    The key is archived, which frees the provider, and a plain one is minted
    beside it, as an organization swaps an endpoint of its own for the vendor's.
    A provider only a key can serve, with no address, has no slug of its own, so
    a later call on the job reaches that key as ``openai``.
    """

    async def swap() -> None:
        engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as db:
                owner = await db.get(TenancyUser, organization.owner_id)
                assert owner is not None
                service = OrgProviderKeyService(db)
                await service.archive_key_for_user(user=owner, key_id=organization.key_id)
                replacement = await service.create_key_for_user(
                    user=owner,
                    request=OrgProviderKeyCreateRequest(provider=provider, name="plain", api_key="sk-org-9012"),
                )
                await db.commit()
                await refresh_org_provider_cache(db)
                assert replacement.slug is None
                # The job's workspace serves this provider on a key with no address now.
                assert cached_org_provider_kwargs(organization.workspace_id, provider) == {"api_key": "sk-org-9012"}
        finally:
            await engine.dispose()

    asyncio.run(swap())


@contextmanager
def _tenant_job(own: TestClient, model: str) -> Iterator[dict[str, str]]:
    """A key's job on ``model``, started and accepted, and the headers that read it."""
    master = {"Authorization": "Bearer test-master-key"}
    # The job's slug and the record's own model are both what a later read bills, so both are priced.
    for priced_as in dict.fromkeys((model, _MODEL)):
        priced = own.post(
            f"{API_ROOT}/pricing",
            json={"model_key": priced_as, "rates": {"video": {"output": {"price": 0.1, "unit": "second"}}}},
            headers=master,
        )
        assert priced.status_code == 200, priced.text
    headers = _user_key(own, master, user_id=f"tenant-{uuid.uuid4().hex[:8]}")
    started = _start(own, headers, model=model)
    assert started.status_code == 200, started.text
    yield headers


def _content(own: TestClient, headers: dict[str, str], url: str) -> Any:
    """The completed job's content at ``url``, with every connection the fetch opens recorded."""
    with _dialing_download(own, headers, url) as (response, _dialed):
        return response


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.parametrize("url", _PRIVATE_OUTPUTS)
def test_the_content_of_a_job_on_a_tenant_endpoint_is_never_dialed_privately(
    test_config: GatewayConfig, postgres_url: str, url: str
) -> None:
    """An organization key's ``api_base`` makes the provider the tenant's, so a private output is refused unfetched."""
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")

    # The deployment itself allows private hosts, which a tenant's endpoint must not inherit.
    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        with _tenant_job(own, f"{organization.slug}:sora-2") as headers:
            response = _content(own, headers, url)

    assert response.status_code == 502, response.text
    assert url not in response.text
    # A connection the stub refused would read the same 502, so nothing dialed at all is the assertion.
    assert _NoConnection.opened == []


HOSTED_NAME = "openai-eu"


@pytest.fixture
def hosted_name(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A hosted provider called ``HOSTED_NAME``, as an operator's is in this process, for the length of the test.

    Every boot of an app in this module resets the name index, so the reset keeps this name.
    """
    from gateway.services.providers import _hosted_name_index

    def remember() -> None:
        _hosted_name_index.remember_hosted_name(HOSTED_NAME, "openai")

    remember()
    monkeypatch.setattr(_hosted_name_index, "reset_hosted_name_index", remember)
    yield HOSTED_NAME


def _register_hosted_provider(own: TestClient, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Give the deployment a hosted provider called ``name``, as an operator's does, discovering one model."""

    async def discovered(_implementation: str, **_kwargs: Any) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider="openai", models=[Model(id="sora-2", object="model", created=0, owned_by="openai")]
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", discovered)
    created = own.post(
        f"{API_ROOT}/hosted-providers",
        json={"provider": "openai", "name": name, "api_key": "sk-hosted-1234", "api_base": "https://eu.example/v1"},
        headers={"Authorization": "Bearer test-master-key"},
    )
    assert created.status_code == 201, created.text


def _slug_a_key_to_a_hosted_name(postgres_url: str, organization: _Organization, *, archive: bool = False) -> str:
    """Give the organization's key the slug of a hosted provider, as a row written before the slug check would.

    The key keeps the address and the credential it was made with, which is what a
    key that spawned from a hosted provider's name has.

    ``archive`` leaves no live key answering that name, which is a key deleted
    or replaced since the job ran.

    Returns:
        The ``owner_id`` a job on this key is billed to.
    """
    account = f"slugged-owner-{uuid.uuid4().hex[:8]}"

    async def relabel() -> None:
        engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as db:
                key = await db.get(OrgProviderKey, organization.key_id)
                assert key is not None
                key.slug = HOSTED_NAME
                if archive:
                    key.archived_at = datetime.now(UTC)
                db.add(User(user_id=account))
                await db.commit()
                await refresh_org_provider_cache(db)
                if not archive:
                    assert cached_org_slug_provider(organization.workspace_id, HOSTED_NAME) is not None
                assert (
                    cached_org_provider_kwargs(organization.workspace_id, HOSTED_NAME)
                    == {
                        "api_base": "https://1.1.1.1/v1",
                        "api_key": "sk-org-1234",
                    }
                    if not archive
                    else cached_org_provider_kwargs(organization.workspace_id, HOSTED_NAME) is None
                )
        finally:
            await engine.dispose()

    asyncio.run(relabel())
    return account


async def _record_a_job_on(postgres_url: str, organization: _Organization, user_id: str, **kwargs: Any) -> None:
    """Record a job on a session of its own, as a start in the request that ran it does.

    ``async_db`` is fixture-scoped to one loop, and a request runs on the test's
    own, so the write gets an engine of its own.
    """
    engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            await _record_a_job(UnitOfWork(db), organization, user_id, **kwargs)
            await db.commit()
    finally:
        await engine.dispose()


async def _record_a_job(
    uow: UnitOfWork,
    organization: _Organization,
    user_id: str,
    *,
    on_tenant_credential: bool,
    provider: str = HOSTED_NAME,
) -> None:
    """Keep the job's record as a start on the organization's key wrote it, in the caller's transaction."""

    async def no_usage(_usage: Any) -> None:
        return None

    async def fold_spend(_user: str, _cost: Decimal) -> None:
        return None

    await VideoJobService(
        uow,
        VideoJobRepository(uow),
        usage=SimpleNamespace(record=no_usage, recorded=no_usage),
        fold_spend=fold_spend,
        # No rate is asked for by a job that is only being recorded.
        rate=AsyncMock(),
    ).record(
        video_id="video_abc",
        provider=provider,
        model="sora-2",
        user_id=user_id,
        api_key_id=None,
        workspace_id=organization.workspace_id,
        seconds=None,
        counts_toward_budget=True,
        resolution=None,
        aspect_ratio=None,
        input_video=None,
        generate_audio=None,
        created_at=datetime.now(UTC),
        deployment_paid=False,
        on_tenant_credential=on_tenant_credential,
    )


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.usefixtures("hosted_name")
def test_a_job_recorded_on_a_key_named_after_a_hosted_provider_keeps_its_outputs_public(
    test_config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job whose record says an organization's key ran it is never read as the deployment's own provider.

    The key's slug is a hosted provider's name, which the selector resolves to the
    key, and the provider's name reads as a hosted one. The record is what decides,
    and it says the organization ran the job.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")
    user_id = _slug_a_key_to_a_hosted_name(postgres_url, organization)
    asyncio.run(_record_a_job_on(postgres_url, organization, user_id, on_tenant_credential=True, provider=HOSTED_NAME))

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        _register_hosted_provider(own, monkeypatch, HOSTED_NAME)
        master = {"Authorization": "Bearer test-master-key"}
        priced = own.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": f"{HOSTED_NAME}:sora-2",
                "rates": {"video": {"output": {"price": 0.1, "unit": "second"}}},
            },
            headers=master,
        )
        assert priced.status_code == 200, priced.text
        # The record already names its user, so this key reads that user's job.
        budget = own.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
        assert budget.status_code == 200, budget.text
        created = own.post(
            f"{API_ROOT}/keys",
            json={"key_name": "tenant", "user_id": user_id, "budget_id": budget.json()["budget_id"]},
            headers=master,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert private not in response.text
    # The gateway allows private hosts, so the record is the only thing that says not to.
    assert test_config.provider_allow_private_hosts is True


@pytest.mark.usefixtures("_secret_key")
def test_a_job_recorded_on_an_organizations_key_stays_strict_after_that_key_is_gone(
    test_config: GatewayConfig, postgres_url: str
) -> None:
    """The record outlives the key: a job it says ran on an organization's key is not read privately once it is gone.

    The API requires the address and the API key together on creation, so this
    writes the record a start on an organization's key keeps: the provider an
    organization can key, and the job marked as having run on one, with the key
    since deleted.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", None)

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        master = {"Authorization": "Bearer test-master-key"}
        _per_second(own, master)
        headers = _user_key(own, master)
        asyncio.run(_record_a_job_on(postgres_url, organization, _OWNER, on_tenant_credential=True, provider="openai"))
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert private not in response.text
    assert _NoConnection.opened == []


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.usefixtures("hosted_name")
def test_a_job_with_no_recorded_credential_on_a_slug_matching_a_hosted_name_keeps_its_outputs_public(
    test_config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record from before the decision was kept reads the key that still names a hosted provider's name.

    Both resolvers try a slug before a hosted name, so this job ran on the
    organization's endpoint. A record that does not say so is read the same way,
    and nothing private is dialed.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")
    user_id = _slug_a_key_to_a_hosted_name(postgres_url, organization)

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        _register_hosted_provider(own, monkeypatch, HOSTED_NAME)
        master = {"Authorization": "Bearer test-master-key"}
        priced = own.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": f"{HOSTED_NAME}:sora-2",
                "rates": {"video": {"output": {"price": 0.1, "unit": "second"}}},
            },
            headers=master,
        )
        assert priced.status_code == 200, priced.text
        asyncio.run(
            _record_a_job_on(postgres_url, organization, user_id, on_tenant_credential=None, provider=HOSTED_NAME)
        )
        budget = own.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
        assert budget.status_code == 200, budget.text
        created = own.post(
            f"{API_ROOT}/keys",
            json={"key_name": "tenant", "user_id": user_id, "budget_id": budget.json()["budget_id"]},
            headers=master,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert private not in response.text
    assert _NoConnection.opened == []


@pytest.mark.usefixtures("_secret_key")
def test_a_tenants_key_replaced_by_one_with_no_endpoint_still_keeps_its_output_strict(
    test_config: GatewayConfig, postgres_url: str
) -> None:
    """A job saved through a tenant endpoint stays strict once the organization keys that provider without one.

    The record is one from before the decision was kept, so it holds no flag. Its
    saved address is the endpoint's, and the archived key is what still says so.
    """
    # A provider the shared configuration does not declare, since one it does is the deployment's however it is keyed.
    organization = _organization_with_a_workspace(postgres_url, "deepinfra", "https://1.1.1.1/v1")

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        master = {"Authorization": "Bearer test-master-key"}
        _per_second(own, master)
        headers = _user_key(own, master)
        asyncio.run(
            _record_a_job_on(postgres_url, organization, _OWNER, on_tenant_credential=None, provider="deepinfra")
        )
        _swap_org_key_for_one_with_no_endpoint(postgres_url, organization, provider="deepinfra")
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert private not in response.text
    assert _NoConnection.opened == []


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.usefixtures("hosted_name")
def test_a_job_with_no_recorded_credential_reads_nothing_privately_after_its_slugged_key_is_archived(
    test_config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record from before the decision was kept, whose key an organization since deleted, is still its own.

    The key is the only thing that says the job ran on an organization's endpoint,
    since its name is also a hosted provider's, and it is archived. Nothing live
    names that provider, so a read that only looked at live keys would call it the
    deployment's.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")
    user_id = _slug_a_key_to_a_hosted_name(postgres_url, organization, archive=True)
    asyncio.run(_record_a_job_on(postgres_url, organization, user_id, on_tenant_credential=None, provider=HOSTED_NAME))

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        _register_hosted_provider(own, monkeypatch, HOSTED_NAME)
        master = {"Authorization": "Bearer test-master-key"}
        budget = own.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
        assert budget.status_code == 200, budget.text
        created = own.post(
            f"{API_ROOT}/keys",
            json={"key_name": "tenant", "user_id": user_id, "budget_id": budget.json()["budget_id"]},
            headers=master,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert private not in response.text
    assert _NoConnection.opened == []


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.usefixtures("hosted_name")
def test_a_job_started_on_a_slug_matching_a_hosted_name_records_an_organization_credential(
    test_config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creation records the decision from the same order the resolver serves by, a slug before a hosted name.

    The selector hands the job to the key the slug names, so the record says an
    organization's credential ran it, not the hosted provider that reads the same.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")
    user_id = _slug_a_key_to_a_hosted_name(postgres_url, organization)

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        _register_hosted_provider(own, monkeypatch, HOSTED_NAME)
        master = {"Authorization": "Bearer test-master-key"}
        priced = own.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": f"{HOSTED_NAME}:sora-2",
                "rates": {"video": {"output": {"price": 0.1, "unit": "second"}}},
            },
            headers=master,
        )
        assert priced.status_code == 200, priced.text
        budget = own.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
        created = own.post(
            f"{API_ROOT}/keys",
            json={"key_name": "tenant", "user_id": user_id, "budget_id": budget.json()["budget_id"]},
            headers=master,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        with (
            patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=_job())),
            patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
        ):
            started = own.post(
                f"{API_ROOT}/videos", json={"model": f"{HOSTED_NAME}:sora-2", "prompt": "a cat"}, headers=headers
            )
        assert started.status_code == 200, started.text

    print("PROBE-REC", asyncio.run(_recorded_credentials(postgres_url)), flush=True)
    assert asyncio.run(_recorded_credentials(postgres_url)) == [True]


async def _recorded_credentials(postgres_url: str) -> list[Any]:
    engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            rows = (await db.execute(select(VideoJobRecord))).scalars().all()
            return [row.on_tenant_credential for row in rows]
    finally:
        await engine.dispose()


@pytest.mark.usefixtures("_secret_key")
@pytest.mark.usefixtures("hosted_name")
def test_a_job_with_no_recorded_credential_stays_public_after_its_key_is_deleted(
    test_config: GatewayConfig, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting the key leaves nothing to look up, so a record with no decision is read from its provider alone.

    The provider is a hosted provider's name only, which an organization may still
    key, so the job is the organization's and its saved address stays public.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", "https://1.1.1.1/v1")
    user_id = _slug_a_key_to_a_hosted_name(postgres_url, organization)
    _delete_org_key(postgres_url, organization)
    asyncio.run(_record_a_job_on(postgres_url, organization, user_id, on_tenant_credential=None, provider=HOSTED_NAME))

    with _own_gateway(test_config, providers={}, private_hosts=True) as own:
        _register_hosted_provider(own, monkeypatch, HOSTED_NAME)
        master = {"Authorization": "Bearer test-master-key"}
        budget = own.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
        created = own.post(
            f"{API_ROOT}/keys",
            json={"key_name": "tenant", "user_id": user_id, "budget_id": budget.json()["budget_id"]},
            headers=master,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    assert _NoConnection.opened == []


def _delete_org_key(postgres_url: str, organization: _Organization) -> None:
    """Archive the organization's key and delete its row, as an organization removing it for good does."""

    async def delete() -> None:
        engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as db:
                owner = await db.get(TenancyUser, organization.owner_id)
                assert owner is not None
                service = OrgProviderKeyService(db)
                await service.archive_key_for_user(user=owner, key_id=organization.key_id)
                await service.delete_key_for_user(user=owner, key_id=organization.key_id)
                await refresh_org_provider_cache(db)
                assert await db.get(OrgProviderKey, organization.key_id) is None
        finally:
            await engine.dispose()

    asyncio.run(delete())


@pytest.mark.usefixtures("_secret_key")
def test_a_job_with_no_recorded_credential_on_a_configured_instance_still_dials_its_private_address(
    test_config: GatewayConfig, postgres_url: str
) -> None:
    """A record with no decision on a provider the deployment declares is the deployment's, so it keeps the setting.

    The instance is keyed by an organization too, which is why an older rule would
    have called this job the organization's. The record is what the read goes by.
    """
    organization = _organization_with_a_workspace(postgres_url, "openai", None)

    with _own_gateway(test_config, providers={"openai": {"api_key": "sk-openai"}}, private_hosts=True) as own:
        master = {"Authorization": "Bearer test-master-key"}
        headers = _user_key(own, master)
        asyncio.run(_record_a_job_on(postgres_url, organization, _OWNER, on_tenant_credential=None, provider="openai"))
        private = "http://10.0.0.7/v.mp4"
        with _dialing_download(own, headers, private) as (response, _dialed):
            pass

    assert response.status_code == 502, response.text
    # Only the refused connection keeps this a 502: it was dialed, which is what the deployment's setting allows.
    assert _NoConnection.opened == [private]


@pytest.mark.usefixtures("_secret_key", "hosted_name")
def test_a_key_cannot_be_named_after_a_hosted_provider(postgres_url: str) -> None:
    """A slug a hosted provider answers to is refused where the key is created, so the selector never meets one."""

    async def attempt() -> str:
        engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as db:
                organization = (
                    await db.execute(select(Organization).where(col(Organization.slug) == DEFAULT_ORGANIZATION_SLUG))
                ).scalar_one()
                owner = await UserRepository(db).create_local_identity(
                    full_name="Owner", active_organization_id=organization.id
                )
                await OrganizationMemberRepository(db).create_membership(
                    organization_id=organization.id, user_id=owner.id, role="owner"
                )
                with pytest.raises(OrgProviderKeyInvalidSlugError) as refused:
                    await OrgProviderKeyService(db).create_key_for_user(
                        user=owner,
                        request=OrgProviderKeyCreateRequest(
                            provider="openai",
                            name="hosted",
                            api_key="sk-org-1234",
                            api_base="https://1.1.1.1/v1",
                            slug=HOSTED_NAME,
                        ),
                    )
                return str(refused.value)
        finally:
            await engine.dispose()

    assert "names a hosted provider" in asyncio.run(attempt())


def test_the_content_of_a_job_on_the_deployments_own_provider_is_dialed_privately_with_private_hosts_on(
    test_config: GatewayConfig,
) -> None:
    """An operator-configured provider follows ``provider_allow_private_hosts``: with it on, a private URL is dialed."""
    with _own_gateway(test_config, providers={"openai": {"api_key": "sk-openai"}}, private_hosts=True) as own:
        with _tenant_job(own, _MODEL) as headers:
            response = _content(own, headers, "http://10.0.0.7/v.mp4")

    assert response.status_code == 502, response.text
    # Only the connection the stub refused keeps this a 502; it is made, which is what the operator's setting allows.
    assert _NoConnection.opened == [httpx.URL("http://10.0.0.7/v.mp4")]


def test_the_content_of_a_job_on_the_deployments_own_provider_is_refused_privately_with_private_hosts_off(
    test_config: GatewayConfig,
) -> None:
    with _own_gateway(test_config, providers={"openai": {"api_key": "sk-openai"}}, private_hosts=False) as own:
        with _tenant_job(own, _MODEL) as headers:
            response = _content(own, headers, "http://10.0.0.7/v.mp4")

    assert response.status_code == 502, response.text
    assert _NoConnection.opened == []


@pytest.mark.parametrize("job_status", ["queued", "in_progress", "failed"])
def test_the_content_of_a_job_that_has_not_completed_is_a_409(
    client: TestClient, master_key_header: dict[str, str], job_status: str
) -> None:
    _per_second(client, master_key_header)
    headers = _user_key(client, master_key_header)
    assert _start(client, headers).status_code == 200

    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=_job(status=job_status))),
        patch("gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock()) as fetched,
    ):
        response = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert response.status_code == 409, response.text
    assert f"status: {job_status}" in response.json()["detail"]
    fetched.assert_not_awaited()


# ---------------------------------------------------------------------------
# Listing jobs
# ---------------------------------------------------------------------------


def test_a_key_lists_its_own_jobs_and_the_master_key_every_job(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    owner = _user_key(client, master_key_header)
    other = _user_key(client, master_key_header, _OTHER)
    assert _start(client, owner, _job(id="video_1")).status_code == 200
    assert _start(client, other, _job(id="video_2")).status_code == 200
    assert _start(client, owner, _job(id="video_3"), seconds=4).status_code == 200

    mine = client.get(f"{API_ROOT}/videos", headers=owner).json()
    everything = client.get(f"{API_ROOT}/videos", headers=master_key_header).json()
    newest = client.get(f"{API_ROOT}/videos?limit=1", headers=master_key_header).json()

    assert mine["object"] == "list"
    assert [job["id"] for job in mine["data"]] == ["video_3", "video_1"]
    assert mine["data"][0] == {
        "id": "video_3",
        "object": "video",
        "model": "sora-2",
        "provider": "openai",
        "created_at": mine["data"][0]["created_at"],
        "seconds": 4,
        "billed": False,
    }
    assert {job["id"] for job in everything["data"]} == {"video_1", "video_2", "video_3"}
    assert [job["id"] for job in newest["data"]] == ["video_3"]


# ---------------------------------------------------------------------------
# A service key names its end users
# ---------------------------------------------------------------------------


def _service_key(client: TestClient, headers: dict[str, str], *, budget: float) -> tuple[str, dict[str, str]]:
    """A service key for ``_OWNER``, billing the end users it names on a budget of their own."""
    budget_row = client.post(f"{API_ROOT}/budgets", json={"max_budget": budget}, headers=headers)
    assert budget_row.status_code == 200, budget_row.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "key_name": "svc-videos",
            "user_id": _OWNER,
            "is_service_key": True,
            "end_user_budget_id": budget_row.json()["budget_id"],
        },
        headers=headers,
    )
    assert key.status_code == 200, key.text
    return str(budget_row.json()["budget_id"]), {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def test_a_service_keys_video_is_reserved_against_the_end_user_it_names(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    end_user_budget, headers = _service_key(client, master_key_header, budget=1.0)

    with held_reservations() as held:
        response = _start(client, headers, seconds=4, user="customer-1")

    assert response.status_code == 200, response.text
    assert response.headers["Otari-End-User-Budget"] == end_user_budget
    assert held == [Decimal("0.4")]
    (row,) = _rows(db_session_factory, "/v1/videos", expected=1)
    assert row.user_id != _OWNER
    with db_session_factory() as db:
        end_user = db.query(User).filter(User.user_id == row.user_id).one()
        assert (end_user.parent_user_id, end_user.budget_id) == (_OWNER, end_user_budget)


def test_an_end_user_budget_refuses_a_video_it_cannot_pay_for(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    end_user_budget, headers = _service_key(client, master_key_header, budget=0.5)
    job = _job()

    with (
        patch("gateway.api.routes.videos.avideo_generation", new=AsyncMock(return_value=job)) as started,
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(
            f"{API_ROOT}/videos",
            json={"model": _MODEL, "prompt": "a cat", "user": "customer-1"},
            headers=headers,
        )

    assert response.status_code == 403, response.text
    assert response.headers["Otari-Error-Code"] == "budget_exceeded"
    assert response.headers["Otari-End-User-Budget"] == end_user_budget
    assert "budget" in response.json()["detail"].lower()
    started.assert_not_awaited()


def test_a_video_that_names_an_end_user_budget_without_an_end_user_is_refused(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _per_second(client, master_key_header)
    end_user_budget, headers = _service_key(client, master_key_header, budget=1.0)

    response = client.post(
        f"{API_ROOT}/videos",
        json={"model": _MODEL, "prompt": "a cat"},
        headers={**headers, "Otari-End-User-Budget": end_user_budget},
    )

    assert response.status_code == 400, response.text
    assert "Otari-End-User-Budget" in response.json()["detail"]


def test_a_service_key_reads_the_job_it_started_for_an_end_user_and_bills_that_end_user(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    _per_second(client, master_key_header)
    _, headers = _service_key(client, master_key_header, budget=1.0)
    other_budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 1.0}, headers=master_key_header)
    assert other_budget.status_code == 200, other_budget.text
    other = client.post(
        f"{API_ROOT}/keys",
        json={
            "key_name": "svc-other",
            "user_id": _OTHER,
            "is_service_key": True,
            "end_user_budget_id": other_budget.json()["budget_id"],
        },
        headers=master_key_header,
    )
    assert other.status_code == 200, other.text
    other_headers = {API_KEY_HEADER: f"Bearer {other.json()['key']}"}
    assert _start(client, headers, seconds=3, user="customer-1").status_code == 200
    (started,) = _rows(db_session_factory, "/v1/videos", expected=1)
    end_user_id = started.user_id
    assert end_user_id != _OWNER

    running = _read(client, headers, _job(status="in_progress"))
    listed = client.get(f"{API_ROOT}/videos", headers=headers)
    foreign = _read(client, other_headers, _job(status="in_progress"))
    output = VideoOutput(url="https://cdn.example/v.mp4", mime_type="video/mp4")
    done = _job(status="completed", seconds=3, outputs=[output])
    with (
        patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=done)),
        patch("gateway.api.routes.videos.VideoJobService.download_output", new=AsyncMock(return_value=b"mp4")),
    ):
        content = client.get(f"{API_ROOT}/videos/video_abc/content", headers=headers)

    assert running.status_code == 200, running.text
    assert [job["id"] for job in listed.json()["data"]] == ["video_abc"]
    assert foreign.status_code == 404, foreign.text
    assert content.status_code == 200, content.text
    (row,) = _rows(db_session_factory, "/v1/videos/completed", expected=1)
    assert (row.user_id, row.cost) == (end_user_id, Decimal("0.3"))
    assert _spend(client, master_key_header) == (0.0, 0.0)


def test_a_service_key_lists_the_jobs_of_a_large_end_user_population(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The owner's end users filter as a subquery, so their count never becomes statement parameters."""
    _per_second(client, master_key_header)
    _, headers = _service_key(client, master_key_header, budget=1.0)
    assert _start(client, headers, user="customer-1").status_code == 200
    assert _rows(db_session_factory, "/v1/videos", expected=1)
    # More than PostgreSQL takes bind parameters in one statement.
    with db_session_factory() as db:
        db.add_all(
            User(user_id=f"end-user-{index}", parent_user_id=_OWNER, external_id=f"customer-{index}")
            for index in range(2, 40_002)
        )
        db.commit()

    listed = client.get(f"{API_ROOT}/videos", headers=headers)

    assert listed.status_code == 200, listed.text
    assert [job["id"] for job in listed.json()["data"]] == ["video_abc"]
