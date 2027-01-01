from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT
from gateway.services.budgets import period_window

from .conftest import MODEL_NAME


def test_a_rolling_period_ends_a_duration_after_it_starts() -> None:
    """The rolling half of the one derivation both planes now share.

    ``calculate_next_reset`` used to own this and read only a duration, which is
    why a calendar-aligned budget never reset: every caller of it was blind to
    the other cadence. `period_window` answers for both.
    """
    start = datetime(2025, 10, 1, 0, 0, 0, tzinfo=UTC)

    assert period_window(start, duration=86400, alignment=None) == (
        start,
        datetime(2025, 10, 2, 0, 0, 0, tzinfo=UTC),
    )
    assert period_window(start, duration=604800, alignment=None) == (
        start,
        datetime(2025, 10, 8, 0, 0, 0, tzinfo=UTC),
    )
    assert period_window(start, duration=60, alignment=None) == (
        start,
        datetime(2025, 10, 1, 0, 1, 0, tzinfo=UTC),
    )
    # No cadence at all is a budget that never refills, not a zero-length window.
    assert period_window(start, duration=None, alignment=None) is None


def test_create_budget_with_duration_sec(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test creating a budget with duration in seconds."""
    response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100.0, "budget_duration_sec": 86400},
        headers=master_key_header,
    )
    assert response.status_code == 200, f"Response: {response.json()}"
    data = response.json()
    assert data["max_budget"] == 100.0
    assert data["budget_duration_sec"] == 86400


def test_user_with_budget_gets_reset_fields_set(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that creating a user with a budget sets budget tracking fields."""
    budget_response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 50.0, "budget_duration_sec": 604800},
        headers=master_key_header,
    )
    budget_id = budget_response.json()["budget_id"]

    response = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user-1", "budget_id": budget_id},
        headers=master_key_header,
    )

    assert response.status_code == 200, f"Response: {response.json()}"
    data = response.json()
    assert data["budget_id"] == budget_id
    assert data["budget_started_at"] is not None
    assert data["next_budget_reset_at"] is not None


def test_updating_user_budget_sets_reset_fields(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that updating a user's budget sets budget tracking fields."""
    budget_response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 75.0, "budget_duration_sec": 86400},
        headers=master_key_header,
    )
    budget_id = budget_response.json()["budget_id"]

    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user-1"},
        headers=master_key_header,
    )

    response = client.patch(
        f"{API_ROOT}/users/test-user-1",
        json={"budget_id": budget_id},
        headers=master_key_header,
    )

    assert response.status_code == 200, f"Response: {response.json()}"
    data = response.json()
    assert data["budget_started_at"] is not None
    assert data["next_budget_reset_at"] is not None


def test_budget_without_duration_no_reset(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that budgets without duration don't set reset schedules."""
    budget_response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100.0},
        headers=master_key_header,
    )
    budget_id = budget_response.json()["budget_id"]

    response = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user-1", "budget_id": budget_id},
        headers=master_key_header,
    )

    assert response.status_code == 200, f"Response: {response.json()}"
    data = response.json()
    assert data["budget_started_at"] is not None
    assert data["next_budget_reset_at"] is None


def test_nonexistent_budget_returns_404(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that assigning a nonexistent budget returns 404."""
    response = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user-1", "budget_id": "nonexistent-budget"},
        headers=master_key_header,
    )

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_budget_actually_resets_when_duration_passes(
    client: TestClient,
    master_key_header: dict[str, str],
    test_messages: list[dict[str, str]],
) -> None:
    """Test that budget actually resets when duration passes - THE CRITICAL TEST."""
    completion = ChatCompletion(
        id="chatcmpl-reset",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    budget_response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100.0, "budget_duration_sec": 60},
        headers=master_key_header,
    )
    budget_id = budget_response.json()["budget_id"]

    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL_NAME,
            "input_price_per_million": 2.5,
            "output_price_per_million": 10.0,
        },
        headers=master_key_header,
    )

    initial_time = datetime(2025, 10, 1, 12, 0, 0, tzinfo=UTC)

    with patch("gateway.api.routes.users.datetime") as mock_datetime:
        mock_datetime.now.return_value = initial_time

        client.post(
            f"{API_ROOT}/users",
            json={"user_id": "test-user-1", "budget_id": budget_id},
            headers=master_key_header,
        )

    user_response = client.get(f"{API_ROOT}/users/test-user-1", headers=master_key_header)
    assert user_response.status_code == 200
    user_data = user_response.json()
    assert user_data["spend"] == 0.0

    with patch("gateway.services.budgets._reservations.datetime") as mock_datetime_budget:
        mock_datetime_budget.now.return_value = initial_time

        with patch("gateway.api.routes._pipeline.datetime") as mock_datetime_chat:
            mock_datetime_chat.now.return_value = initial_time

            with patch("gateway.api.routes.chat.acompletion", return_value=completion):
                response = client.post(
                    f"{API_ROOT}/chat/completions",
                    json={
                        "model": MODEL_NAME,
                        "messages": test_messages,
                        "user": "test-user-1",
                    },
                    headers=master_key_header,
                )

    assert response.status_code == 200, f"Response: {response.json()}"

    user_response = client.get(f"{API_ROOT}/users/test-user-1", headers=master_key_header)
    user_data = user_response.json()
    spend_before_reset = user_data["spend"]
    # 1000 tokens at $2.50 and 500 at $10, per million.
    assert spend_before_reset == pytest.approx(0.0075)

    time_after_reset = initial_time + timedelta(seconds=61)

    with patch("gateway.services.budgets._reservations.datetime") as mock_datetime_budget:
        mock_datetime_budget.now.return_value = time_after_reset

        with patch("gateway.api.routes._pipeline.datetime") as mock_datetime_chat:
            mock_datetime_chat.now.return_value = time_after_reset

            with patch("gateway.api.routes.chat.acompletion", return_value=completion):
                response = client.post(
                    f"{API_ROOT}/chat/completions",
                    json={
                        "model": MODEL_NAME,
                        "messages": test_messages,
                        "user": "test-user-1",
                    },
                    headers=master_key_header,
                )

    assert response.status_code == 200, f"Response: {response.json()}"

    user_response = client.get(f"{API_ROOT}/users/test-user-1", headers=master_key_header)
    user_data = user_response.json()
    spend_after_reset = user_data["spend"]

    assert spend_after_reset == pytest.approx(spend_before_reset)


def test_per_user_reset_schedules_with_actual_reset(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that users on the same budget reset on independent schedules."""
    budget_response = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100.0, "budget_duration_sec": 604800},
        headers=master_key_header,
    )
    budget_id = budget_response.json()["budget_id"]

    user_a_time = datetime(2025, 10, 1, 0, 0, 0, tzinfo=UTC)
    user_b_time = datetime(2025, 10, 2, 0, 0, 0, tzinfo=UTC)

    with patch("gateway.api.routes.users.datetime") as mock_datetime:
        mock_datetime.now.return_value = user_a_time

        response_a = client.post(
            f"{API_ROOT}/users",
            json={"user_id": "user-a", "budget_id": budget_id},
            headers=master_key_header,
        )

    with patch("gateway.api.routes.users.datetime") as mock_datetime:
        mock_datetime.now.return_value = user_b_time

        response_b = client.post(
            f"{API_ROOT}/users",
            json={"user_id": "user-b", "budget_id": budget_id},
            headers=master_key_header,
        )

    assert response_a.status_code == 200
    assert response_b.status_code == 200

    user_a_data = response_a.json()
    user_b_data = response_b.json()

    reset_a = datetime.fromisoformat(user_a_data["next_budget_reset_at"]).replace(tzinfo=UTC)
    reset_b = datetime.fromisoformat(user_b_data["next_budget_reset_at"]).replace(tzinfo=UTC)

    assert reset_a == user_a_time + timedelta(seconds=604800)
    assert reset_b == user_b_time + timedelta(seconds=604800)
    assert reset_b > reset_a
