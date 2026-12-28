"""A service key bills the end users it names, each under a budget of its own.

The end user's budget and the key's own ceiling (the pool) are both checked on
every request, and a key can only ever reach end users of its own user.
"""

from typing import Any
from unittest.mock import patch

from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.budgets import SCOPE_API_TOKEN, Budget, ScopedBudget
from gateway.models.tenancy import Organization
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.rate_limit import UserRateLimiter

from .conftest import MODEL_NAME


async def _mock_acompletion(**_kwargs: Any) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-x",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _chat(client: TestClient, headers: dict[str, str], user: str | None) -> Any:
    body: dict[str, Any] = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}]}
    if user is not None:
        body["user"] = user
    with patch("gateway.api.routes.chat.acompletion") as mock:
        mock.side_effect = _mock_acompletion
        return client.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)


def _budget(client: TestClient, master_key_header: dict[str, str], *, request_limit: int) -> str:
    response = client.post(
        f"{API_ROOT}/budgets",
        json={"request_limit": request_limit, "budget_duration_sec": 86400},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    return str(response.json()["budget_id"])


def _service_key(
    client: TestClient, master_key_header: dict[str, str], owner: str, **settings: Any
) -> tuple[str, dict[str, str]]:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 1.0, "output_price_per_million": 1.0},
        headers=master_key_header,
    )
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": owner, "user_id": owner, "is_service_key": True, **settings},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    return str(response.json()["id"]), {API_KEY_HEADER: f"Bearer {response.json()['key']}"}


def _end_user(db_session: Session, owner: str, external_id: str) -> User | None:
    db_session.expire_all()
    return db_session.query(User).filter(User.parent_user_id == owner, User.external_id == external_id).one_or_none()


def test_an_end_user_is_created_on_first_use_and_billed(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    budget_id = _budget(client, master_key_header, request_limit=5)
    _, headers = _service_key(client, master_key_header, "svc", end_user_budget_id=budget_id)

    assert _chat(client, headers, "alice").status_code == 200
    assert _chat(client, headers, "alice").status_code == 200

    alice = _end_user(db_session, "svc", "alice")
    assert alice is not None
    assert alice.user_id != "alice"
    assert alice.budget_id == budget_id
    assert alice.next_budget_reset_at is not None
    assert alice.current_requests == 2
    owner = db_session.query(User).filter(User.user_id == "svc").one()
    assert owner.current_requests == 0
    rows = db_session.query(UsageLog).filter(UsageLog.user_id == alice.user_id).all()
    assert len(rows) == 2


def test_each_end_user_is_held_to_a_budget_of_its_own(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    budget_id = _budget(client, master_key_header, request_limit=1)
    _, headers = _service_key(client, master_key_header, "svc", end_user_budget_id=budget_id)

    assert _chat(client, headers, "alice").status_code == 200
    assert _chat(client, headers, "alice").status_code == 403
    assert _chat(client, headers, "bob").status_code == 200


def test_the_keys_own_ceiling_pools_every_end_user(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    pool_budget_id = _budget(client, master_key_header, request_limit=2)
    key_id, headers = _service_key(client, master_key_header, "svc")
    db_session.add(ScopedBudget(scope_type=SCOPE_API_TOKEN, scope_id=key_id, budget_id=pool_budget_id))
    db_session.commit()

    assert _chat(client, headers, "alice").status_code == 200
    assert _chat(client, headers, "bob").status_code == 200
    assert _chat(client, headers, "carol").status_code == 403


def test_end_users_belong_to_the_keys_owner(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Two services naming the same end user get two rows, and naming another service's user reaches none of theirs."""
    _, svc_a = _service_key(client, master_key_header, "svc-a")
    _, svc_b = _service_key(client, master_key_header, "svc-b")

    assert _chat(client, svc_a, "alice").status_code == 200
    assert _chat(client, svc_b, "alice").status_code == 200
    assert _chat(client, svc_a, "svc-b").status_code == 200

    alice_a = _end_user(db_session, "svc-a", "alice")
    alice_b = _end_user(db_session, "svc-b", "alice")
    assert alice_a is not None and alice_b is not None
    assert alice_a.user_id != alice_b.user_id
    assert _end_user(db_session, "svc-a", "svc-b") is not None
    other_owner = db_session.query(User).filter(User.user_id == "svc-b").one()
    assert other_owner.current_requests == 0


def test_naming_its_own_user_bills_the_owner(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    _, headers = _service_key(client, master_key_header, "svc")

    assert _chat(client, headers, "svc").status_code == 200
    assert _chat(client, headers, None).status_code == 200

    db_session.expire_all()
    assert db_session.query(User).filter(User.parent_user_id == "svc").count() == 0
    assert db_session.query(UsageLog).filter(UsageLog.user_id == "svc").count() == 2


def test_end_users_share_their_owners_rate_limit_and_a_limited_one_is_not_created(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """The limit is checked before an end user is created, so it bounds how fast a key adds them."""
    _, headers = _service_key(client, master_key_header, "svc")
    client.app.state.rate_limiter = UserRateLimiter(InMemoryRateLimitStore(), 2)  # type: ignore[attr-defined]

    assert _chat(client, headers, "alice").status_code == 200
    assert _chat(client, headers, "bob").status_code == 200
    assert _chat(client, headers, "carol").status_code == 429
    assert _end_user(db_session, "svc", "carol") is None


def test_a_blocked_owner_stops_its_end_users(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    _, headers = _service_key(client, master_key_header, "svc")
    assert _chat(client, headers, "alice").status_code == 200

    blocked = client.patch(f"{API_ROOT}/users/svc", json={"blocked": True}, headers=master_key_header)
    assert blocked.status_code == 200, blocked.text

    assert _chat(client, headers, "alice").status_code == 403


def test_an_overlong_end_user_id_is_refused(client: TestClient, master_key_header: dict[str, str]) -> None:
    _, headers = _service_key(client, master_key_header, "svc")

    assert _chat(client, headers, "x" * 257).status_code == 400


def test_a_key_that_is_not_a_service_key_still_cannot_name_a_user(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    response = client.post(f"{API_ROOT}/keys", json={"user_id": "plain"}, headers=master_key_header)
    headers = {API_KEY_HEADER: f"Bearer {response.json()['key']}"}

    assert _chat(client, headers, "alice").status_code == 403
    assert _end_user(db_session, "plain", "alice") is None


def test_the_service_key_settings_round_trip(client: TestClient, master_key_header: dict[str, str]) -> None:
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "plain"}, headers=master_key_header)
    assert created.status_code == 200
    assert created.json()["is_service_key"] is False
    assert created.json()["end_user_budget_id"] is None

    budget_id = _budget(client, master_key_header, request_limit=1)
    key_id = created.json()["id"]
    updated = client.patch(
        f"{API_ROOT}/keys/{key_id}",
        json={"is_service_key": True, "end_user_budget_id": budget_id},
        headers=master_key_header,
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["is_service_key"] is True
    assert updated.json()["end_user_budget_id"] == budget_id

    cleared = client.patch(f"{API_ROOT}/keys/{key_id}", json={"end_user_budget_id": None}, headers=master_key_header)
    assert cleared.json()["end_user_budget_id"] is None
    assert cleared.json()["is_service_key"] is True


def test_an_unknown_end_user_budget_is_refused(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/keys",
        json={"is_service_key": True, "end_user_budget_id": "no-such-budget"},
        headers=master_key_header,
    )
    assert response.status_code == 404


def test_a_deleted_end_user_comes_back_with_what_it_spent(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Deleting an end user cannot be used to clear its budget."""
    budget_id = _budget(client, master_key_header, request_limit=1)
    _, headers = _service_key(client, master_key_header, "svc", end_user_budget_id=budget_id)
    assert _chat(client, headers, "alice").status_code == 200
    alice = _end_user(db_session, "svc", "alice")
    assert alice is not None

    deleted = client.delete(f"{API_ROOT}/users/{alice.user_id}", headers=master_key_header)
    assert deleted.status_code in (200, 204), deleted.text

    assert _chat(client, headers, "alice").status_code == 403
    revived = _end_user(db_session, "svc", "alice")
    assert revived is not None
    assert revived.user_id == alice.user_id
    assert revived.deleted_at is None


def test_a_tenants_budget_cannot_cap_end_users(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """An end user is a deployment user, so only a deployment budget may cap it."""
    organization_id = db_session.query(col(Organization.id)).first()
    assert organization_id is not None
    tenant_budget = Budget(request_limit=1, organization_id=organization_id[0])
    db_session.add(tenant_budget)
    db_session.commit()

    created = client.post(
        f"{API_ROOT}/keys",
        json={"is_service_key": True, "end_user_budget_id": tenant_budget.budget_id},
        headers=master_key_header,
    )
    assert created.status_code == 404
    assert created.json()["detail"] == f"Budget with id '{tenant_budget.budget_id}' not found"


def test_an_unknown_end_user_budget_is_refused_on_update_and_leaves_the_key_alone(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    key_id, _ = _service_key(client, master_key_header, "svc")

    refused = client.patch(
        f"{API_ROOT}/keys/{key_id}",
        json={"key_name": "renamed", "end_user_budget_id": "no-such-budget"},
        headers=master_key_header,
    )
    assert refused.status_code == 404

    fetched = client.get(f"{API_ROOT}/keys/{key_id}", headers=master_key_header)
    assert fetched.json()["key_name"] == "svc"
    assert fetched.json()["end_user_budget_id"] is None


def test_an_end_user_refused_by_its_budget_gets_a_stable_code_and_its_budget(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    budget_id = _budget(client, master_key_header, request_limit=1)
    _, headers = _service_key(client, master_key_header, "svc-code", end_user_budget_id=budget_id)

    assert _chat(client, headers, "carol").status_code == 200
    refused = _chat(client, headers, "carol")

    assert refused.status_code == 403
    assert refused.headers["Otari-Error-Code"] == "budget_exceeded"
    assert refused.headers["Otari-Budget-Scope"] == "user"
    # Placed by the key's default, which only this header shows on a refusal.
    assert refused.headers["Otari-End-User-Budget"] == budget_id
    assert refused.json()["code"] == "budget_exceeded"
    assert refused.json()["end_user"] == "carol"
    assert refused.json()["detail"].startswith("End user 'carol' ")


def test_end_users_are_listed_and_counted_by_owner_and_external_id(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    budget_id = _budget(client, master_key_header, request_limit=5)
    _, headers = _service_key(client, master_key_header, "svc-list", end_user_budget_id=budget_id)
    for name in ("dora:ai", "erin:ai"):
        assert _chat(client, headers, name).status_code == 200

    by_owner = client.get(f"{API_ROOT}/users", params={"parent_user_id": "svc-list"}, headers=master_key_header)
    one = client.get(
        f"{API_ROOT}/users",
        params={"parent_user_id": "svc-list", "external_id": "erin:ai"},
        headers=master_key_header,
    )
    counted = client.get(
        f"{API_ROOT}/users",
        params={"parent_user_id": "svc-list", "limit": 1, "include_total": True},
        headers=master_key_header,
    )

    assert sorted(user["external_id"] for user in by_owner.json()) == ["dora:ai", "erin:ai"]
    assert [user["external_id"] for user in one.json()] == ["erin:ai"]
    assert len(counted.json()) == 1
    assert counted.headers["Otari-Total-Count"] == "2"


def test_an_end_users_minute_limits_follow_its_budget(client: TestClient, master_key_header: dict[str, str]) -> None:
    """LiteLLM keeps rpm on the budget, so moving a user to another budget moves its limits too."""
    tight = client.post(
        f"{API_ROOT}/budgets", json={"rpm_limit": 1, "budget_duration_sec": 86400}, headers=master_key_header
    ).json()
    roomy = client.post(
        f"{API_ROOT}/budgets", json={"rpm_limit": 100, "budget_duration_sec": 86400}, headers=master_key_header
    ).json()
    _, headers = _service_key(client, master_key_header, "svc-rpm", end_user_budget_id=tight["budget_id"])

    assert _chat(client, headers, "frank").status_code == 200
    refused = _chat(client, headers, "frank")
    assert _chat(client, headers, "grace").status_code == 200
    frank = client.get(
        f"{API_ROOT}/users", params={"parent_user_id": "svc-rpm", "external_id": "frank"}, headers=master_key_header
    ).json()[0]
    client.patch(
        f"{API_ROOT}/users/{frank['user_id']}", json={"budget_id": roomy["budget_id"]}, headers=master_key_header
    )

    assert refused.status_code == 429
    assert refused.headers["Otari-Error-Code"] == "rate_limited"
    assert refused.headers["Otari-Rate-Limit-Rule"] == "budget"
    assert _chat(client, headers, "frank").status_code == 200


def test_a_key_excluded_from_budget_skips_its_budgets_minute_limits(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    budget = client.post(
        f"{API_ROOT}/budgets", json={"rpm_limit": 1, "budget_duration_sec": 86400}, headers=master_key_header
    ).json()
    client.post(
        f"{API_ROOT}/users", json={"user_id": "henry", "budget_id": budget["budget_id"]}, headers=master_key_header
    )
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 1.0, "output_price_per_million": 1.0},
        headers=master_key_header,
    )

    def key(name: str, **settings: Any) -> dict[str, str]:
        created = client.post(
            f"{API_ROOT}/keys", json={"key_name": name, "user_id": "henry", **settings}, headers=master_key_header
        )
        assert created.status_code == 200, created.text
        return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}

    exempt = key("henry-exempt", exclude_from_budget=True)
    counted = key("henry-counted")

    exempt_statuses = [_chat(client, exempt, None).status_code for _ in range(2)]
    counted_statuses = [_chat(client, counted, None).status_code for _ in range(2)]

    assert exempt_statuses == [200, 200]
    assert counted_statuses == [200, 429]


def test_a_blocked_end_user_is_named_in_the_refusal_body(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    budget_id = _budget(client, master_key_header, request_limit=5)
    _, headers = _service_key(client, master_key_header, "svc-blocked", end_user_budget_id=budget_id)
    assert _chat(client, headers, "dave").status_code == 200
    dave = _end_user(db_session, "svc-blocked", "dave")
    assert dave is not None
    blocked = client.patch(f"{API_ROOT}/users/{dave.user_id}", json={"blocked": True}, headers=master_key_header)
    assert blocked.status_code == 200, blocked.text

    chat = _chat(client, headers, "dave")
    messages = client.post(
        f"{API_ROOT}/messages",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"user_id": "dave"},
        },
        headers=headers,
    )

    assert chat.status_code == 403
    chat_body = chat.json()
    assert chat_body.pop("error")["message"] == "End user 'dave' is blocked"
    assert chat_body == {"detail": "End user 'dave' is blocked", "code": "user_blocked", "end_user": "dave"}
    assert messages.status_code == 403
    assert messages.json() == {
        "type": "error",
        "error": {"type": "permission_error", "message": "End user 'dave' is blocked"},
        "end_user": "dave",
        "code": "user_blocked",
    }
