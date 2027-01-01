"""The Playground serves one signed-in person, and only what is theirs.

Two things are load-bearing here and everything in this file is about one of
them.

**A completion runs as the caller, not as a key and not as the deployment.**
``/api/v1/chat/completions`` refuses a cookie on purpose, because a keyless
request resolves to the *default* workspace and honoring one there would let any
member of any organization spend the default organization's credential
(otari-ai#1880). The Playground's endpoint resolves the caller's own attribution
user and proves their membership of the workspace it will bill before the
pipeline sees anything, so the tests below assert on the rows that came out: the
usage row's ``user_id`` and its null ``api_key_id``, the workspace it was
stamped with, and the refusals for a workspace that is not the caller's.

**A stored row is readable only by its owner.** The hosted original leaked
prompts and model outputs across organizations because a list query trusted a
client-supplied scope (otari-ai#978). So every read and delete here is also
asserted from a second identity, and the expected answer is the 404 a
nonexistent row gets rather than a 403, which would confirm the row exists.

The world is two organizations because one cannot express either property: a
single-tenant fixture makes "the caller's workspace" and "the default workspace"
the same row, which is exactly the conflation both bugs were.
"""

import json
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Never, cast
from unittest.mock import patch

import httpx
import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi import Request, status
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import release_session
from gateway.exceptions.tools_exceptions import SearchToolMisconfiguredError
from gateway.models.budgets import SCOPE_WORKSPACE, Budget, ScopedBudget
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.models.tools import McpCredentialMode, OrgWebSearchKey, WorkspaceMcpServer, WorkspaceWebSearchConfig
from gateway.models.usage import PLAYGROUND_USAGE_ENDPOINT, SERVED_HERE_SLUG, UsageLog
from gateway.models.users import User as BillingUser
from gateway.services import playground_service
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.file_extractors import ExtractionResult
from gateway.services.guardrails import GuardrailResult
from gateway.services.inference import upstream_user_identifier
from gateway.services.secret_box import encrypt_secret, generate_secret_key

from .conftest import MODEL_NAME, build_test_client, serve_search_tools
from .test_web_fetch_instances import scripted_model, serve_fetch_on_tabstack

_PREFIX = f"{API_ROOT}/playground"


@dataclass
class _World:
    """Two organizations, their workspaces, and one session cookie per identity."""

    alpha: uuid.UUID
    beta: uuid.UUID
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)
    users: dict[str, uuid.UUID] = field(default_factory=dict)


def _identity(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: str = "member",
    workspace_ids: tuple[uuid.UUID, ...] = (),
    workspace_role: str = "member",
) -> tuple[uuid.UUID, str]:
    """Create an identity with a live dashboard session, and return its cookie."""
    user = User(email=email, full_name=email.split("@")[0].title(), active_organization_id=organization_id)
    session.add(user)
    session.commit()
    session.refresh(user)

    session.add(OrganizationMember(organization_id=organization_id, user_id=user.id, role=role, status="active"))
    for workspace_id in workspace_ids:
        session.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role=workspace_role, status="active"))

    token = f"otari-sess-{email}"
    session.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=user.id,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=12),
        )
    )
    session.commit()
    return user.id, token


@pytest.fixture
def world(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> _World:
    """Two tenants and the identities that act in them."""
    return _build_world(client, master_key_header, db_session_factory)


def _build_world(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> _World:
    # One master-key call provisions the tenancy root, so the organizations built
    # below sit beside a real default rather than replacing it.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK

    session = db_session_factory()
    try:
        alpha = Organization(name="Alpha", slug="alpha")
        beta = Organization(name="Beta", slug="beta")
        session.add_all([alpha, beta])
        session.commit()
        session.refresh(alpha)
        session.refresh(beta)

        # Created first, so with no workspace named "Default" this is what
        # ``organization_default_workspace_id`` resolves for alpha, which the
        # omitted-workspace cases lean on.
        alpha_one = Workspace(name="Alpha one", organization_id=alpha.id)
        session.add(alpha_one)
        session.commit()
        alpha_two = Workspace(name="Alpha two", organization_id=alpha.id)
        beta_one = Workspace(name="Beta one", organization_id=beta.id)
        session.add_all([alpha_two, beta_one])
        session.commit()
        for workspace in (alpha_one, alpha_two, beta_one):
            session.refresh(workspace)

        built = _World(alpha=alpha.id, beta=beta.id)
        built.workspaces = {
            "alpha_one": alpha_one.id,
            "alpha_two": alpha_two.id,
            "beta_one": beta_one.id,
        }
        people = {
            # Belongs to one of alpha's two workspaces, which is the case this
            # surface exists for.
            "member": _identity(
                session,
                email="member@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            # A second member of the same workspace, so "may see the workspace"
            # and "owns the row" can be told apart.
            "colleague": _identity(
                session,
                email="colleague@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            # Read-only in the organization, and a member of alpha one as an
            # invitation used to make every invitee.
            "viewer": _identity(
                session,
                email="viewer@alpha.test",
                organization_id=alpha.id,
                role="viewer",
                workspace_ids=(alpha_one.id,),
            ),
            # In the organization, in none of its workspaces.
            "newcomer": _identity(session, email="new@alpha.test", organization_id=alpha.id),
            "outsider": _identity(
                session,
                email="owner@beta.test",
                organization_id=beta.id,
                role="owner",
                workspace_ids=(beta_one.id,),
            ),
        }
        built.users = {name: user_id for name, (user_id, _) in people.items()}
        built.sessions = {name: token for name, (_, token) in people.items()}
        return built
    finally:
        session.close()


def _request(
    client: TestClient,
    world: _World,
    who: str,
    method: str,
    path: str,
    json: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.request(method, path, json=json, params=params)
        is_json = response.headers.get("content-type", "").startswith("application/json")
        body = response.json() if is_json and response.content else None
        return response.status_code, body
    finally:
        client.cookies.clear()


def _join(session_factory: Callable[[], Session], world: _World, who: str, workspace: str) -> None:
    with session_factory() as session:
        session.add(
            WorkspaceMember(
                workspace_id=world.workspaces[workspace], user_id=world.users[who], role="member", status="active"
            )
        )
        session.commit()


def _ws(world: _World, name: str = "alpha_one") -> dict[str, Any]:
    """The query string that scopes a read to one of the fixture's workspaces."""
    return {"workspace_id": str(world.workspaces[name])}


def _grant(client: TestClient, world: _World, who: str, **flags: bool) -> None:
    code, _ = _request(client, world, who, "PUT", f"{_PREFIX}/consent", json=flags)
    assert code == status.HTTP_200_OK


def _conversation_body(world: _World, *, workspace: str = "alpha_one") -> dict[str, Any]:
    return {
        "workspace_id": str(world.workspaces[workspace]),
        "model": MODEL_NAME,
        "title": "How does OAuth work",
        "messages": [
            {"role": "user", "content": "How does OAuth 2.0 work?"},
            {"role": "assistant", "content": "It delegates authorization.", "reasoning": "thinking"},
        ],
    }


def _comparison_body(world: _World, *, workspace: str = "alpha_one") -> dict[str, Any]:
    return {
        "workspace_id": str(world.workspaces[workspace]),
        "user_question": "Which is better?",
        "model_a": "openai:gpt-4o",
        "model_b": MODEL_NAME,
        "model_a_answer": "The first answer.",
        "model_b_answer": "The second answer.",
        "preference": "model_a",
    }


# =============================================================================
# Consent: the server enforces it, and it is per identity
# =============================================================================


def test_consent_defaults_to_nothing_agreed_and_stores_no_row(client: TestClient, world: _World) -> None:
    """A caller who has never answered reads both flags false, and nothing is written."""
    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/consent")

    assert code == status.HTTP_200_OK
    assert body == {"store_conversations": False, "store_comparisons": False}


def test_saving_without_consent_is_refused(client: TestClient, world: _World) -> None:
    """The gate is the server's, not the page's: a client that skips the prompt is refused."""
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))
    assert code == status.HTTP_403_FORBIDDEN

    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/comparisons", json=_comparison_body(world))
    assert code == status.HTTP_403_FORBIDDEN


def test_granting_one_flag_leaves_the_other_alone(client: TestClient, world: _World) -> None:
    """A partial update is partial: the page grants one flag at a time, just in time."""
    _grant(client, world, "member", store_conversations=True)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/consent")
    assert code == status.HTTP_200_OK
    assert body == {"store_conversations": True, "store_comparisons": False}

    # And the save that flag covers now works, while the other stays refused.
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))
    assert code == status.HTTP_201_CREATED
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/comparisons", json=_comparison_body(world))
    assert code == status.HTTP_403_FORBIDDEN


def test_consent_is_not_shared_between_identities(client: TestClient, world: _World) -> None:
    """One person's grant is not another's, even inside one workspace."""
    _grant(client, world, "member", store_conversations=True, store_comparisons=True)

    code, body = _request(client, world, "colleague", "GET", f"{_PREFIX}/consent")
    assert code == status.HTTP_200_OK
    assert body == {"store_conversations": False, "store_comparisons": False}


def test_withdrawing_consent_keeps_what_was_already_saved(client: TestClient, world: _World) -> None:
    """Withdrawal blocks new saves and deletes nothing: deleting is the owner's to do."""
    _grant(client, world, "member", store_conversations=True)
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))
    assert code == status.HTTP_201_CREATED

    _grant(client, world, "member", store_conversations=False)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/conversations", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert len(body["data"]) == 1

    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))
    assert code == status.HTTP_403_FORBIDDEN


# =============================================================================
# Saved conversations
# =============================================================================


def test_a_saved_transcript_reads_back_in_the_order_it_was_saved(client: TestClient, world: _World) -> None:
    """``position`` is assigned server-side, so the transcript cannot reorder itself."""
    _grant(client, world, "member", store_conversations=True)
    body = _conversation_body(world)
    body["messages"] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "third"},
        {"role": "assistant", "content": "fourth"},
    ]
    code, created = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=body)
    assert code == status.HTTP_201_CREATED
    assert created["message_count"] == 4

    code, messages = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_200_OK
    assert [m["content"] for m in messages["data"]] == ["first", "second", "third", "fourth"]


def test_the_list_carries_a_turn_count_and_not_the_transcript(client: TestClient, world: _World) -> None:
    """The history list renders a count; sending the bodies would move a transcript per row."""
    _grant(client, world, "member", store_conversations=True)
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))
    assert code == status.HTTP_201_CREATED

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/conversations", params=_ws(world))
    assert code == status.HTTP_200_OK
    [row] = body["data"]
    assert row["message_count"] == 2
    assert row["title"] == "How does OAuth work"
    assert "messages" not in row


def test_the_turn_count_is_this_conversation_s_own(client: TestClient, world: _World) -> None:
    """The count is a correlated per-conversation read, not a table-wide aggregate.

    Written with a second identity's transcripts in the table because that is
    the shape a grouped-and-joined count gets wrong if its predicate slips: the
    aggregate would be computed over everybody's turns before the join narrowed
    it, and a mistake there reads as a plausible number rather than as an error.
    """
    _grant(client, world, "member", store_conversations=True)
    _grant(client, world, "colleague", store_conversations=True)

    long_body = _conversation_body(world)
    long_body["messages"] = [{"role": "user", "content": f"turn {i}"} for i in range(7)]
    assert _request(client, world, "colleague", "POST", f"{_PREFIX}/conversations", json=long_body)[0] == (
        status.HTTP_201_CREATED
    )
    assert _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))[0] == (
        status.HTTP_201_CREATED
    )

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/conversations", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert [row["message_count"] for row in body["data"]] == [2]


def test_a_saved_turn_carries_no_usage_figures(client: TestClient, world: _World) -> None:
    """Tokens, cost and timing describe the request, not the conversation.

    So the save accepts none and the read returns none, and there is no column
    holding them: a resumed transcript reporting an old request's latency as
    this session's would be lying, and the billing record for that request is
    its ``usage_logs`` row.
    """
    _grant(client, world, "member", store_conversations=True)
    code, created = _request(
        client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world)
    )
    assert code == status.HTTP_201_CREATED

    code, messages = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_200_OK
    assert set(messages["data"][0]) == {"role", "content", "reasoning", "attachments"}


def test_reasoning_survives_a_save(client: TestClient, world: _World) -> None:
    """A resumed transcript that lost its thinking block reads as a different answer."""
    _grant(client, world, "member", store_conversations=True)
    code, created = _request(
        client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world)
    )
    assert code == status.HTTP_201_CREATED

    code, messages = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_200_OK
    assert messages["data"][1]["reasoning"] == "thinking"


def test_attachments_survive_a_save(client: TestClient, world: _World) -> None:
    """A resumed transcript keeps which files each turn sent, so it can send them again."""
    _grant(client, world, "member", store_conversations=True)
    body = _conversation_body(world)
    attachment = {"file_id": "file-abc123", "filename": "report.pdf", "bytes": 84213}
    body["messages"][0]["attachments"] = [attachment]
    code, created = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=body)
    assert code == status.HTTP_201_CREATED

    code, messages = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_200_OK
    assert messages["data"][0]["attachments"] == [attachment]
    assert messages["data"][1]["attachments"] == []


def test_too_many_attachments_on_one_turn_are_refused(client: TestClient, world: _World) -> None:
    _grant(client, world, "member", store_conversations=True)
    body = _conversation_body(world)
    body["messages"][0]["attachments"] = [
        {"file_id": f"file-{index}", "filename": "a.txt", "bytes": 1} for index in range(11)
    ]
    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=body)
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_another_identity_cannot_read_or_delete_a_transcript(client: TestClient, world: _World) -> None:
    """404 rather than 403: a 403 would confirm the row exists (otari-ai#978)."""
    _grant(client, world, "member", store_conversations=True)
    code, created = _request(
        client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world)
    )
    assert code == status.HTTP_201_CREATED

    for who in ("colleague", "outsider"):
        code, _ = _request(client, world, who, "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
        assert code == status.HTTP_404_NOT_FOUND
        code, _ = _request(client, world, who, "DELETE", f"{_PREFIX}/conversations/{created['id']}")
        assert code == status.HTTP_404_NOT_FOUND

    # And it is still there for its owner, so neither call half-deleted it.
    code, messages = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_200_OK
    assert len(messages["data"]) == 2


def test_a_colleague_in_the_same_workspace_sees_none_of_it(client: TestClient, world: _World) -> None:
    """Workspace membership is not readership: the Playground is per person."""
    _grant(client, world, "member", store_conversations=True)
    _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world))

    code, body = _request(client, world, "colleague", "GET", f"{_PREFIX}/conversations", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert body["data"] == []


def test_deleting_a_transcript_takes_its_turns(client: TestClient, world: _World) -> None:
    """The turns ride the foreign key's CASCADE, so a half-deleted transcript is unreachable."""
    _grant(client, world, "member", store_conversations=True)
    code, created = _request(
        client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world)
    )
    assert code == status.HTTP_201_CREATED

    code, _ = _request(client, world, "member", "DELETE", f"{_PREFIX}/conversations/{created['id']}")
    assert code == status.HTTP_204_NO_CONTENT

    code, _ = _request(client, world, "member", "GET", f"{_PREFIX}/conversations/{created['id']}/messages")
    assert code == status.HTTP_404_NOT_FOUND
    code, _ = _request(client, world, "member", "DELETE", f"{_PREFIX}/conversations/{created['id']}")
    assert code == status.HTTP_404_NOT_FOUND


def test_the_save_body_cannot_move_the_row_to_another_workspace(client: TestClient, world: _World) -> None:
    """``workspace_id`` in the body is resolved through the membership check, not trusted."""
    _grant(client, world, "member", store_conversations=True)

    code, _ = _request(
        client,
        world,
        "member",
        "POST",
        f"{_PREFIX}/conversations",
        json=_conversation_body(world, workspace="beta_one"),
    )
    assert code == status.HTTP_404_NOT_FOUND

    # Alpha two is in the caller's own organization and not one of their
    # workspaces, which must answer the same way.
    code, _ = _request(
        client,
        world,
        "member",
        "POST",
        f"{_PREFIX}/conversations",
        json=_conversation_body(world, workspace="alpha_two"),
    )
    assert code == status.HTTP_404_NOT_FOUND


def test_an_oversized_transcript_is_refused_by_the_schema(client: TestClient, world: _World) -> None:
    """A ceiling is a 422 naming the field, not a database error at write time."""
    _grant(client, world, "member", store_conversations=True)
    body = _conversation_body(world)
    body["messages"] = [{"role": "user", "content": "x"} for _ in range(401)]

    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/conversations", json=body)
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT


# =============================================================================
# Saved comparisons
# =============================================================================


def test_a_comparison_lists_without_its_answer_bodies(client: TestClient, world: _World) -> None:
    """The list shows a dozen rows and renders no answer, so it does not send them."""
    _grant(client, world, "member", store_comparisons=True)
    code, created = _request(client, world, "member", "POST", f"{_PREFIX}/comparisons", json=_comparison_body(world))
    assert code == status.HTTP_201_CREATED
    assert "model_a_answer" not in created

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/comparisons", params=_ws(world))
    assert code == status.HTTP_200_OK
    [row] = body["data"]
    assert row["model_a"] == "openai:gpt-4o"
    assert row["preference"] == "model_a"
    assert "model_a_answer" not in row
    assert "model_b_answer" not in row


def test_another_identity_cannot_list_or_delete_a_comparison(client: TestClient, world: _World) -> None:
    """The bug otari-ai#978 was: a comparisons list trusting a client-supplied scope."""
    _grant(client, world, "member", store_comparisons=True)
    code, created = _request(client, world, "member", "POST", f"{_PREFIX}/comparisons", json=_comparison_body(world))
    assert code == status.HTTP_201_CREATED

    # A colleague shares the workspace, so their list is a real read of it and
    # comes back empty; an outsider cannot reach the workspace at all.
    code, body = _request(client, world, "colleague", "GET", f"{_PREFIX}/comparisons", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert body["data"] == []
    code, _ = _request(client, world, "outsider", "GET", f"{_PREFIX}/comparisons", params=_ws(world))
    assert code == status.HTTP_404_NOT_FOUND

    for who in ("colleague", "outsider"):
        code, _ = _request(client, world, who, "DELETE", f"{_PREFIX}/comparisons/{created['id']}")
        assert code == status.HTTP_404_NOT_FOUND


def test_an_unrated_preference_value_is_refused(client: TestClient, world: _World) -> None:
    """The preference vocabulary is closed: the table is a dataset, not free text."""
    _grant(client, world, "member", store_comparisons=True)
    body = _comparison_body(world)
    body["preference"] = "whichever"

    code, _ = _request(client, world, "member", "POST", f"{_PREFIX}/comparisons", json=body)
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT


# =============================================================================
# Pinned models
# =============================================================================


def test_pins_round_trip_in_the_order_they_were_sent(client: TestClient, world: _World) -> None:
    """Order is part of the value: a newly pinned model leads the Favorites group."""
    keys = ["openai:gpt-4o", MODEL_NAME, "anthropic:claude-sonnet-4"]
    code, body = _request(
        client,
        world,
        "member",
        "PUT",
        f"{_PREFIX}/favorite-models",
        json={"model_keys": keys},
        params=_ws(world),
    )
    assert code == status.HTTP_200_OK
    assert body["model_keys"] == keys

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/favorite-models", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert body["model_keys"] == keys


def test_a_reorder_that_adds_nothing_still_changes_the_order(client: TestClient, world: _World) -> None:
    """Which is why ``position`` is stored rather than the list being read by insertion clock."""
    params = _ws(world)
    _request(
        client, world, "member", "PUT", f"{_PREFIX}/favorite-models", json={"model_keys": ["a", "b"]}, params=params
    )
    code, body = _request(
        client, world, "member", "PUT", f"{_PREFIX}/favorite-models", json={"model_keys": ["b", "a"]}, params=params
    )
    assert code == status.HTTP_200_OK
    assert body["model_keys"] == ["b", "a"]

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/favorite-models", params=params)
    assert body["model_keys"] == ["b", "a"]


def test_duplicates_collapse_to_first_occurrence(client: TestClient, world: _World) -> None:
    """Without this the unique constraint refuses a list a client could plausibly send."""
    code, body = _request(
        client,
        world,
        "member",
        "PUT",
        f"{_PREFIX}/favorite-models",
        json={"model_keys": ["a", "b", "a"]},
        params=_ws(world),
    )
    assert code == status.HTTP_200_OK
    assert body["model_keys"] == ["a", "b"]


def test_pins_are_per_workspace_and_per_identity(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A pin belongs to one person looking at one workspace's catalog."""
    _join(db_session_factory, world, "member", "alpha_two")
    saved, _ = _request(
        client,
        world,
        "member",
        "PUT",
        f"{_PREFIX}/favorite-models",
        json={"model_keys": ["a"]},
        params=_ws(world),
    )
    assert saved == status.HTTP_200_OK

    for who, workspace in (("colleague", "alpha_one"), ("member", "alpha_two")):
        code, body = _request(client, world, who, "GET", f"{_PREFIX}/favorite-models", params=_ws(world, workspace))
        assert code == status.HTTP_200_OK
        assert body["model_keys"] == [], (who, workspace)


def test_too_many_pins_are_refused(client: TestClient, world: _World) -> None:
    code, _ = _request(
        client,
        world,
        "member",
        "PUT",
        f"{_PREFIX}/favorite-models",
        json={"model_keys": [f"m{i}" for i in range(51)]},
        params=_ws(world),
    )
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT


# =============================================================================
# Which workspace a caller reaches
# =============================================================================


def test_omitting_the_workspace_resolves_the_caller_s_organization_default(client: TestClient, world: _World) -> None:
    """The default is a convenience, and it is still put through the membership check."""
    _grant(client, world, "member", store_conversations=True)
    code, created = _request(
        client, world, "member", "POST", f"{_PREFIX}/conversations", json=_conversation_body(world)
    )
    assert code == status.HTTP_201_CREATED

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/conversations")
    assert code == status.HTTP_200_OK
    assert [row["id"] for row in body["data"]] == [created["id"]]


def test_a_member_of_no_workspace_is_told_so_rather_than_pointed_at_a_parameter(
    client: TestClient, world: _World
) -> None:
    """They named nothing, so 404 on an id they never sent would be no help."""
    code, body = _request(client, world, "newcomer", "GET", f"{_PREFIX}/conversations")
    assert code == status.HTTP_409_CONFLICT
    assert "not a member of a workspace" in body["detail"]


def test_naming_another_organization_s_workspace_answers_404(client: TestClient, world: _World) -> None:
    """Indistinguishable from a workspace that was never created, for every route."""
    beta = _ws(world, "beta_one")
    for path in ("/conversations", "/comparisons", "/favorite-models", "/tools"):
        code, _ = _request(client, world, "member", "GET", f"{_PREFIX}{path}", params=beta)
        assert code == status.HTTP_404_NOT_FOUND, path


def test_an_unknown_workspace_answers_404(client: TestClient, world: _World) -> None:
    code, _ = _request(
        client, world, "member", "GET", f"{_PREFIX}/conversations", params={"workspace_id": str(uuid.uuid4())}
    )
    assert code == status.HTTP_404_NOT_FOUND


# =============================================================================
# Which tools the menu may offer
# =============================================================================


def test_an_unconfigured_tool_reports_unconfigured_rather_than_disabled(client: TestClient, world: _World) -> None:
    """Three states, because a menu that offers what the request path refuses is otari-ai#1419."""
    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_search"]["configured"] is False
    assert body["web_search"]["enabled"] is False
    assert body["web_search"]["reason"] is not None
    assert body["web_fetch"]["configured"] is False
    assert body["web_fetch"]["enabled"] is False
    assert body["mcp_servers"] == []


def _set_web_search_row(db_session_factory: Callable[[], Session], world: _World, *, enabled: bool) -> None:
    session = db_session_factory()
    try:
        session.add(WorkspaceWebSearchConfig(workspace_id=world.workspaces["alpha_one"], enabled=enabled))
        session.commit()
    finally:
        session.close()


def test_a_workspace_can_only_narrow_the_deployment_s_answer(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
) -> None:
    """A workspace row saying ``enabled`` cannot turn on a tool the deployment lacks."""
    _set_web_search_row(db_session_factory, world, enabled=True)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert body["web_search"] == {
        "configured": False,
        "enabled": False,
        "reason": "No backend is configured on this deployment.",
    }
    assert body["web_fetch"] == {
        "configured": False,
        "enabled": False,
        "reason": "Web fetch is turned off on this deployment.",
    }


def test_a_workspace_with_no_row_is_off_where_the_deployment_makes_tools_opt_in(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The menu reads a missing row the way the request path does, so it offers nothing a request would be refused."""
    serve_search_tools(
        monkeypatch, test_config, {"searxng": {"provider": "searxng", "api_base": "http://127.0.0.1:9998/search"}}
    )
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)
    monkeypatch.setattr(test_config, "web_search_workspace_default", False)
    monkeypatch.setattr(test_config, "code_execution_workspace_default", False)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    not_on = {"configured": True, "enabled": False, "reason": "Not turned on for this workspace."}
    assert body["web_search"] == not_on
    assert body["web_fetch"] == {
        "configured": True,
        "enabled": False,
        "reason": "Not turned on for this workspace. Turning on web search turns it on.",
    }
    assert body["code_execution"] == not_on


def test_web_fetch_is_offered_without_a_search_backend(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch needs only the deployment's switch, so it is offered where search is not."""
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_fetch"] == {"configured": True, "enabled": True, "reason": None}
    assert body["web_search"]["configured"] is False


@pytest.mark.parametrize(
    ("row_enabled", "expected"),
    [
        (True, {"configured": True, "enabled": True, "reason": None}),
        (False, {"configured": True, "enabled": False, "reason": "Turned off for this workspace, with web search."}),
    ],
)
def test_the_workspace_s_web_search_row_narrows_web_fetch(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
    row_enabled: bool,
    expected: dict[str, Any],
) -> None:
    """The request path refuses a declared fetch when the workspace's web access is off, so the menu does too."""
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)
    monkeypatch.setattr(test_config, "web_search_workspace_default", not row_enabled)
    _set_web_search_row(db_session_factory, world, enabled=row_enabled)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_fetch"] == expected


def _add_org_search_key(db_session_factory: Callable[[], Session], world: _World) -> None:
    """Store a search key as alpha's default, which every workspace without a pin then uses."""
    session = db_session_factory()
    try:
        session.add(
            OrgWebSearchKey(
                organization_id=world.alpha,
                provider="tavily",
                name="ours",
                encrypted_api_key=encrypt_secret("tvly-org-secret"),
                is_org_default=True,
            )
        )
        session.commit()
    finally:
        session.close()


def test_an_organization_search_key_offers_search_where_the_deployment_has_none(
    client: TestClient,
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
) -> None:
    """The request path searches on the organization's key, so the menu offers search on it."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    _add_org_search_key(db_session_factory, world)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_search"] == {"configured": True, "enabled": True, "reason": None}


def test_a_stored_policy_that_cannot_be_read_refuses_both_web_tools(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
) -> None:
    """The request path refuses every web declaration on such a row, so the menu offers neither tool."""
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    _add_org_search_key(db_session_factory, world)
    session = db_session_factory()
    try:
        session.add(
            WorkspaceWebSearchConfig(
                workspace_id=world.workspaces["alpha_one"],
                enabled=True,
                allowed_domains=["https://example.com/private"],
            )
        )
        session.commit()
    finally:
        session.close()

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    unreadable = {
        "configured": True,
        "enabled": False,
        "reason": "This workspace's web search settings hold a domain rule that cannot be read.",
    }
    assert body["web_search"] == unreadable
    assert body["web_fetch"] == unreadable


def test_a_search_tool_admission_finds_misconfigured_is_reported_as_nothing_to_search_with(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tools read still answers, so fetch, code execution and the MCP servers stay listed."""
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)

    def misconfigured(*_args: object, **_kwargs: object) -> bool:
        raise SearchToolMisconfiguredError("searxng")

    monkeypatch.setattr(playground_service, "search_resolves", misconfigured)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_search"]["configured"] is False
    assert body["web_fetch"] == {"configured": True, "enabled": True, "reason": None}


def test_an_organization_fetch_key_that_cannot_be_used_shows_web_fetch_disabled_with_why(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
) -> None:
    """Admission refuses a fetch on that key, and the built-in fetcher does not stand in for it."""
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)
    session = db_session_factory()
    try:
        # A key stored before the write checks required a secret.
        session.add(
            OrgWebSearchKey(
                organization_id=world.alpha,
                kind="fetch",
                provider="tabstack",
                name="pages",
                encrypted_api_key=None,
                is_org_default=True,
            )
        )
        session.commit()
    finally:
        session.close()

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["web_fetch"] == {
        "configured": True,
        "enabled": False,
        "reason": "The organization's web fetch key for this workspace cannot be used.",
    }


# =============================================================================
# The completion: billed to the caller, in their workspace, with no key
# =============================================================================


def _mock_completion() -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-playground",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def _mock_acompletion(**_kwargs: Any) -> ChatCompletion:
    return _mock_completion()


def _chat(
    client: TestClient,
    world: _World,
    who: str,
    *,
    workspace: str | None = "alpha_one",
) -> tuple[int, Any]:
    params = _ws(world, workspace) if workspace else None
    with patch("gateway.api.routes.chat.acompletion") as mock:
        mock.side_effect = _mock_acompletion
        return _request(
            client,
            world,
            who,
            "POST",
            f"{_PREFIX}/chat/completions",
            json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}]},
            params=params,
        )


@pytest.fixture
def _priced(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 2.5, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    assert response.status_code == status.HTTP_200_OK, response.text


def test_a_provider_that_needs_ip_consent_serves_only_the_member_who_gave_it(
    client: TestClient,
    world: _World,
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "ip_consent_providers", [MODEL_NAME.split(":")[0]])
    colleague = db_session.get(User, world.users["colleague"])
    assert colleague is not None
    colleague.ip_consented_at = datetime.now(UTC)
    db_session.commit()

    refused, body = _chat(client, world, "member")
    served, _ = _chat(client, world, "colleague")

    assert refused == status.HTTP_403_FORBIDDEN, body
    assert "your agreement that this deployment stores your IP address" in body["detail"]
    assert served == status.HTTP_200_OK


def test_a_completion_is_billed_to_the_caller_with_no_api_key(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """The whole point of the endpoint, as the usage row records it.

    ``user_id`` is the caller's own attribution row and ``api_key_id`` is null,
    because there was no key: the session is what authorized this, and the row
    says so rather than borrowing somebody's credential to look ordinary. The
    endpoint label is the Playground's own, which is what keeps in-product
    traffic countable apart from a customer's.
    """
    code, body = _chat(client, world, "member")
    assert code == status.HTTP_200_OK
    assert body["choices"][0]["message"]["content"] == "hi"

    row = db_session.query(UsageLog).one()
    assert row.endpoint == PLAYGROUND_USAGE_ENDPOINT
    assert row.user_id == str(world.users["member"])
    assert row.api_key_id is None
    assert row.workspace_id == world.workspaces["alpha_one"]
    # Still served-here traffic, so the operator's imported-usage mutations
    # cannot touch it: the surface it came from is a different question from
    # who served it.
    assert row.source == SERVED_HERE_SLUG


def test_a_prompt_a_guardrail_refuses_is_recorded_in_the_callers_workspace(
    client: TestClient,
    world: _World,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTARI_GUARDRAILS_URL", "http://guardrails.example")

    async def refuse(*_args: Any, **_kwargs: Any) -> GuardrailResult:
        return GuardrailResult(profile="prompt-injection", mode="block", valid=False)

    monkeypatch.setattr("gateway.services.guardrails._validate_one", refuse)
    code, body = _request(
        client,
        world,
        "outsider",
        "POST",
        f"{API_ROOT}/organizations/me/guardrails",
        json={"profile": "prompt-injection", "mode": "block", "workspace_ids": [str(world.workspaces["beta_one"])]},
    )
    assert code == status.HTTP_201_CREATED, body

    code, body = _chat(client, world, "outsider", workspace="beta_one")

    assert code == status.HTTP_403_FORBIDDEN, body
    row = db_session.query(UsageLog).one()
    assert row.error_code == "guardrail_violation"
    assert row.workspace_id == world.workspaces["beta_one"]
    assert row.user_id == str(world.users["outsider"])
    assert row.safety_identifier is not None


def test_a_viewer_cannot_run_a_completion(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """A viewer is read-only, and a completion spends as a key would; refused before the pipeline."""
    code, body = _chat(client, world, "viewer")
    assert code == status.HTTP_403_FORBIDDEN, body
    assert db_session.query(UsageLog).count() == 0

    # Their own saved state stays theirs to read.
    code, _ = _request(client, world, "viewer", "GET", f"{_PREFIX}/conversations", params=_ws(world))
    assert code == status.HTTP_200_OK


def test_a_completion_cannot_be_billed_to_a_workspace_that_is_not_the_caller_s(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """otari-ai#1880 in one assertion: naming a workspace is not reaching it.

    Both refusals happen before the pipeline is entered, so nothing is reserved
    and no row is written.
    """
    code, _ = _chat(client, world, "member", workspace="beta_one")
    assert code == status.HTTP_404_NOT_FOUND
    code, _ = _chat(client, world, "member", workspace="alpha_two")
    assert code == status.HTTP_404_NOT_FOUND

    assert db_session.query(UsageLog).count() == 0


def test_a_completion_is_held_to_the_ceilings_of_the_caller_s_workspace(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """With no key to name a workspace, the session's own is what the ceilings resolve from, not the default."""
    budget = Budget(max_budget=1.0)
    db_session.add(budget)
    db_session.flush()
    db_session.add(
        ScopedBudget(
            scope_type=SCOPE_WORKSPACE,
            scope_id=str(world.workspaces["alpha_one"]),
            budget_id=budget.budget_id,
            current_spend=1.0,
        )
    )
    db_session.commit()

    code, body = _chat(client, world, "member")
    assert code == status.HTTP_403_FORBIDDEN, body


@pytest.mark.parametrize("field", ["user", "safety_identifier"])
def test_a_body_tag_cannot_choose_the_provider_end_user_identifier(
    client: TestClient, world: _World, field: str
) -> None:
    """The identifier is the caller's own, whatever tag the body names.

    An API key may name an end user, so a member who could do the same here
    could take on the identifier a key's end user is known by upstream.
    """
    with patch("gateway.api.routes.chat.acompletion") as mock:
        mock.side_effect = _mock_acompletion
        code, _ = _request(
            client,
            world,
            "member",
            "POST",
            f"{_PREFIX}/chat/completions",
            json={
                "model": "openai:gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                field: "shared-tag-alpha",
            },
            params=_ws(world),
        )

    assert code == status.HTTP_200_OK
    workspace = str(world.workspaces["alpha_one"])
    assert mock.call_args.kwargs["safety_identifier"] == upstream_user_identifier(
        workspace, str(world.users["member"]), None
    )


def test_a_completion_streams_server_sent_events(
    client: TestClient,
    world: _World,
    _priced: None,
) -> None:
    """The page renders tokens as they arrive, so the endpoint has to stream them.

    Asserted on the wire rather than on a helper: the frames are what the
    browser's reader parses, so the contract is the ``text/event-stream`` media
    type, ``data:``-prefixed JSON chunks, and the ``[DONE]`` sentinel that ends
    them.
    """

    async def _stream(**_kwargs: Any) -> Any:
        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            for piece in ("Hel", "lo"):
                yield ChatCompletionChunk(
                    id="chunk",
                    object="chat.completion.chunk",
                    created=0,
                    model=MODEL_NAME,
                    choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=piece))],
                )

        return chunks()

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["member"])
    try:
        with patch("gateway.api.routes.chat.acompletion") as mock:
            mock.side_effect = _stream
            with client.stream(
                "POST",
                f"{_PREFIX}/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                params=_ws(world),
            ) as response:
                assert response.status_code == status.HTTP_200_OK
                assert response.headers["content-type"].startswith("text/event-stream")
                payload = "".join(response.iter_text())
    finally:
        client.cookies.clear()

    assert "data: " in payload
    assert "Hel" in payload
    assert payload.rstrip().endswith("data: [DONE]")


def test_the_public_completion_route_still_refuses_a_cookie(client: TestClient, world: _World) -> None:
    """The control group. A change that made the Playground work by loosening
    ``/chat/completions`` would have reopened otari-ai#1880, and this is what
    would have caught it."""
    code, _ = _request(
        client,
        world,
        "member",
        "POST",
        f"{API_ROOT}/chat/completions",
        json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert code == status.HTTP_401_UNAUTHORIZED


def test_a_playground_request_does_not_close_the_activation_guide(
    client: TestClient,
    world: _World,
    _priced: None,
) -> None:
    """The guide marks somebody integrating Otari, which a click in our own page is not.

    Its whole message is "your first request arrived", offered once and retired
    on the first successful row. A Playground message is the product being
    demonstrated rather than integrated, so closing on one would congratulate
    somebody for work they have not done and then never offer the guide again.
    """
    workspace_id = str(world.workspaces["alpha_one"])
    path = f"{API_ROOT}/workspaces/{workspace_id}/activation"

    code, before = _request(client, world, "member", "GET", path)
    assert code == status.HTTP_200_OK
    assert before["status"] == "waiting"

    code, _ = _chat(client, world, "member")
    assert code == status.HTTP_200_OK

    code, after = _request(client, world, "member", "GET", path)
    assert code == status.HTTP_200_OK
    assert after["status"] == "waiting"
    assert after["activation_attempt"] is None
    # Nor the "your last attempt" line, which would otherwise report the
    # product talking to itself as the caller's most recent try.
    assert after["latest_attempt"] is None


def test_the_first_completion_provisions_the_caller_s_spend_row_once(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """The row spend binds to is minted on first use, and committed before dispatch.

    Both halves matter and neither is obvious from the handler. The Playground
    is the first thing a new member touches, so they usually have no attribution
    row yet, and the budget gate updates that row by primary key rather than
    creating one. And the usage row is written on a *different* session, so if
    the insert were still uncommitted when the completion returned, the usage
    row's foreign key would have nothing to point at. The staged row rides
    ``release_session``'s commit before the provider call, which is what makes
    both true.
    """
    assert db_session.query(BillingUser).filter(BillingUser.user_id == str(world.users["member"])).count() == 0

    assert _chat(client, world, "member")[0] == status.HTTP_200_OK
    assert _chat(client, world, "member")[0] == status.HTTP_200_OK

    # One row, not two: it is keyed on the identity, so the second request
    # finds the first one rather than minting a second spend identity.
    owners = db_session.query(BillingUser).filter(BillingUser.user_id == str(world.users["member"])).all()
    assert len(owners) == 1
    assert owners[0].alias == "Member"


def test_a_completion_refuses_a_revoked_spend_identity_and_leaves_it_revoked(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """Deleting a user is the operator's revocation, and a Playground request must not undo it."""
    owner_id = str(world.users["member"])
    revoked_at = datetime.now(UTC) - timedelta(days=1)
    db_session.add(BillingUser(user_id=owner_id, deleted_at=revoked_at))
    db_session.commit()

    code, body = _chat(client, world, "member")

    assert code == status.HTTP_409_CONFLICT, body
    db_session.expire_all()
    owner = db_session.get(BillingUser, owner_id)
    assert owner is not None
    assert owner.deleted_at == revoked_at


def test_a_completion_honors_the_caller_s_own_model_allow_list(
    client: TestClient,
    world: _World,
    db_session: Session,
    _priced: None,
) -> None:
    """A session holds no key to narrow with, so the user default is the effective list.

    The gate that binds here is the pipeline's own, reached through
    ``SessionPrincipal.allowed_models``: without it a session-authorized request
    would be unrestricted, which is the master-key semantics and exactly wrong
    for a member. Refused before dispatch, so nothing is reserved and no row is
    written.
    """
    # Provision the row by making one allowed request, then restrict it.
    assert _chat(client, world, "member")[0] == status.HTTP_200_OK
    owner = db_session.query(BillingUser).filter(BillingUser.user_id == str(world.users["member"])).one()
    owner.allowed_models = ["gemini:some-other-model"]
    db_session.commit()

    code, body = _chat(client, world, "member")

    assert code == status.HTTP_403_FORBIDDEN
    assert MODEL_NAME in body["detail"]


# =============================================================================
# Files: uploaded from a session, owned by the caller, in one workspace
# =============================================================================


@pytest.fixture
def _file_store(client: TestClient, tmp_path: Path) -> None:
    """Point the app's blob store at a temp dir (the default writes to the cwd)."""
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))


def _upload(
    client: TestClient,
    world: _World,
    who: str,
    *,
    workspace: str = "alpha_one",
    name: str = "report.txt",
    data: bytes = b"quarterly numbers",
) -> tuple[int, Any]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.post(
            f"{_PREFIX}/files",
            params=_ws(world, workspace),
            files={"file": (name, data, "text/plain")},
        )
        return response.status_code, response.json()
    finally:
        client.cookies.clear()


def test_an_unauthenticated_upload_is_not_parsed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def unread(self: Request, **_: object) -> Never:
        raise AssertionError("the body was parsed before authentication")

    monkeypatch.setattr(Request, "form", unread)
    response = client.post(f"{_PREFIX}/files", files={"file": ("report.txt", b"secret", "text/plain")})

    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_the_tools_read_reports_that_files_can_be_attached(client: TestClient, world: _World) -> None:
    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert body["files"] == {"configured": True, "enabled": True, "reason": None}


def test_an_upload_lists_for_its_owner_in_its_workspace_only(
    client: TestClient, world: _World, _file_store: None, db_session_factory: Callable[[], Session]
) -> None:
    """The owner predicate and the workspace predicate both bind, as on every other Playground row."""
    code, uploaded = _upload(client, world, "member")
    assert code == status.HTTP_200_OK
    assert uploaded["filename"] == "report.txt"
    assert uploaded["bytes"] == len(b"quarterly numbers")

    code, listed = _request(client, world, "member", "GET", f"{_PREFIX}/files", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert [item["id"] for item in listed["data"]] == [uploaded["id"]]

    # A colleague in the same workspace sees none of it.
    code, theirs = _request(client, world, "colleague", "GET", f"{_PREFIX}/files", params=_ws(world))
    assert code == status.HTTP_200_OK
    assert theirs["data"] == []

    _join(db_session_factory, world, "member", "alpha_two")
    code, elsewhere = _request(client, world, "member", "GET", f"{_PREFIX}/files", params=_ws(world, "alpha_two"))
    assert code == status.HTTP_200_OK
    assert elsewhere["data"] == []


def test_a_viewer_cannot_upload(client: TestClient, world: _World, _file_store: None) -> None:
    code, body = _upload(client, world, "viewer")
    assert code == status.HTTP_403_FORBIDDEN, body


def test_an_upload_into_a_workspace_that_is_not_the_caller_s_answers_404(
    client: TestClient, world: _World, _file_store: None
) -> None:
    code, _ = _upload(client, world, "member", workspace="beta_one")
    assert code == status.HTTP_404_NOT_FOUND


def test_another_identity_cannot_delete_an_upload(client: TestClient, world: _World, _file_store: None) -> None:
    _, uploaded = _upload(client, world, "member")
    path = f"{_PREFIX}/files/{uploaded['id']}"

    code, _ = _request(client, world, "colleague", "DELETE", path, params=_ws(world))
    assert code == status.HTTP_404_NOT_FOUND

    code, deleted = _request(client, world, "member", "DELETE", path, params=_ws(world))
    assert code == status.HTTP_200_OK
    assert deleted == {"id": uploaded["id"], "object": "file", "deleted": True}

    code, listed = _request(client, world, "member", "GET", f"{_PREFIX}/files", params=_ws(world))
    assert listed["data"] == []


def test_an_oversized_upload_answers_413(
    client: TestClient,
    world: _World,
    _file_store: None,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "files_max_bytes", 4)
    code, body = _upload(client, world, "member")
    assert code == status.HTTP_413_CONTENT_TOO_LARGE
    assert "maximum upload size" in body["detail"]


def test_upload_body_over_the_route_limit_is_refused_before_parsing(
    client: TestClient,
    world: _World,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "files_max_bytes", 16)
    code, _ = _upload(client, world, "member", data=b"x" * (16 + 1024 * 1024 + 1))
    assert code == status.HTTP_413_CONTENT_TOO_LARGE


def test_an_upload_frees_its_connection_before_reading_the_body(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    release = release_session
    form = Request.form

    async def recording_release(session: AsyncSession) -> bool:
        events.append("release")
        return await release(session)

    def recording_form(self: Request, **kwargs: Any) -> Any:
        events.append("form")
        return form(self, **kwargs)

    monkeypatch.setattr("gateway.api.routes.playground.release_session", recording_release)
    monkeypatch.setattr(Request, "form", recording_form)
    code, _ = _upload(client, world, "member")

    assert code == status.HTTP_200_OK
    assert events == ["release", "form"]


def test_an_upload_resolves_in_the_caller_s_own_completion(
    client: TestClient,
    world: _World,
    _file_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploaded from the session, the file is the session principal's, so the pipeline finds it."""

    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult(f"EXTRACTED::{data.decode()}", True, "ok")

    monkeypatch.setattr("gateway.services.content_normalizer.extract_text_from_file", fake_extract)
    _, uploaded = _upload(client, world, "member")

    captured: dict[str, Any] = {}

    async def capture(**kwargs: Any) -> ChatCompletion:
        captured.update(kwargs)
        return _mock_completion()

    with patch("gateway.api.routes.chat.acompletion", new=capture):
        code, _ = _request(
            client,
            world,
            "member",
            "POST",
            f"{_PREFIX}/chat/completions",
            json={
                "model": "ollama:llama3",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Summarize the attached file."},
                            {"type": "file", "file": {"file_id": uploaded["id"]}},
                        ],
                    }
                ],
            },
            params=_ws(world),
        )

    assert code == status.HTTP_200_OK
    assert "EXTRACTED::quarterly numbers" in json.dumps(captured["messages"])


@pytest.fixture
def files_off_client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(test_config.model_copy(update={"files_api_enabled": False}))


def test_files_switched_off_answer_404_and_report_why(
    files_off_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    built = _build_world(files_off_client, master_key_header, db_session_factory)

    code, body = _request(files_off_client, built, "member", "GET", f"{_PREFIX}/tools", params=_ws(built))
    assert code == status.HTTP_200_OK
    assert body["files"]["configured"] is False
    assert body["files"]["reason"] is not None

    code, _ = _upload(files_off_client, built, "member")
    assert code == status.HTTP_404_NOT_FOUND
    code, _ = _request(files_off_client, built, "member", "GET", f"{_PREFIX}/files", params=_ws(built))
    assert code == status.HTTP_404_NOT_FOUND


def test_a_playground_message_fetches_through_the_instance_on_the_apps_client(
    client: TestClient, world: _World, monkeypatch: pytest.MonkeyPatch, test_config: GatewayConfig
) -> None:
    """The Playground runs the same completion pipeline, so its tools get the app's web provider client too."""
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"content": "The notes.", "url": "https://example.com/notes"})

    serve_fetch_on_tabstack(client, monkeypatch, test_config, answer)
    with scripted_model():
        code, body = _request(
            client,
            world,
            "member",
            "POST",
            f"{_PREFIX}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "read it"}],
                "tools": [{"type": "otari_web_fetch"}],
            },
            params=_ws(world),
        )

    assert code == status.HTTP_200_OK, body
    assert [str(request.url) for request in requests] == ["https://api.tabstack.ai/v1/extract/markdown"]


# =============================================================================
# MCP access binds a session as its user
# =============================================================================

_MCP_URL = "https://93.184.216.34/mcp"


def _store_servers(db_session_factory: Callable[[], Session], world: _World) -> dict[str, uuid.UUID]:
    """An MCP server everyone reaches and one whose default policy reaches nobody, in alpha one."""
    with db_session_factory() as db:
        rows = {
            name: WorkspaceMcpServer(
                organization_id=world.alpha,
                workspace_id=world.workspaces["alpha_one"],
                name=name,
                url=_MCP_URL,
                everyone_tools=everyone,
            )
            for name, everyone in (("open", ["*"]), ("locked", []))
        }
        db.add_all(rows.values())
        db.commit()
        return {name: row.id for name, row in rows.items()}


def test_the_menu_offers_only_the_mcp_servers_the_caller_reaches(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    _store_servers(db_session_factory, world)

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert [server["name"] for server in body["mcp_servers"]] == ["open"]


def test_the_menu_marks_a_per_user_server_the_caller_has_not_signed_in_to(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The dashboard keeps it out of the attachable set: every message attaching it would be refused."""
    with db_session_factory() as db:
        db.add(
            WorkspaceMcpServer(
                organization_id=world.alpha,
                workspace_id=world.workspaces["alpha_one"],
                name="drive",
                url=_MCP_URL,
                credential_mode=McpCredentialMode.PER_USER,
            )
        )
        db.commit()

    code, body = _request(client, world, "member", "GET", f"{_PREFIX}/tools", params=_ws(world))

    assert code == status.HTTP_200_OK
    assert [(server["name"], server["enabled"], server["sign_in_required"]) for server in body["mcp_servers"]] == [
        ("drive", True, True)
    ]


def test_a_session_cannot_reach_a_stored_server_its_access_denies(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    servers = _store_servers(db_session_factory, world)

    code, _ = _request(
        client,
        world,
        "member",
        "POST",
        f"{_PREFIX}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_server_ids": [str(servers["locked"])],
        },
        params=_ws(world),
    )

    assert code == status.HTTP_404_NOT_FOUND


def test_a_session_cannot_name_mcp_servers_where_its_workspace_refuses_them(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    with db_session_factory() as db:
        workspace = db.get(Workspace, world.workspaces["alpha_one"])
        assert workspace is not None
        workspace.request_mcp_servers_allowed = False
        db.commit()

    code, body = _request(
        client,
        world,
        "member",
        "POST",
        f"{_PREFIX}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_servers": [{"name": "mine", "url": _MCP_URL}],
        },
        params=_ws(world),
    )

    assert code == status.HTTP_400_BAD_REQUEST
    assert "does not let a request name MCP servers" in json.dumps(body)
