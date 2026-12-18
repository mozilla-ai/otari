"""Budget / blocked-user enforcement regression tests for billable routes.

Every billable pass-through route (embeddings, moderations, rerank, images,
audio transcription, audio speech) resolves a billed user and reserves budget
*before* the provider call. These tests lock that in: a blocked user and an
over-budget user must be rejected with 403 on every one of those routes, before
any provider is reached. This is the guard that would have caught the
``/api/v1/batches`` enforcement bypass (nothing asserted a given route actually runs
the budget gate).

The provider entrypoint for each route is patched to raise if it is ever
called, so no real provider is needed and, more importantly, a route that
skipped enforcement would reach the (raising) provider and fail the 403
assertion instead of silently passing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from httpx2 import Response

from gateway.core.config import API_KEY_HEADER, API_ROOT

# Sentinel raised if a provider entrypoint is invoked. Enforcement rejects the
# request before the provider call, so reaching this is itself the failure.
_PROVIDER_REACHED = AssertionError("provider entrypoint must not be reached when enforcement rejects the request")


def _send_embeddings(
    client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:text-embedding-3-small"
) -> Response:
    return client.post(
        f"{API_ROOT}/embeddings",
        json={"model": model, "input": "hello world", "user": user_id},
        headers=headers,
    )


def _send_moderations(
    client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:omni-moderation-latest"
) -> Response:
    return client.post(
        f"{API_ROOT}/moderations",
        json={"model": model, "input": "hello world", "user": user_id},
        headers=headers,
    )


def _send_rerank(
    client: TestClient, headers: dict[str, str], user_id: str, model: str = "cohere:rerank-v3.5"
) -> Response:
    return client.post(
        f"{API_ROOT}/rerank",
        json={
            "model": model,
            "query": "what is the capital of france",
            "documents": ["paris is the capital of france", "berlin is the capital of germany"],
            "user": user_id,
        },
        headers=headers,
    )


def _send_images(client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:dall-e-3") -> Response:
    return client.post(
        f"{API_ROOT}/images/generations",
        json={"model": model, "prompt": "a red bicycle", "user": user_id},
        headers=headers,
    )


def _send_transcription(
    client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:whisper-1"
) -> Response:
    return client.post(
        f"{API_ROOT}/audio/transcriptions",
        files={"file": ("clip.mp3", b"fake-audio-bytes", "audio/mpeg")},
        data={"model": model, "user": user_id},
        headers=headers,
    )


def _send_image_edit(
    client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:gpt-image-1"
) -> Response:
    return client.post(
        f"{API_ROOT}/images/edits",
        files={"image": ("cat.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        data={"model": model, "prompt": "make it green", "user": user_id},
        headers=headers,
    )


def _send_speech(client: TestClient, headers: dict[str, str], user_id: str, model: str = "openai:tts-1") -> Response:
    return client.post(
        f"{API_ROOT}/audio/speech",
        json={"model": model, "input": "hello world", "voice": "alloy", "user": user_id},
        headers=headers,
    )


# (id, provider entrypoint to patch, request sender). The patch target is the
# any-llm symbol as imported into the route module.
_BILLABLE_ROUTES: list[tuple[str, str, Callable[[TestClient, dict[str, str], str], Response]]] = [
    ("embeddings", "gateway.api.routes.embeddings.aembedding", _send_embeddings),
    ("moderations", "gateway.api.routes.moderations.amoderation", _send_moderations),
    ("rerank", "gateway.api.routes.rerank.arerank", _send_rerank),
    ("images", "gateway.api.routes.images.aimage_generation", _send_images),
    ("image_edits", "gateway.api.routes.images.aimage_edit", _send_image_edit),
    ("audio_transcription", "gateway.api.routes.audio.atranscription", _send_transcription),
    ("audio_speech", "gateway.api.routes.audio.aspeech", _send_speech),
]

_ROUTE_PARAMS = [pytest.param(patch_target, send, id=route_id) for route_id, patch_target, send in _BILLABLE_ROUTES]


def _create_blocked_user(client: TestClient, headers: dict[str, str], user_id: str) -> None:
    resp = client.post(f"{API_ROOT}/users", json={"user_id": user_id, "blocked": True}, headers=headers)
    assert resp.status_code == 200


def _create_over_budget_user(client: TestClient, headers: dict[str, str], user_id: str) -> None:
    """A user pinned to a zero-dollar budget: any billable request is already at
    the cap, so ``reserve_budget`` rejects with 403 (mirrors the chat-completions
    over-budget test)."""
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=headers)
    assert budget.status_code == 200
    budget_id = budget.json()["budget_id"]
    created = client.post(
        f"{API_ROOT}/users",
        json={"user_id": user_id, "budget_id": budget_id},
        headers=headers,
    )
    assert created.status_code == 200


@pytest.mark.parametrize(("patch_target", "send"), _ROUTE_PARAMS)
def test_billable_route_rejects_blocked_user(
    client: TestClient,
    master_key_header: dict[str, str],
    patch_target: str,
    send: Callable[[TestClient, dict[str, str], str], Response],
) -> None:
    """Each billable route rejects a blocked user with 403 before the provider."""
    user_id = "enforce-blocked-user"
    _create_blocked_user(client, master_key_header, user_id)

    with patch(patch_target, side_effect=_PROVIDER_REACHED):
        response = send(client, master_key_header, user_id)

    assert response.status_code == 403
    assert "blocked" in response.json()["detail"].lower()


@pytest.mark.parametrize(("patch_target", "send"), _ROUTE_PARAMS)
def test_billable_route_rejects_over_budget_user(
    client: TestClient,
    master_key_header: dict[str, str],
    patch_target: str,
    send: Callable[[TestClient, dict[str, str], str], Response],
) -> None:
    """Each billable route rejects an over-budget user with 403 before the provider."""
    user_id = "enforce-over-budget-user"
    _create_over_budget_user(client, master_key_header, user_id)

    with patch(patch_target, side_effect=_PROVIDER_REACHED):
        response = send(client, master_key_header, user_id)

    assert response.status_code == 403
    assert "budget" in response.json()["detail"].lower()


def test_batches_rejects_blocked_user(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """``/api/v1/batches`` rejects a blocked user with 403 before the provider.

    Batches bills the API key's owner when no ``user`` body field is sent. A key
    created without a user_id owns the shared "default" user, so we block that and
    drive the route with the API key. Enforcement landed with issue #258.
    """
    api_key_header = {API_KEY_HEADER: f"Bearer {api_key_obj['key']}"}
    owner_user_id = "default"

    blocked = client.patch(
        f"{API_ROOT}/users/{owner_user_id}",
        json={"blocked": True},
        headers=master_key_header,
    )
    assert blocked.status_code == 200

    with patch("gateway.api.routes.batches.acreate_batch", side_effect=_PROVIDER_REACHED):
        response = client.post(
            f"{API_ROOT}/batches",
            json={
                "model": "openai:gpt-4o-mini",
                "requests": [
                    {"custom_id": "req-1", "body": {"messages": [{"role": "user", "content": "hi"}]}},
                ],
            },
            headers=api_key_header,
        )

    assert response.status_code == 403
    assert "blocked" in response.json()["detail"].lower()


# An unknown-provider selector: it parses into a prefix but names no configured
# instance and no any-llm provider, so resolve_provider_selector raises
# AnyLLMError. Previously this escaped as a bare 500; it must now be a 400.
_UNRESOLVABLE_MODEL = "nobodyprovider:some-model"


@pytest.mark.parametrize(("patch_target", "send"), _ROUTE_PARAMS)
def test_billable_route_unresolvable_model_returns_400(
    client: TestClient,
    master_key_header: dict[str, str],
    patch_target: str,
    send: Callable[..., Response],
) -> None:
    """A bad model name maps to 400 (not 500) before any provider is reached.

    Covers the shared run_passthrough resolution guard, including the audio
    routes whose reservation is taken before resolution (the estimate is
    refunded before the 400 is raised).
    """
    user_id = "unresolvable-model-user"
    # Create the user so reservation-first routes (audio) clear the
    # user/blocked/budget gate and actually reach model resolution; otherwise
    # they would 404 before the selector is parsed.
    created = client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=master_key_header)
    assert created.status_code == 200

    with patch(patch_target, side_effect=_PROVIDER_REACHED):
        response = send(client, master_key_header, user_id, model=_UNRESOLVABLE_MODEL)

    assert response.status_code == 400
    assert _UNRESOLVABLE_MODEL in response.json()["detail"]


def test_a_free_model_through_an_alias_is_not_refused_by_a_zero_dollar_budget(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    model = "openai:text-embedding-3-small"
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "alias-free-user", "budget_id": budget.json()["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": model, "input_price_per_million": 0.0, "output_price_per_million": 0.0},
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    alias = client.post(f"{API_ROOT}/aliases", json={"name": "fast", "target": model}, headers=master_key_header)
    assert alias.status_code == 200, alias.text
    embedded = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=10, total_tokens=10),
    )

    with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock(return_value=embedded)):
        direct = _send_embeddings(client, master_key_header, "alias-free-user")
        aliased = _send_embeddings(client, master_key_header, "alias-free-user", model="fast")

    assert direct.status_code == 200, direct.text
    assert aliased.status_code == 200, aliased.text
