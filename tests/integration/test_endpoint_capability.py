"""An endpoint serves only a provider any-llm flags for it: a catalog id lands on one that is, and a provider
that is not is refused by name, before anything is sent.
"""

from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm import LLMProvider
from any_llm.types.audio import Transcription
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT
from gateway.services import catalog as selectors

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
_OVH = "ovhcloud:whisper-large-v3"
_OPENAI = "openai:whisper-large-v3"
_ID = "openai/whisper-large-v3"


@pytest.fixture
def ovhcloud_first() -> Iterator[None]:
    rows = [
        selectors.OfferingRow(_OVH, "ovhcloud", "ovhcloud", 0.1),
        selectors.OfferingRow(_OPENAI, "openai", "openai", 0.2),
    ]
    selectors.set_selector_index(selectors.build_selector_index(rows, {_ID: ("whisper-large-v3", (_OVH, _OPENAI))}))
    yield
    selectors.reset_selector_index()


def _transcribe(client: TestClient, headers: dict[str, str], model: str) -> Any:
    return client.post(
        f"{API_ROOT}/audio/transcriptions",
        files={"file": ("test.mp3", b"audio-data", "audio/mpeg")},
        data={"model": model},
        headers=headers,
    )


def test_a_catalog_id_is_transcribed_by_the_offering_that_can(
    client: TestClient, api_key_header: dict[str, str], ovhcloud_first: None
) -> None:
    with patch(
        "gateway.api.routes.audio.atranscription", new_callable=AsyncMock, return_value=Transcription(text="hi")
    ) as mock:
        response = _transcribe(client, api_key_header, _ID)

    assert response.status_code == 200
    assert mock.await_args.kwargs["provider"] == LLMProvider.OPENAI


def test_a_provider_that_cannot_transcribe_is_refused_by_name(
    client: TestClient, api_key_header: dict[str, str], ovhcloud_first: None
) -> None:
    with patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock:
        response = _transcribe(client, api_key_header, _OVH)

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Provider 'ovhcloud' does not offer audio transcription through Otari. "
        "Choose another model from /api/v1/models."
    )
    mock.assert_not_awaited()


_SPEECH = {"model": "anthropic:claude-x", "input": "Hello", "voice": "alloy"}
_IMAGE = {"model": "anthropic:claude-x", "prompt": "a cat"}
_EMBEDDING = {"model": "anthropic:claude-x", "input": "hello"}
_RERANK = {"model": "openai:gpt-x", "query": "q", "documents": ["a", "b"]}


@pytest.mark.parametrize(
    ("path", "call", "target", "noun", "provider"),
    [
        ("audio/speech", {"json": _SPEECH}, "audio.aspeech", "speech generation", "anthropic"),
        ("images/generations", {"json": _IMAGE}, "images.aimage_generation", "image generation", "anthropic"),
        (
            "images/edits",
            {"data": _IMAGE, "files": {"image": ("cat.png", _PNG, "image/png")}},
            "images.aimage_edit",
            "image editing",
            "anthropic",
        ),
        ("embeddings", {"json": _EMBEDDING}, "embeddings.aembedding", "embeddings", "anthropic"),
        ("rerank", {"json": _RERANK}, "rerank.arerank", "reranking", "openai"),
    ],
)
def test_every_endpoint_refuses_a_provider_it_cannot_serve(
    client: TestClient,
    api_key_header: dict[str, str],
    path: str,
    call: dict[str, Any],
    target: str,
    noun: str,
    provider: str,
) -> None:
    with patch(f"gateway.api.routes.{target}", new_callable=AsyncMock) as mock:
        response = client.post(f"{API_ROOT}/{path}", headers=api_key_header, **call)

    assert response.status_code == 400
    assert response.json()["detail"] == (
        f"Provider '{provider}' does not offer {noun} through Otari. Choose another model from /api/v1/models."
    )
    mock.assert_not_awaited()
