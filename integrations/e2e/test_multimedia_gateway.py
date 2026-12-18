from __future__ import annotations

import pytest
from langchain_otari.multimedia import OtariAudioTranscriptionLoader, OtariImageEdit, OtariImageGeneration

from conftest import MASTER_KEY, Gateway


def test_media_through_gateway(gateway: Gateway) -> None:
    if gateway.live:
        pytest.skip("Synthetic media requires the mock provider")
    settings = {"base_url": f"{gateway.base_url}/api/v1", "api_key": MASTER_KEY, "user": "framework-e2e"}
    loader = OtariAudioTranscriptionLoader(model="openai:whisper-1", audio=b"ID3mock", **settings)
    assert loader.load()[0].page_content == "mock transcript"
    for tool in (
        OtariImageGeneration(model="openai:dall-e-3", **settings),
        OtariImageEdit(model="openai:dall-e-2", image=b"\x89PNG\r\n\x1a\nmock", **settings),
    ):
        result = tool.invoke({"type": "tool_call", "name": tool.name, "id": "test", "args": {"prompt": "lighthouse"}})
        assert result.artifact == b"media", gateway.tail()
