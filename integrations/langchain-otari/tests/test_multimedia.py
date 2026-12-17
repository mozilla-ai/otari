from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.load import dumps
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_otari import ChatOtari
from langchain_otari.multimedia import (
    OtariAudioTranscriptionLoader,
    OtariImageEdit,
    OtariImageGeneration,
    OtariTextToSpeech,
)
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "project-secret")
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")


def _mock(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]) -> None:
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport.handle_async_request)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("cls", "settings", "field", "endpoint"),
    [
        (OtariImageGeneration, {}, "prompt", "images/generations"),
        (OtariImageEdit, {"image": b"private-image"}, "prompt", "images/edits"),
        (OtariTextToSpeech, {"voice": "alloy"}, "text", "audio/speech"),
    ],
)
def test_media_tool(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    cls: type[OtariImageGeneration | OtariImageEdit | OtariTextToSpeech],
    settings: dict[str, Any],
    field: str,
    endpoint: str,
) -> None:
    chat = ChatOtari(model="chat", api_key="chat-secret", base_url="https://chat.example/v1")
    tool = cls.from_chat(chat, model="alias", timeout=180, user="trusted", end_user_budget_id="budget-id", **settings)
    schema = convert_to_openai_tool(tool)["function"]["parameters"]
    assert list(schema["properties"]) == [field]
    for serialized in (repr(tool), dumps(tool), tool.model_dump_json(), json.dumps(schema)):
        assert "chat-secret" not in serialized and "trusted" not in serialized and "budget-id" not in serialized
        assert "chat.example" not in serialized
        assert "private-image" not in serialized
    for extra in ("user", "end_user_budget_id", "base_url", "api_key", "image", "path", "url", "voice", "model"):
        with pytest.raises(ValidationError):
            tool.invoke({field: "hello", extra: "override"})

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"https://chat.example/v1/{endpoint}"
        assert request.extensions["timeout"] == httpx.Timeout(180).as_dict()
        assert request.headers["Otari-End-User-Budget"] == "budget-id"
        assert request.headers["authorization"] == "Bearer chat-secret"
        assert request.headers["user-agent"]
        assert request.headers["accept-encoding"] == "identity"
        if endpoint == "audio/speech":
            assert json.loads(request.content) == {
                "user": "trusted",
                "input": "hello",
                "voice": "alloy",
                "model": "alias",
                "response_format": "mp3",
            }
            return httpx.Response(200, content=b"media", headers={"content-type": "audio/mpeg"})
        if endpoint == "images/edits":
            assert b'name="image"; filename="image.png"' in request.content
            assert b"private-image" in request.content
            for key, value in (
                ("user", "trusted"),
                ("model", "alias"),
                ("prompt", "hello"),
                ("response_format", "b64_json"),
            ):
                assert f'name="{key}"\r\n\r\n{value}'.encode() in request.content
        else:
            assert json.loads(request.content) == {
                "user": "trusted",
                "model": "alias",
                "prompt": "hello",
                "response_format": "b64_json",
            }
        return httpx.Response(200, json={"data": [{"b64_json": "bWVkaWE="}]})

    _mock(monkeypatch, respond)
    call = {"name": tool.name, "args": {field: "hello"}, "id": "call", "type": "tool_call"}
    message = asyncio.run(tool.ainvoke(call)) if asynchronous else tool.invoke(call)
    assert isinstance(message, ToolMessage)
    assert message.artifact == b"media"
    assert message.content in ("Speech ready.", "Image ready.")
    assert tool.invoke("hello") == message.content


@pytest.mark.parametrize("asynchronous", [False, True])
def test_transcription(monkeypatch: pytest.MonkeyPatch, asynchronous: bool) -> None:
    loader = OtariAudioTranscriptionLoader(
        model="whisper", audio=b"private-audio", audio_format="wav", user="trusted", end_user_budget_id="budget-id"
    )
    assert "private-audio" not in repr(loader)
    assert loader.model_dump() == {"model": "whisper", "audio_format": "wav", "timeout": 120.0}

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://gateway.example/api/v1/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer project-secret"
        assert request.headers["user-agent"]
        assert request.headers["accept-encoding"] == "identity"
        assert request.extensions["timeout"] == httpx.Timeout(120).as_dict()
        assert request.headers["Otari-End-User-Budget"] == "budget-id"
        assert b'name="user"\r\n\r\ntrusted' in request.content
        assert b'name="file"; filename="audio.wav"' in request.content
        assert b"private-audio" in request.content
        assert b'name="model"\r\n\r\nwhisper' in request.content
        return httpx.Response(200, json={"text": "hello", "other": "ignored"})

    _mock(monkeypatch, respond)
    (doc,) = asyncio.run(loader.aload()) if asynchronous else loader.load()
    assert doc.page_content == "hello"
    assert doc.metadata == {"model": "whisper"}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", ["http", "network", "url", "base64", "oversize"])
def test_failures(monkeypatch: pytest.MonkeyPatch, asynchronous: bool, failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "network":
            raise httpx.ReadError("sensitive")
        if failure == "http":
            return httpx.Response(401, text="sensitive")
        if failure == "oversize":
            return httpx.Response(200, json={"data": [{"b64_json": "bWVkaWE="}]})
        return httpx.Response(200, json={"data": [{failure if failure == "url" else "b64_json": "https://sensitive"}]})

    _mock(monkeypatch, respond)
    if failure == "oversize":
        monkeypatch.setattr(OtariImageGeneration, "_limit", 5)
    tool = OtariImageGeneration(model="alias", handle_tool_error=False)
    with pytest.raises(ToolException, match=r"^Otari images/generations failed\.$"):
        if asynchronous:
            asyncio.run(tool.ainvoke("hello"))
        else:
            tool.invoke("hello")
    loader = OtariAudioTranscriptionLoader(model="alias", audio=b"audio")
    with pytest.raises(ValueError, match=r"^Otari audio transcription failed\.$"):
        if asynchronous:
            asyncio.run(loader.aload())
        else:
            loader.load()


def test_uploads_require_bounded_bytes() -> None:
    for invalid in ("file.png", "https://example.com", b"", b"x" * (50 * 1024 * 1024 + 1)):
        with pytest.raises(ValidationError):
            OtariImageEdit(model="alias", image=invalid)
        with pytest.raises(ValidationError):
            OtariAudioTranscriptionLoader(model="alias", audio=invalid)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("mime", "data"), [("application/json", b"sensitive"), ("audio/mpeg", b"")])
def test_invalid_speech_is_a_safe_tool_error(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, mime: str, data: bytes
) -> None:
    _mock(monkeypatch, lambda request: httpx.Response(200, content=data, headers={"content-type": mime}))
    tool = OtariTextToSpeech(model="alias", voice="alloy")
    call = {"name": tool.name, "args": {"text": "hello"}, "id": "call", "type": "tool_call"}
    message = asyncio.run(tool.ainvoke(call)) if asynchronous else tool.invoke(call)
    assert message.status == "error"
    assert message.content == "Otari audio/speech failed."
    assert message.artifact is None


def test_audio_size_and_budget_boundaries() -> None:
    audio = b"x" * (25 * 1024 * 1024)
    OtariAudioTranscriptionLoader(model="alias", audio=audio)
    with pytest.raises(ValidationError):
        OtariAudioTranscriptionLoader(model="alias", audio=audio + b"x")
    with pytest.raises(ValueError, match="requires a user"):
        OtariImageGeneration(model="alias", end_user_budget_id="budget")


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout(timeout: float) -> None:
    with pytest.raises(ValidationError):
        OtariImageGeneration(model="alias", timeout=timeout)
