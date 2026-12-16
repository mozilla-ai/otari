from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.load import dumps
from langchain_otari import ChatOtari, OtariCatalog, OtariModel, routing_headers


def test_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")
    monkeypatch.setenv("OTARI_API_KEY", "catalog-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    requests: list[httpx.Request] = []
    entry = {
        "id": "vendor/chat",
        "owned_by": "vendor",
        "type": "chat",
        "context_window": 32000,
        "max_output_tokens": 4096,
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
        "supported_parameters": ["tools", "tool_choice", "response_format", "reasoning", "future"],
        "future_field": "retained",
    }

    def send(self: httpx.Client | httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.extensions["timeout"] == httpx.Timeout(5).as_dict()
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer catalog-secret"
        assert request.url.host == "gateway.example"
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, request=request, json={"data": [entry]})
        assert request.url.path == "/api/v1/models/vendor/chat"
        return httpx.Response(200, request=request, json=entry)

    async def asend(self: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        return send(self, request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    catalog = OtariCatalog()
    assert "catalog-secret" not in repr(catalog)
    assert ChatOtari(model="gpt-4o").profile is None
    assert ChatOtari(model="gpt-4o", profile={}).profile == {}
    assert not requests
    model = catalog.get_model("vendor/chat")
    assert catalog.list_models() == asyncio.run(catalog.alist_models()) == [model]
    assert asyncio.run(catalog.aget_model("vendor/chat")) == model
    assert len(requests) == 4
    assert model.model_dump()["future_field"] == "retained"
    assert model.profile == {
        "max_input_tokens": 32000,
        "max_output_tokens": 4096,
        "image_inputs": True,
        "text_inputs": True,
        "text_outputs": True,
        "tool_calling": True,
        "tool_choice": True,
        "structured_output": True,
        "reasoning_output": True,
    }
    chat = ChatOtari(model=model.id, profile=model.profile)
    assert chat.profile and chat.profile["tool_calling"]
    assert "catalog-secret" not in dumps(chat)


def test_catalog_credentials_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariCatalog()
    monkeypatch.setenv("OTARI_API_KEY", "environment")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariCatalog(api_key="")

    def send(self: httpx.Client, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://explicit.example/api/v1/models/provider%3Ax%3Fy%23z"
        assert request.headers["authorization"] == "Bearer explicit-secret"
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    catalog = OtariCatalog(base_url="https://explicit.example/api/v1", api_key="explicit-secret")
    with pytest.raises(httpx.HTTPStatusError) as error:
        catalog.get_model("provider:x?y#z")
    assert "explicit-secret" not in str(error.value)


def test_unknown_capabilities_and_routes() -> None:
    assert OtariModel(id="unknown", owned_by="vendor").profile == {}
    partial = OtariModel(id="partial", owned_by="vendor", supported_parameters=[], context_window=512)
    assert partial.profile == {"max_input_tokens": 512}
    assert partial.model_copy(update={"owned_by": "otari", "supported_parameters": ["tools"]}).profile == {}
    assert partial.model_copy(update={"private_only": True}).profile == {}
    assert partial.model_copy(update={"type": "embedding"}).profile == {}


def test_routing_is_per_call() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content)["model"] == "policy"
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chat = ChatOtari(model="policy", api_key="test", http_client=client)
        chat.invoke("hello", extra_headers=routing_headers(router="off", region="eu"))
        chat.invoke("hello")
    first, second = requests
    assert first.headers["Otari-Router"] == "off"
    assert first.headers["Otari-Region"] == "eu"
    assert "Otari-Region" not in second.headers
    assert "Otari-Router" not in second.headers
    assert routing_headers(region="us") == {"Otari-Region": "us"}
    assert routing_headers() == {}
    with pytest.raises(ValueError, match="router"):
        routing_headers(router="on")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="region"):
        routing_headers(region="other")  # type: ignore[arg-type]
