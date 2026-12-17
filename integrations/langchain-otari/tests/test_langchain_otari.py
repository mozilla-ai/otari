from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.load import dumps, loads
from langchain_otari import DEFAULT_BASE_URL, ChatOtari, OtariEmbeddings


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with no Otari or OpenAI variables set."""
    for name in ("OTARI_BASE_URL", "OTARI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_reads_the_gateway_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """OTARI_BASE_URL and OTARI_API_KEY configure the model, and streams report usage."""
    monkeypatch.setenv("OTARI_BASE_URL", "https://otari.example.com/api/v1")
    monkeypatch.setenv("OTARI_API_KEY", "otari-key")
    llm = ChatOtari(model="openai:gpt-4o")
    assert llm.openai_api_base == "https://otari.example.com/api/v1"
    assert llm.root_client.api_key == "otari-key"
    assert llm.stream_usage is True
    assert llm._llm_type == "otari-chat"


def test_arguments_win_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit arguments take precedence over the environment."""
    monkeypatch.setenv("OTARI_BASE_URL", "https://otari.example.com/api/v1")
    monkeypatch.setenv("OTARI_API_KEY", "otari-key")
    monkeypatch.setenv("OTARI_TRUSTED_HTTP_BASE_URL", "http://gateway:8000/api/v1")
    llm = ChatOtari(model="openai:gpt-4o", base_url="http://gateway:8000/api/v1", api_key="explicit-key")
    assert llm.openai_api_base == "http://gateway:8000/api/v1"
    assert llm.root_client.api_key == "explicit-key"


def test_defaults_to_otari_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without OTARI_BASE_URL, requests go to otari.ai's gateway."""
    monkeypatch.setenv("OTARI_API_KEY", "otari-key")
    assert ChatOtari(model="openai:gpt-4o").openai_api_base == DEFAULT_BASE_URL


def test_never_falls_back_to_the_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OpenAI key in the environment is never sent to the gateway."""
    monkeypatch.setenv("OPENAI_API_KEY", "an-openai-key-that-must-not-reach-the-gateway")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        ChatOtari(model="openai:gpt-4o")


def test_serializes_its_secret_under_the_otari_name() -> None:
    """A serialized model points at OTARI_API_KEY, not OPENAI_API_KEY."""
    assert ChatOtari(model="openai:gpt-4o", api_key="otari-key").lc_secrets == {"openai_api_key": "OTARI_API_KEY"}


def test_chat_round_trip_uses_only_otari_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OTARI_API_KEY", "another-project")
    model = ChatOtari(model="alias", api_key="original", base_url="https://gateway.example/api/v1")
    serialized = dumps(model)
    assert "original" not in serialized
    assert "OPENAI_API_KEY" not in serialized
    restored = loads(
        serialized,
        allowed_objects=[ChatOtari],
        valid_namespaces=["langchain_otari"],
        secrets_map={"OTARI_API_KEY": "replacement"},
        secrets_from_env=False,
    )
    assert restored.root_client.api_key == "replacement"
    assert restored.openai_api_base == model.openai_api_base
    assert restored._get_ls_params()["ls_provider"] == "otari"


@pytest.mark.parametrize("key", ["", "   "])
def test_empty_project_key_never_selects_another_project(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "another-project")
    saved = dumps(ChatOtari(model="alias", api_key="original"))
    with pytest.raises(ValueError, match="nonempty"):
        loads(
            saved,
            allowed_objects=[ChatOtari],
            valid_namespaces=["langchain_otari"],
            secrets_map={"OTARI_API_KEY": key},
            secrets_from_env=False,
        )
    for adapter in (ChatOtari, OtariEmbeddings):
        with pytest.raises(ValueError, match="nonempty"):
            adapter(model="alias", api_key=key)


def test_embeddings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.example")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariEmbeddings(model="alias")
    monkeypatch.setenv("OTARI_API_KEY", "gateway-key")
    assert OtariEmbeddings(model="alias").openai_api_base == DEFAULT_BASE_URL
    monkeypatch.setenv("OTARI_BASE_URL", "https://other.example/api/v1")
    embeddings = OtariEmbeddings(model="alias")
    assert embeddings.openai_api_base == "https://other.example/api/v1"
    assert embeddings.openai_api_key.get_secret_value() == "gateway-key"
    assert "gateway-key" not in repr(embeddings)


def test_embedding_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the wire format, batching, and query/document separation on both clients."""
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://gateway.example/api/v1/embeddings"
        assert request.headers["authorization"] == "Bearer explicit-key"
        body = json.loads(request.content)
        requests.append(body)
        data = [{"index": i, "object": "embedding", "embedding": [float(len(t))]} for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data, "model": body["model"], "object": "list"})

    async def exercise() -> None:
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as async_client:
            with httpx.Client(transport=transport) as client:
                embeddings = OtariEmbeddings(
                    model="cohere:embed-v4.0",
                    api_key="explicit-key",
                    base_url="https://gateway.example/api/v1",
                    http_client=client,
                    http_async_client=async_client,
                    chunk_size=2,
                    dimensions=1,
                    document_input_type="search_document",
                    query_input_type="search_query",
                )
                texts = ["a", "ab", "abc"]
                assert embeddings.embed_documents([]) == []
                assert embeddings.embed_documents(texts) == [[1.0], [2.0], [3.0]]
                assert embeddings.embed_query("find") == [4.0]
                assert await embeddings.aembed_documents(texts) == [[1.0], [2.0], [3.0]]
                assert await embeddings.aembed_query("find") == [4.0]

    monkeypatch.setenv("OPENAI_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("OTARI_API_KEY", "unused")
    monkeypatch.setenv("OTARI_BASE_URL", "https://unused.example")
    asyncio.run(exercise())
    expected = {"model": "cohere:embed-v4.0", "encoding_format": "float", "dimensions": 1}
    assert (
        requests
        == [
            {**expected, "input": ["a", "ab"], "input_type": "search_document"},
            {**expected, "input": ["abc"], "input_type": "search_document"},
            {**expected, "input": ["find"], "input_type": "search_query"},
        ]
        * 2
    )


def test_embeddings_explicit_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_PROXY", "http://ambient.example")
    model = OtariEmbeddings(model="alias", api_key="test", encoding_format="float")
    assert model.model_kwargs == {"encoding_format": "float"}
    assert model.openai_proxy is None
    explicit = OtariEmbeddings(model="alias", api_key="test", openai_proxy="http://explicit.example")
    assert explicit.openai_proxy == "http://explicit.example"


@pytest.mark.parametrize("options", [{"encoding_format": "base64"}, {"extra_body": {"encoding_format": "base64"}}])
def test_embeddings_reject_non_numeric_formats(options: dict) -> None:
    for settings in (options, {"model_kwargs": options}):
        with pytest.raises(ValueError, match="encoding_format"):
            OtariEmbeddings(model="alias", api_key="test", **settings)

    model = OtariEmbeddings(model="alias", api_key="test", client=object(), async_client=object())
    with pytest.raises(ValueError, match="encoding_format"):
        model.embed_documents(["text"], **options)
    with pytest.raises(ValueError, match="encoding_format"):
        model.embed_query("text", **options)
    with pytest.raises(ValueError, match="encoding_format"):
        asyncio.run(model.aembed_documents(["text"], **options))
    with pytest.raises(ValueError, match="encoding_format"):
        asyncio.run(model.aembed_query("text", **options))


@pytest.mark.parametrize("adapter", [ChatOtari, OtariEmbeddings])
@pytest.mark.parametrize(
    ("base_url", "alias"),
    [(None, "https://safe.example/v1"), ("https://safe.example/v1", "http://unused.example/v1")],
)
def test_validate_only_effective_gateway(monkeypatch, adapter, base_url, alias):
    monkeypatch.setenv("OPENAI_API_BASE", "http://untrusted.example/v1")
    model = adapter(model="alias", api_key="test", base_url=base_url, openai_api_base=alias)
    assert model.openai_api_base == "https://safe.example/v1"
    assert str(model.client._client.base_url) == "https://safe.example/v1/"
    assert str(model.async_client._client.base_url) == "https://safe.example/v1/"


@pytest.mark.parametrize("adapter", [ChatOtari, OtariEmbeddings])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_gateway_redirect_never_replays_body(monkeypatch, adapter, asynchronous):
    from openai import APIStatusError

    seen = []

    def respond(request):
        seen.append(request.url.host)
        if len(seen) > 1:
            pytest.fail("redirect replayed the request")
        return httpx.Response(307, headers={"Location": "http://untrusted.example/v1"})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport.handle_async_request)
    monkeypatch.delenv("OTARI_TRUSTED_HTTP_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_PROXY", raising=False)
    model = adapter(model="alias", api_key="test", base_url="https://safe.example/v1", max_retries=0)
    with pytest.raises(APIStatusError) as caught:
        if asynchronous:
            asyncio.run(model.ainvoke("hello") if adapter is ChatOtari else model.aembed_query("hello"))
        elif adapter is ChatOtari:
            model.invoke("hello")
        else:
            model.embed_query("hello")
    assert caught.value.status_code == 307
    assert seen == ["safe.example"]


@pytest.mark.parametrize("adapter", [ChatOtari, OtariEmbeddings])
def test_custom_redirecting_client_is_rejected(adapter):
    with httpx.Client(follow_redirects=True) as client, pytest.raises(ValueError, match="redirects"):
        adapter(model="alias", api_key="test", http_client=client)


def test_prebuilt_embeddings_ignore_unused_gateway(monkeypatch):
    monkeypatch.setenv("OTARI_BASE_URL", "http://unused.example/v1")
    monkeypatch.delenv("OTARI_TRUSTED_HTTP_BASE_URL", raising=False)
    sync, asynchronous = object(), object()
    model = OtariEmbeddings(model="alias", api_key="test", client=sync, async_client=asynchronous)
    assert model.client is sync and model.async_client is asynchronous
    with pytest.raises(ValueError, match="HTTPS"):
        OtariEmbeddings(model="alias", api_key="test", client=sync)


@pytest.mark.parametrize("adapter", [ChatOtari, OtariEmbeddings])
def test_sdk_connection_limits(adapter, monkeypatch):
    from openai import DEFAULT_CONNECTION_LIMITS

    monkeypatch.delenv("OPENAI_PROXY", raising=False)
    model = adapter(model="alias", api_key="test")
    for client in (model.http_client, model.http_async_client):
        assert not client.follow_redirects
        pool = client._transport._pool
        assert pool._max_connections == DEFAULT_CONNECTION_LIMITS.max_connections
        assert pool._max_keepalive_connections == DEFAULT_CONNECTION_LIMITS.max_keepalive_connections


@pytest.mark.skipif("http_socket_options" not in ChatOtari.model_fields, reason="Requires LangChain socket options")
def test_socket_options_keep_direct_transport(monkeypatch):
    import socket

    monkeypatch.delenv("OPENAI_PROXY", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "")
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    model = ChatOtari(model="alias", api_key="test", http_socket_options=options)
    for client in (model.http_client, model.http_async_client):
        assert client._transport_for_url(httpx.URL(model.openai_api_base)) is client._transport
        assert list(client._transport._pool._socket_options) == options
        assert not client.follow_redirects


@pytest.mark.skipif("http_socket_options" not in ChatOtari.model_fields, reason="Requires LangChain socket options")
@pytest.mark.parametrize("proxy,enabled", [(False, True), (False, False), (True, True)])
def test_environment_socket_profile(monkeypatch, proxy, enabled):
    from langchain_openai.chat_models import _client_utils

    monkeypatch.delenv("OPENAI_PROXY", raising=False)
    monkeypatch.setenv("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "1" if enabled else "0")
    monkeypatch.setenv("LANGCHAIN_OPENAI_TCP_KEEPIDLE", "42")
    monkeypatch.setattr(_client_utils, "_proxy_env_detected", lambda: proxy)
    if proxy:
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
        monkeypatch.setenv("NO_PROXY", "")
    model = ChatOtari(model="alias", api_key="test", base_url="https://gateway.example/v1")
    expected = () if proxy else _client_utils._resolve_socket_options(None)
    for client in (model.http_client, model.http_async_client):
        assert tuple(client._transport._pool._socket_options or ()) == expected
        assert not client.follow_redirects
        if proxy:
            assert client._transport_for_url(httpx.URL(model.openai_api_base)) is not client._transport
